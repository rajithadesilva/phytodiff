"""Trace scan-supported branches and assemble their explicit attachments."""

from collections import Counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
import torch

from tomato_recon.data.schemas import GraphEdge, GraphNode, PlantGraph, SemanticClass
from tomato_recon.models.graph.constraints import transition_allowed

from .curves import Curve, arc_lengths, at_fraction, project_onto_curve
from .topology import Prediction


def scan_evidence(output):
    xyz = (output.point_xyz[0] + output.centreline_offset[0]).detach().cpu().numpy()
    semantic = output.semantic_logits[0].softmax(-1).detach().cpu().numpy()
    skeleton = output.skeleton_logits[0, :, 0].sigmoid().detach().cpu().numpy()
    junction = output.junction_logits[0, :, 0].sigmoid().detach().cpu().numpy()
    return xyz, semantic, skeleton, junction


def branch_components(evidence, cfg):
    xyz, semantic, skeleton, junction = evidence
    labels = semantic.argmax(axis=1)
    for label, name in ((SemanticClass.SIDE_STEM, "side_stem"),
                        (SemanticClass.LEAF, "leaf_structure")):
        ids = np.flatnonzero((labels == label) & (skeleton >= cfg.branch_skeleton_probability))
        if len(ids) < 2:
            continue
        priority = semantic[ids, label] * skeleton[ids]
        ranked = ids[np.argsort(-priority, kind="stable")]
        _, first = np.unique(np.floor(xyz[ranked] / cfg.branch_voxel_m).astype(np.int64),
                             axis=0, return_index=True)
        ids = ranked[first]
        points = xyz[ids]
        tree = cKDTree(points)
        pairs = tree.query_pairs(cfg.branch_radius_m, output_type="ndarray")
        if not len(pairs):
            continue
        # Fit local directions and penalize edges that cut across either local axis.
        _, nearby = tree.query(points, k=min(7, len(points)))
        neighbours = points[nearby] - points[:, None]
        cov = np.einsum("nki,nkj->nij", neighbours, neighbours)
        _, basis = np.linalg.eigh(cov)
        tangents = basis[:, :, -1]
        a, b = pairs.T
        delta = points[b] - points[a]
        lengths = np.maximum(np.linalg.norm(delta, axis=1), 1e-8)
        direction = delta / lengths[:, None]
        alignment_a = np.abs(np.einsum("ij,ij->i", direction, tangents[a]))
        alignment_b = np.abs(np.einsum("ij,ij->i", direction, tangents[b]))
        confidence = semantic[ids, label] * skeleton[ids]
        at_junction = np.maximum(junction[ids[a]], junction[ids[b]]) >= 0.5
        # Keep immediate local edges and allow changes of direction near junctions.
        keep = (np.minimum(alignment_a, alignment_b) >= 0.35) | at_junction
        keep |= lengths <= 2 * cfg.branch_voxel_m
        weights = lengths * (2.0 - 0.5 * (alignment_a + alignment_b))
        graph = coo_matrix((weights[keep], (a[keep], b[keep])), shape=(len(ids), len(ids))).tocsr()
        graph = graph + graph.T
        n, membership = connected_components(graph, directed=False)
        for component in range(n):
            rows = np.flatnonzero(membership == component)
            if len(rows) >= 2:
                yield (name, points[rows], tangents[rows], confidence[rows], junction[ids[rows]],
                       graph[rows][:, rows])


def find_attachment(curves, organ, points, directions, confidence, junction, cfg):
    best = None
    for curve_id, curve in enumerate(curves):
        if not transition_allowed(curve.organ, organ):
            continue
        distance, fractions, parent_direction = project_onto_curve(points, curve.xyz)
        eligible = distance <= cfg.max_attachment_m
        if not eligible.any():
            continue
        # Prefer locally supported, transverse junctions and short bridges.
        position = at_fraction(curve.xyz, fractions)
        bridge = points - position
        bridge_length = np.linalg.norm(bridge, axis=1)
        bridge_alignment = np.abs(np.einsum("ij,ij->i", directions, bridge))
        bridge_alignment /= np.maximum(bridge_length, 1e-9)
        turn = np.abs(np.einsum("ij,ij->i", directions, parent_direction))
        score = (distance / cfg.max_attachment_m + 0.20 * (1 - confidence)
                 + 0.15 * turn + 0.15 * (1 - junction)
                 + 0.15 * (1 - bridge_alignment) * (bridge_length > cfg.branch_voxel_m))
        base = int(np.argmin(np.where(eligible, score, np.inf)))
        candidate = (float(score[base]), curve_id, base, float(fractions[base]))
        if best is None or candidate < best:
            best = candidate
    return best


def trace_branches(stem, evidence, cfg):
    curves = [Curve(stem, "main_stem")]
    pending = sorted(branch_components(evidence, cfg), key=lambda component: -len(component[1]))
    unresolved = []
    while pending:
        remaining = []
        before = len(curves)
        for organ, points, directions, confidence, junction, graph in pending:
            candidate = find_attachment(curves, organ, points, directions, confidence, junction, cfg)
            if candidate is None:
                remaining.append((organ, points, directions, confidence, junction, graph))
                continue
            score, parent, base, fraction = candidate
            distances, predecessors = dijkstra(graph, directed=False, indices=base, return_predecessors=True)
            tip = int(np.argmax(distances))
            path = [tip]
            while path[-1] != base:
                path.append(int(predecessors[path[-1]]))
            path = path[::-1]
            xyz = points[path].copy()
            if arc_lengths(xyz)[-1] < cfg.branch_min_length_m:
                unresolved.append({"organ": organ, "point_count": len(points), "reason": "short_trace"})
                continue
            if len(xyz) > 2:
                xyz[1:-1] = (xyz[:-2] + 2 * xyz[1:-1] + xyz[2:]) / 4
            curves.append(Curve(xyz, organ, parent, fraction, float(confidence[path].mean()),
                                float(np.exp(-score))))
        if len(curves) == before:
            unresolved.extend({"organ": organ, "point_count": len(points), "reason": "no_supported_attachment"}
                              for organ, points, *_ in remaining)
            break
        pending = remaining
    return curves, unresolved


def assemble_graph(curves, unresolved, evidence, data, cfg):
    """Insert junctions by arc length and emit the existing connected-tree schema."""
    xyz, semantic, skeleton, _ = evidence
    organs = {"main_stem": SemanticClass.MAIN_STEM, "side_stem": SemanticClass.SIDE_STEM,
              "leaf_structure": SemanticClass.LEAF}
    labels = semantic.argmax(axis=1)
    support = {}
    for name, label in organs.items():
        present = (labels == label) & (skeleton >= cfg.branch_skeleton_probability)
        if present.any():
            support[name] = (cKDTree(xyz[present]), semantic[present, label] * skeleton[present])
    junctions = [[] for _ in curves]
    for i, curve in enumerate(curves[1:], 1):
        junctions[curve.parent].append((i, curve.attachment))
    nodes, edges, attachment_nodes = [], [], {}
    attachment_info = []
    for i, curve in enumerate(curves):
        length = arc_lengths(curve.xyz)
        original = length / max(length[-1], 1e-9)
        fractions = np.unique(np.r_[original, [fraction for _, fraction in junctions[i]]])
        points = at_fraction(curve.xyz, fractions)
        chain_start = len(nodes)
        for child, fraction in junctions[i]:
            attachment_nodes[child] = chain_start + int(np.searchsorted(fractions, fraction))
        confidence = np.full(len(points), 0.5 if i == 0 else curve.confidence)
        supported = np.zeros(len(points), dtype=bool)
        if curve.organ in support:
            tree, scores = support[curve.organ]
            distance, indices = tree.query(points)
            supported = distance <= 2 * cfg.branch_voxel_m
            confidence[supported] = scores[indices[supported]]
        for xyz_node, is_observed, score in zip(points, supported, confidence):
            node_id = len(nodes)
            provenance = "observed" if is_observed or i != 0 else "axial_latent"
            visibility = "observed" if is_observed else "inferred_unknown"
            nodes.append(GraphNode(node_id, xyz_node.tolist(), curve.organ, "continuation",
                                   float(score), visibility, seed_provenance=provenance))
            if node_id > chain_start:
                edges.append(GraphEdge(node_id - 1, node_id, "continuation", curve.confidence))
        if i:
            parent_node = attachment_nodes[i]
            edges.append(GraphEdge(parent_node, chain_start, "attachment", curve.attachment_confidence))
            gap = np.linalg.norm(np.asarray(nodes[parent_node].xyz) - points[0])
            attachment_info.append({"parent_curve": curve.parent, "child_curve": i,
                                    "parent_arc_fraction": curve.attachment,
                                    "confidence": curve.attachment_confidence,
                                    "gap_m": float(gap), "inferred_gap": bool(gap > 2 * cfg.branch_voxel_m)})
    degrees = Counter(edge.parent for edge in edges)
    for node in nodes:
        degree = degrees[node.id]
        node.topology_role = ("root" if node.id == 0 else "junction" if degree >= 2
                              else "continuation" if degree else "tip")
    graph = PlantGraph(data.plant_id, 0, nodes, edges,
                       source={"stage2_model": "aggfm", "variant": "stem_branch",
                               "visibility_basis": "stage1_centreline_support"},
                       postprocessing=[{"attachments": attachment_info, "unresolved_branches": unresolved}])
    graph.validate()
    points = data.xyz.new_tensor([node.xyz for node in nodes])
    pairs = torch.as_tensor([(e.parent, e.child) for e in edges], dtype=torch.long,
                            device=points.device).reshape(-1, 2)
    parents = torch.full((len(nodes),), -1, dtype=torch.long, device=points.device)
    parents[pairs[:, 1]] = pairs[:, 0]
    parent_flow = torch.zeros_like(points)
    parent_flow[pairs[:, 1]] = torch.nn.functional.normalize(points[pairs[:, 0]] - points[pairs[:, 1]], dim=-1)
    return Prediction(points, parent_flow, parents, pairs, torch.arange(len(nodes), device=points.device),
                      graph)
