from __future__ import annotations

from collections import defaultdict

import networkx as nx
import torch
from torch import Tensor

from tomato_recon.data.schemas import PlantSample, TopologyRole, Visibility
from tomato_recon.evaluation.skeleton_metrics import skeleton_metrics
from tomato_recon.models.stage2.graph_decode import DecodedTree
from tomato_recon.models.stage2.losses import match_nodes


def uncertainty_metrics(target: Tensor, mean: Tensor, sigma: Tensor) -> dict[str, float | None]:
    observed = (target - mean).square().mean(-1).sqrt().flatten().float()
    predicted = sigma.square().mean(-1).sqrt().flatten().float()
    normalised = ((target - mean) / sigma).abs()
    a, b = observed - observed.mean(), predicted - predicted.mean()
    denominator = a.norm() * b.norm()
    corr = float((a * b).sum() / denominator) if denominator > 1e-12 else None
    coverage = [
        float((normalised <= value).float().mean())
        for value in (0.67448975, 1.64485363, 1.95996398)
    ]
    return {
        "sigma_mean": float(sigma.mean()),
        "sigma_min": float(sigma.min()),
        "sigma_max": float(sigma.max()),
        "sigma_std": float(sigma.std(unbiased=False)),
        "sigma_p10": float(torch.quantile(sigma.float(), 0.1)),
        "sigma_p50": float(torch.quantile(sigma.float(), 0.5)),
        "sigma_p90": float(torch.quantile(sigma.float(), 0.9)),
        "latent_rmse": float((target - mean).square().mean().sqrt()),
        "sigma_error_correlation": corr,
        "coverage_50": coverage[0], "coverage_90": coverage[1], "coverage_95": coverage[2],
        "gaussian_coverage_error": sum(
            abs(value - level) for value, level in zip(coverage, (0.5, 0.9, 0.95), strict=True)
        ) / len(coverage),
    }


def _prf(prefix: str, correct: int, predicted: int, target: int) -> dict[str, float]:
    return {
        f"{prefix}_precision": correct / max(predicted, 1),
        f"{prefix}_recall": correct / max(target, 1),
        f"{prefix}_f1": 2 * correct / max(predicted + target, 1),
    }


def _branches(edges: set[tuple[int, int]]) -> list[set[tuple[int, int]]]:
    children = defaultdict(list)
    for parent, child in edges:
        children[parent].append(child)
    roots = set(children) - {child for _, child in edges}
    branches = []
    for parent, child in edges:
        if parent not in roots and len(children[parent]) == 1:
            continue
        branch = {(parent, child)}
        while len(children[child]) == 1:
            next_child = children[child][0]
            branch.add((child, next_child))
            child = next_child
        branches.append(branch)
    return branches


def _topology_metrics(
    prefix: str, parent: Tensor, root: int, mapping: dict[int, int],
    target_edges: set[tuple[int, int]], target_root: int, junctions: set[int],
) -> dict[str, float | int | None]:
    edges = {(p, c) for c, p in enumerate(parent.tolist()) if p >= 0}
    mapped = {(mapping[p], mapping[c]) for p, c in edges if p in mapping and c in mapping}
    matched_edges = mapped & target_edges
    nx_graph = nx.DiGraph()
    nx_graph.add_nodes_from(range(len(parent)))
    nx_graph.add_edges_from(edges)
    components = nx.number_weakly_connected_components(nx_graph)
    acyclic = nx.is_directed_acyclic_graph(nx_graph)
    num_roots = sum(degree == 0 for _, degree in nx_graph.in_degree())
    valid = components == 1 and acyclic and num_roots == 1 and parent[root] == -1
    predicted_junctions = {node for node, degree in nx_graph.out_degree() if degree > 1 and node != root}
    matched_junctions = junctions & {mapping[n] for n in predicted_junctions if n in mapping}
    branches = _branches(target_edges)
    eligible_parents = sum(child in mapping for child, p in enumerate(parent.tolist()) if p >= 0)
    return {
        **_prf(f"{prefix}_edge", len(matched_edges), len(edges), len(target_edges)),
        **_prf(f"{prefix}_junction", len(matched_junctions), len(predicted_junctions), len(junctions)),
        f"{prefix}_parent_accuracy": len(matched_edges) / max(eligible_parents, 1),
        f"{prefix}_root_accuracy": float(mapping.get(root) == target_root),
        f"{prefix}_branch_recovery": (
            sum(branch <= matched_edges for branch in branches) / len(branches) if branches else None
        ),
        f"{prefix}_branch_edge_recall": (
            sum(len(branch & matched_edges) / len(branch) for branch in branches) / len(branches)
            if branches else None
        ),
        f"{prefix}_connected_components": components,
        f"{prefix}_connected": float(components == 1),
        f"{prefix}_cycle": float(not acyclic),
        f"{prefix}_valid": float(valid),
    }


def evaluate_tree(
    result: DecodedTree, sample: PlantSample, *, thresholds: list[float], match_threshold: float,
) -> dict[str, float | int | None]:
    target_slots = sample.node_valid.nonzero().flatten()
    xyz = sample.node_xyz[target_slots]
    distances = torch.cdist(result.xyz, xyz)
    nearest = distances.amin(dim=0)
    matched, target = match_nodes(distances, match_threshold)
    mapping = dict(zip(matched.tolist(), target.tolist(), strict=True))
    target_parents = sample.parent_index[target_slots]
    remap = {slot: i for i, slot in enumerate(target_slots.tolist())}
    target_edges = {(remap[parent], child) for child, parent in enumerate(target_parents.tolist())
                    if parent >= 0}
    target_root = int((target_parents < 0).nonzero()[0])
    junctions = set((sample.topology_role[target_slots] == TopologyRole.JUNCTION)
                    .nonzero().flatten().tolist())
    shared = skeleton_metrics(result.xyz, xyz, threshold_m=match_threshold)
    metrics = {
        "node_chamfer_m": float(nearest.mean() + distances.amin(dim=1).mean()),
        "node_chamfer_m2": shared["node_chamfer_m2"],
        "duplicate_rate": shared["duplicate_rate"],
        "node_count": len(result.xyz), "target_node_count": len(xyz),
        "cardinality_error": abs(len(result.xyz) - len(xyz)),
        "matched_node_error_m": float(distances[matched, target].mean()) if len(matched) else None,
        "matched_nodes": len(matched),
        "repaired_parents": int((result.parent != result.raw_parent).sum()),
        "repair_fraction": float((result.parent != result.raw_parent).sum() / max(len(result.xyz) - 1, 1)),
        "fallback_node": int(result.fallback_node),
    }
    for threshold in thresholds:
        pairs, _ = match_nodes(distances, threshold)
        metrics.update(_prf(f"node_at_{threshold:g}m", len(pairs), len(result.xyz), len(xyz)))
    visibility = sample.visibility[target_slots]
    matched_target = torch.zeros_like(visibility, dtype=torch.bool)
    matched_target[target] = True
    for group, mask in {
        "observed": visibility == Visibility.OBSERVED,
        "occluded": visibility != Visibility.OBSERVED,
        "partial": visibility == Visibility.PARTIAL,
    }.items():
        metrics[f"{group}_nodes"] = int(mask.sum())
        metrics[f"{group}_recall"] = float(matched_target[mask].float().mean()) if mask.any() else None
        metrics[f"{group}_nearest_error_m"] = float(nearest[mask].mean()) if mask.any() else None
    for prefix, parent in (("raw", result.raw_parent), ("tree", result.parent)):
        metrics.update(_topology_metrics(
            prefix, parent, result.root, mapping, target_edges, target_root, junctions,
        ))
    return metrics


def aggregate(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["view"])].append(row)
    result = []
    for (dataset, view), samples in [*sorted(groups.items()), (("all", "all"), rows)]:
        values = defaultdict(list)
        for sample in samples:
            for key, value in sample.items():
                if isinstance(value, (float, int)):
                    values[key].append(value)
        result.append({
            "dataset": dataset, "view": view, "samples": len(samples),
            **{key: sum(items) / len(items) for key, items in values.items()},
        })
    return result
