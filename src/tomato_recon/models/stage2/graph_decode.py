from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import torch
from torch import Tensor

from tomato_recon.data.schemas import GraphEdge, GraphNode, ORGAN_TYPE_NAMES, PlantGraph, OrganType
from tomato_recon.models.stage2.autoencoder import GraphPrediction
from tomato_recon.models.stage2.losses import active_slots


@dataclass
class DecodedTree:
    graph: PlantGraph
    xyz: Tensor
    root: int
    parent: Tensor
    raw_parent: Tensor
    fallback_node: bool


def maximum_tree(scores: np.ndarray, root: int) -> np.ndarray:
    """Chu–Liu/Edmonds for dense scores indexed by child then parent, with fixed root."""
    count = len(scores)
    if count == 1:
        return np.array([-1])
    best = scores.argmax(axis=1)
    best[root] = -1
    unconstrained = nx.DiGraph()
    unconstrained.add_nodes_from(range(count))
    unconstrained.add_edges_from((int(p), i) for i, p in enumerate(best) if p >= 0)
    try:
        cycle = [child for _, child in nx.find_cycle(unconstrained)]
    except nx.NetworkXNoCycle:
        return best

    outside = np.setdiff1d(np.arange(count), cycle)
    # Contract one cycle. Entering it replaces one selected edge, so subtract
    # that edge's score. Leaving uses the best parent anywhere inside the cycle.
    entering = scores[np.ix_(cycle, outside)] - scores[cycle, best[cycle]][:, None]
    leaving = scores[np.ix_(outside, cycle)]
    entry = entering.argmax(axis=0)
    departure = leaving.argmax(axis=1)
    merged = len(outside)
    contracted = np.full((merged + 1, merged + 1), -np.inf)
    contracted[:merged, :merged] = scores[np.ix_(outside, outside)]
    contracted[merged, :merged] = entering[entry, np.arange(merged)]
    contracted[:merged, merged] = leaving[np.arange(merged), departure]
    tree = maximum_tree(contracted, int(np.searchsorted(outside, root)))
    for index, parent in enumerate(tree[:-1]):
        if parent >= 0:
            best[outside[index]] = cycle[departure[index]] if parent == merged else outside[parent]
    entry_parent = tree[merged]
    best[cycle[entry[entry_parent]]] = outside[entry_parent]
    return best


@torch.no_grad()
def decode_tree(
    prediction: GraphPrediction, index: int, *, plant_id: str, threshold: float = 0.5,
) -> DecodedTree:
    logits = prediction.existence[index].cpu()
    slots = active_slots(logits, threshold)
    xyz = prediction.xyz[index, slots].float().cpu()
    root = int(prediction.root[index, slots].argmax())
    scores = prediction.parent[index].float().cpu()[slots[:, None], slots]
    scores.fill_diagonal_(-torch.inf)
    raw = scores.argmax(1)
    raw[root] = -1
    parent = torch.from_numpy(maximum_tree(scores.numpy(), root))
    changed = int((parent != raw).sum())
    fallback = bool(logits[slots].sigmoid().max() < threshold)
    organ = (
        prediction.organ[index, slots].argmax(dim=-1).cpu().tolist()
        if prediction.organ is not None else [int(OrganType.UNKNOWN)] * len(slots)
    )
    children = torch.bincount(parent[parent >= 0], minlength=len(slots))
    nodes = [
        GraphNode(
            id=i, xyz=point.tolist(), organ_type=ORGAN_TYPE_NAMES[organ[i]],
            topology_role=("root" if i == root else "junction" if children[i] > 1
                           else "tip" if children[i] == 0 else "continuation"),
            existence_confidence=float(logits[slot].sigmoid()), visibility="inferred_unknown",
            source_slot=int(slot),
        )
        for i, (slot, point) in enumerate(zip(slots, xyz, strict=True))
    ]
    parent_probabilities = scores.softmax(dim=1) if len(slots) > 1 else scores.new_zeros((1, 1))
    edges = [
        GraphEdge(
            parent=p, child=i, edge_type="continuation" if organ[p] == organ[i] else "attachment",
            confidence=float(parent_probabilities[i, p]),
        )
        for i, p in enumerate(parent.tolist()) if p >= 0
    ]
    graph = PlantGraph(
        plant_id=plant_id, root_node_id=root, nodes=nodes, edges=edges,
        postprocessing=[{"method": "maximum_spanning_arborescence", "parent_changes": changed,
                         "fallback_node": fallback}],
    )
    graph.validate()
    return DecodedTree(graph, xyz, root, parent, raw, fallback)
