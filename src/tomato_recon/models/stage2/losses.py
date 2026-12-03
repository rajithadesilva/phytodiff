from __future__ import annotations

from collections.abc import Mapping

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor
from torch.nn import functional as F

from tomato_recon.data.schemas import TopologyRole
from tomato_recon.models.stage2.autoencoder import GraphPrediction, Skeleton


@torch.no_grad()
def match_nodes(cost: Tensor, threshold: float | None = None) -> tuple[Tensor, Tensor]:
    """Minimise cost; with a threshold, maximise feasible match count first."""
    if threshold is not None:
        feasible = cost <= threshold
        penalty = (min(cost.shape) + 1) * max(threshold, 1e-6)
        cost = cost.masked_fill(~feasible, penalty)
    row, column = linear_sum_assignment(cost.detach().float().cpu().numpy())
    row = torch.as_tensor(row, device=cost.device)
    column = torch.as_tensor(column, device=cost.device)
    if threshold is not None:
        keep = feasible[row, column]
        row, column = row[keep], column[keep]
    return row, column


def graph_losses(
    prediction: GraphPrediction, target: Skeleton, weights: Mapping[str, float], *,
    match_root: float = 0, match_junction: float = 0,
) -> dict[str, Tensor]:
    keys = ("chamfer", "coordinate", "existence", "cardinality", "parent", "root",
            "edge_vector", "junction", "organ", "role")
    zero = prediction.xyz.sum() * 0
    losses = dict.fromkeys(keys, zero)
    for i, valid in enumerate(target.valid):
        target_slots = valid.nonzero().flatten()
        xyz = target.xyz[i, target_slots]
        if len(xyz) > prediction.xyz.size(1) or not len(xyz):
            raise ValueError("target skeleton must have between one and max_nodes valid nodes")
        parent = target.parent[i, target_slots]
        roots = parent < 0
        junctions = target.role[i, target_slots] == TopologyRole.JUNCTION
        distance = torch.cdist(prediction.xyz[i], xyz)
        with torch.no_grad():
            cost = distance
            if match_root:
                cost = cost + match_root * (prediction.root[i].sigmoid()[:, None] - roots.float()).abs()
            if match_junction:
                junction_cost = prediction.junction[i].sigmoid()[:, None] - junctions.float()
                cost = cost + match_junction * junction_cost.abs()
            slots, assignment = match_nodes(cost)
        foreground = torch.zeros_like(prediction.existence[i])
        foreground[slots] = 1
        remap = torch.full_like(valid, -1, dtype=torch.long)
        remap[target_slots[assignment]] = slots
        root_slots = remap[target_slots[roots]]
        children = ~roots[assignment]
        matched_parent_slots = remap[parent[assignment][children]]
        predicted_nodes = prediction.xyz[i, slots]
        matched_nodes = xyz[assignment]
        active_distance = distance[slots]
        chamfer = active_distance.amin(0).square().mean() + active_distance.amin(1).square().mean()
        losses["chamfer"] = losses["chamfer"] + chamfer
        losses["coordinate"] = losses["coordinate"] + F.smooth_l1_loss(predicted_nodes, matched_nodes)
        existence = F.binary_cross_entropy_with_logits(prediction.existence[i], foreground)
        losses["existence"] = losses["existence"] + existence
        expected_count = prediction.existence[i].sigmoid().sum()
        losses["cardinality"] = losses["cardinality"] + (
            (expected_count - len(xyz)) / len(foreground)
        ).square()
        losses["root"] = losses["root"] + F.cross_entropy(prediction.root[i:i + 1], root_slots)
        if len(matched_parent_slots):
            child_slots = slots[children]
            parent_loss = F.cross_entropy(prediction.parent[i, child_slots], matched_parent_slots)
            losses["parent"] = losses["parent"] + parent_loss
            pred_edge = prediction.xyz[i, child_slots] - prediction.xyz[i, matched_parent_slots]
            target_edge = matched_nodes[children] - target.xyz[i, parent[assignment][children]]
            losses["edge_vector"] = losses["edge_vector"] + F.smooth_l1_loss(pred_edge, target_edge)
        if prediction.junction is not None:
            losses["junction"] = losses["junction"] + F.binary_cross_entropy_with_logits(
                prediction.junction[i, slots], junctions[assignment].float()
            )
        for name in ("organ", "role"):
            logits = getattr(prediction, name)
            if logits is not None:
                labels = getattr(target, name)[i, target_slots[assignment]]
                losses[name] = losses[name] + F.cross_entropy(logits[i, slots], labels)
    losses = {key: value / len(target.xyz) for key, value in losses.items()}
    losses["graph"] = sum(weights[key] * losses[key] for key in keys if weights[key]) + zero
    return losses


def observation_consistency(
    prediction: GraphPrediction, candidates: Tensor, probability: Tensor, valid: Tensor, *,
    probability_min: float, max_candidates: int, huber_m: float, existence_threshold: float,
) -> Tensor:
    """Weighted, one-sided distance from observed centreline points to decoded segments."""
    losses = []
    for i, xyz in enumerate(prediction.xyz):
        with torch.no_grad():
            selected = valid[i] & (probability[i] >= probability_min)
            weights, indices = probability[i].masked_fill(~selected, 0).topk(
                min(max_candidates, len(selected))
            )
            active = active_slots(prediction.existence[i], existence_threshold)
            root = prediction.root[i, active].argmax()
            parent = prediction.parent[i][active[:, None], active].argmax(dim=1)
            parent[root] = root
        start, end = xyz[active[parent]], xyz[active]
        direction = end - start
        offset = candidates[i, indices, None, :] - start
        fraction = (offset * direction).sum(-1) / direction.square().sum(-1).clamp_min(1e-12)
        distance = (offset - fraction.clamp(0, 1)[..., None] * direction).norm(dim=-1).amin(-1)
        robust = F.huber_loss(distance, torch.zeros_like(distance), delta=huber_m, reduction="none")
        losses.append((robust * weights).sum() / weights.sum().clamp_min(1e-8))
    return torch.stack(losses).mean()


def active_slots(logits: Tensor, threshold: float) -> Tensor:
    slots = (logits.sigmoid() >= threshold).nonzero().flatten()
    return slots if len(slots) else logits.argmax().view(1)
