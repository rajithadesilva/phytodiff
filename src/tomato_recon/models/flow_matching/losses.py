"""Masked flow, endpoint, parent, anatomical and geometric supervision."""

import torch
from torch.nn import functional as F

from .axial_supervision import axial_losses
from .flow import interpolate, supervised_endpoint
from .matching import match_slots, target_structure
from .transformer import parent_mask

MIN_EDGE_LENGTH_M = 1e-6


def _inverse_match(target_count, match):
    inverse = match.source.new_full((target_count,), -1)
    inverse[match.target] = match.source
    return inverse


def parent_targets(count, data, match):
    result = torch.full((count,), -100, dtype=torch.long, device=match.source.device)
    inverse = _inverse_match(len(data.target_xyz), match)
    target_parent = data.target_parent[match.target]
    rows = (target_parent >= 0)
    source, parent = match.source[rows], inverse[target_parent[rows]]
    valid = (parent >= 0) & (parent != source)
    result[source[valid]] = parent[valid]
    return result


def chamfer(a, b):
    if not len(a) or not len(b):
        return a.sum() * 0
    d = torch.cdist(a.float(), b.float())
    return (d.min(0).values.mean() + d.min(1).values.mean()) / 2


def edge_vector_loss(predicted_vectors, target_vectors, full_target_lengths):
    if not len(predicted_vectors):
        return predicted_vectors.sum()
    scale = full_target_lengths.detach().quantile(0.5).clamp_min(MIN_EDGE_LENGTH_M)
    return ((predicted_vectors - target_vectors) / scale).square().sum(dim=-1).mean()


def _turning_cosine(first, second):
    denominator = first.norm(dim=-1) * second.norm(dim=-1) + MIN_EDGE_LENGTH_M**2
    return (first * second).sum(dim=-1) / denominator


def curvature_loss(predicted_in, predicted_out, target_in, target_out):
    if not len(predicted_out):
        return predicted_out.sum()
    return (_turning_cosine(predicted_in, predicted_out)
            - _turning_cosine(target_in, target_out)).abs().mean()


def matched_geometry_losses(predicted_xyz, data, match):
    """Compare directed edges and same-branch turns on the matched GT hierarchy."""
    dtype = torch.promote_types(predicted_xyz.dtype, torch.float32)
    predicted_xyz = predicted_xyz.to(dtype)
    target_xyz = data.target_xyz.detach().to(dtype)
    parent = data.target_parent
    count = len(parent)
    nodes = torch.arange(count, device=parent.device)
    has_parent = (parent >= 0) & (parent < count) & (parent != nodes)
    safe_parent = parent.clamp(0, max(count - 1, 0))
    target_vectors = target_xyz - target_xyz[safe_parent]
    lengths = target_vectors.norm(dim=-1)
    valid_edge = has_parent & torch.isfinite(lengths) & (lengths > MIN_EDGE_LENGTH_M)

    # Use the full topology so an unmatched sibling still marks a junction.
    child_count = torch.zeros_like(parent).scatter_add_(0, safe_parent, has_parent.long())
    valid_triplet = (valid_edge & valid_edge[safe_parent] & (child_count[safe_parent] == 1)
                     & (safe_parent[safe_parent] != nodes))

    inverse = _inverse_match(count, match)
    matched = inverse >= 0
    matched_edge = valid_edge & matched & matched[safe_parent]
    matched_triplet = valid_triplet & matched_edge & matched_edge[safe_parent]
    edge_children = matched_edge.nonzero(as_tuple=True)[0]
    triplet_children = matched_triplet.nonzero(as_tuple=True)[0]
    centers = safe_parent[triplet_children]
    predicted_centers = predicted_xyz[inverse[centers]]
    vector = edge_vector_loss(
        predicted_xyz[inverse[edge_children]] - predicted_xyz[inverse[safe_parent[edge_children]]],
        target_vectors[edge_children], lengths[valid_edge],
    )
    curvature = curvature_loss(
        predicted_centers - predicted_xyz[inverse[safe_parent[centers]]],
        predicted_xyz[inverse[triplet_children]] - predicted_centers,
        target_vectors[centers], target_vectors[triplet_children],
    )
    diagnostics = {
        "matched_edge_count": len(edge_children),
        "matched_edge_coverage": len(edge_children) / valid_edge.sum().clamp_min(1),
        "matched_triplet_count": len(triplet_children),
        "matched_triplet_coverage": len(triplet_children) / valid_triplet.sum().clamp_min(1),
    }
    return vector, curvature, diagnostics


def training_loss(model, seeds, memory, data, cfg, *, time=None):
    match = match_slots(seeds, data, cfg.matching, float(cfg.xyz_scale_m))
    endpoint = supervised_endpoint(seeds, data, match, cfg)
    time = torch.rand((), device=endpoint.device) if time is None else endpoint.new_tensor(time)
    state, target_velocity = interpolate(seeds.state, endpoint, time)
    output = model(state, time, seeds, memory)
    predicted_endpoint = state + (1 - time) * output["velocity"]
    scale = state.new_tensor([float(cfg.xyz_scale_m)] * 3 + [float(cfg.existence_scale)])
    flow = F.mse_loss(output["velocity"] / scale, target_velocity / scale)
    active = torch.zeros(len(state), dtype=torch.bool, device=state.device)
    active[match.source] = True
    exist = F.binary_cross_entropy_with_logits(predicted_endpoint[:, 3], active.float())
    # Parent/role heads are time-conditioned and supervised at the sampled t.
    targets = parent_targets(len(state), data, match)
    mask = parent_mask(output["parent_logits"], active)
    logits = output["parent_logits"].masked_fill(~mask, -1e4)
    valid_parent = targets >= 0
    zero = output["velocity"].sum() * 0
    parent = F.cross_entropy(logits[valid_parent], targets[valid_parent]) if valid_parent.any() else zero
    role = zero
    if data.topology_role is not None:
        labels = data.topology_role[match.target]
        valid = (labels >= 0) & (labels < 4)
        if valid.any():
            role = F.cross_entropy(output["role_logits"][match.source[valid]], labels[valid])
    geom, structure, organ = zero, zero, zero
    if len(match.source):
        # Only matched slots enter geometry. Unmatched GT remains represented in
        # Chamfer, so partial OT cannot hide uncovered branches in the diagnostics.
        geom = chamfer(predicted_endpoint[match.source, :3], data.target_xyz) / cfg.xyz_scale_m
        descriptor = target_structure(data.target_xyz, data.target_parent, data.topology_role,
                                       float(cfg.xyz_scale_m))
        structure = F.smooth_l1_loss(seeds.structure[match.source], descriptor[match.target])
        if data.organ_type is not None:
            labels = data.organ_type[match.target]
            known = (labels >= 0) & (labels < 4)
            if known.any():
                organ = F.cross_entropy(seeds.organ_logits[match.source[known]], labels[known])
                organ = organ + F.cross_entropy(output["organ_logits"][match.source[known]], labels[known])
    geom = geom + cfg.loss.structure * structure + cfg.loss.organ * organ
    losses = dict(flow=flow, exist=exist, parent=parent, role=role, geom=geom)
    total = sum(float(cfg.loss[name]) * value for name, value in losses.items())
    vector, curvature, geometry_diagnostics = matched_geometry_losses(predicted_endpoint[:, :3], data, match)
    vector_weight, curvature_weight = float(cfg.loss.edge_vector), float(cfg.loss.curvature)
    weighted_vector, weighted_curvature = vector_weight * vector, curvature_weight * curvature
    if vector_weight:
        total = total + weighted_vector
    if curvature_weight:
        total = total + weighted_curvature
    auxiliary = {}
    if seeds.axial is not None:
        auxiliary, coverage = axial_losses(seeds, data, cfg)
        total = total + sum(float(cfg.loss[name]) * value for name, value in auxiliary.items())
        geometry_diagnostics.update(coverage)
    return {
        "loss": total, **losses, "structure": structure, "organ": organ,
        "edge_vector": vector, "curvature": curvature,
        "weighted_edge_vector": weighted_vector, "weighted_curvature": weighted_curvature,
        **geometry_diagnostics, **auxiliary,
    }, match.diagnostics
