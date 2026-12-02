"""Training targets from the annotated main-stem hierarchy."""

from dataclasses import dataclass

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor
from torch.nn import functional as F

from tomato_recon.data.schemas import OrganType, TopologyRole

HEIGHT_TOLERANCE_M = 1e-6


@dataclass
class StemChain:
    xyz: Tensor
    extent: Tensor | None = None
    complete: bool = False


@torch.no_grad()
def main_stem_chain(data) -> StemChain:
    """Follow the rooted, unambiguous main-stem prefix in parent order."""
    xyz = data.target_xyz
    if xyz is None or data.organ_type is None or data.target_parent is None:
        return StemChain(data.xyz.new_empty((0, 3)))
    parents = data.target_parent.cpu().tolist()
    organs = data.organ_type.cpu().tolist()
    finite = xyz.isfinite().all(dim=1).cpu().tolist()
    roots = [i for i, parent in enumerate(parents) if parent < 0]
    if len(roots) != 1 or organs[roots[0]] != OrganType.MAIN_STEM:
        return StemChain(xyz[:0])
    roles = data.topology_role.cpu().tolist() if data.topology_role is not None else None
    if roles is not None:
        labelled_roots = [i for i, role in enumerate(roles) if role == TopologyRole.ROOT]
        if labelled_roots and labelled_roots != roots:
            return StemChain(xyz[:0])
    children = [[] for _ in parents]
    for child, parent in enumerate(parents):
        if 0 <= parent < len(parents):
            children[parent].append(child)

    chain = []
    node = roots[0]
    complete = False
    while finite[node]:
        chain.append(node)
        if roles is not None:
            has_children = bool(children[node])
            if roles[node] == TopologyRole.TIP and has_children:
                break
            if roles[node] in (TopologyRole.CONTINUATION, TopologyRole.JUNCTION) and not has_children:
                break
        stem_children = [child for child in children[node] if organs[child] == OrganType.MAIN_STEM]
        if len(stem_children) != 1:
            complete = not stem_children and all(
                OrganType.MAIN_STEM < organs[child] < OrganType.UNKNOWN for child in children[node]
            )
            break
        node = stem_children[0]
    points = xyz[chain]
    complete &= len(points) == organs.count(OrganType.MAIN_STEM)
    # Consecutive coincident annotations represent a single spatial position.
    if len(points) > 1:
        distinct = (points[1:] - points[:-1]).norm(dim=-1) > HEIGHT_TOLERANCE_M
        points = points[torch.cat((distinct.new_ones(1), distinct))]
    if not complete or len(points) < 2:
        return StemChain(points)
    z = points[:, 2]
    extent = z.max() - z[0]
    if extent <= HEIGHT_TOLERANCE_M or z.min() < z[0] - HEIGHT_TOLERANCE_M:
        return StemChain(points, complete=True)
    return StemChain(points, extent, complete=True)


def interpolate_axis(stem: StemChain, relative_height: Tensor) -> tuple[Tensor, Tensor]:
    """Intersect connected segments with height planes and mask ambiguous intersections."""
    z = stem.xyz[0, 2] + relative_height[:, None] * stem.extent
    start, end = stem.xyz[:-1], stem.xyz[1:]
    delta = end - start
    low, high = torch.minimum(start[:, 2], end[:, 2]), torch.maximum(start[:, 2], end[:, 2])
    hit = (z >= low - HEIGHT_TOLERANCE_M) & (z <= high + HEIGHT_TOLERANCE_M)
    flat = delta[:, 2].abs() <= HEIGHT_TOLERANCE_M
    weight = ((z - start[:, 2]) / delta[:, 2].masked_fill(flat, 1)).clamp(0, 1)
    intersections = start + weight[..., None] * delta
    rows = torch.arange(len(z), device=z.device)
    first = intersections[rows, hit.long().argmax(dim=1)]
    distinct = (intersections - first[:, None]).norm(dim=-1) > HEIGHT_TOLERANCE_M
    horizontal = flat & (delta.norm(dim=-1) > HEIGHT_TOLERANCE_M)
    valid = hit.any(dim=1) & ~(hit & (distinct | horizontal)).any(dim=1)
    return first, valid


@torch.no_grad()
def covered_nodes(source: Tensor, target: Tensor, radius: float) -> Tensor:
    """Maximise valid one-to-one matches before minimising their spatial distances."""
    covered = torch.zeros(len(target), dtype=torch.bool, device=target.device)
    if not len(source) or not len(target):
        return covered
    distances = torch.cdist(source.float(), target.float(), compute_mode="donot_use_mm_for_euclid_dist")
    valid = distances <= radius
    penalty = min(len(source), len(target)) + 1
    costs = (distances / radius).masked_fill(~valid, penalty)
    rows, cols = linear_sum_assignment(costs.cpu().numpy())
    rows = torch.as_tensor(rows, device=target.device)
    cols = torch.as_tensor(cols, device=target.device)
    covered[cols[valid[rows, cols]]] = True
    return covered


def observed_coverage(observed_xyz, stem_confidence, target_xyz, cfg):
    evidence = stem_confidence >= float(cfg.coverage_confidence_threshold)
    return covered_nodes(observed_xyz[evidence], target_xyz, float(cfg.coverage_match_radius_m))


@dataclass
class AxialTargets:
    xyz: Tensor
    valid: Tensor
    necessity: Tensor


@torch.no_grad()
def axial_targets(stem: StemChain, covered: Tensor, relative_height: Tensor) -> AxialTargets:
    target = torch.zeros_like(relative_height)
    if stem.extent is None:
        return AxialTargets(target.new_zeros((len(target), 3)), target.bool(), target)

    xyz, valid = interpolate_axis(stem, relative_height)
    node_height = (stem.xyz[:, 2] - stem.xyz[0, 2]) / stem.extent
    _, valid_node = interpolate_axis(stem, node_height)
    desired_height = node_height[~covered & valid_node]
    queries = valid.nonzero().flatten()
    if len(desired_height) and len(queries):
        costs = (relative_height[queries, None] - desired_height).abs()
        rows, _ = linear_sum_assignment(costs.cpu().numpy())
        target[queries[rows]] = 1
    return AxialTargets(xyz, valid, target)


@torch.no_grad()
def observed_stem_coverage(seeds, stem, cfg):
    provisional = seeds if seeds.provisional is None else seeds.provisional
    retained_xyz = seeds.state[:len(seeds.stem_confidence), :3]
    before = observed_coverage(provisional.state[:, :3], provisional.stem_confidence, stem.xyz, cfg)
    after = (before if len(retained_xyz) == len(provisional.state) else
             observed_coverage(retained_xyz, seeds.stem_confidence, stem.xyz, cfg))
    denominator = max(len(stem.xyz), 1)
    metrics = {
        "provisional_observed_seeds": len(provisional.state),
        "retained_observed_seeds": len(retained_xyz),
        "active_axial_seeds": len(seeds.state) - len(retained_xyz),
        "observed_stem_coverage_before": before.sum() / denominator,
        "observed_stem_coverage_after": after.sum() / denominator,
    }
    return before, metrics


def axial_losses(seeds, data, cfg):
    bank = seeds.axial
    stem = main_stem_chain(data)
    covered, diagnostics = observed_stem_coverage(seeds, stem, cfg.seeds)
    targets = axial_targets(stem, covered, bank.relative_height)
    xyz, logits = bank.xyz[targets.valid], bank.necessity_logits[targets.valid]
    axis = xyz.sum()
    necessity, count = logits.sum(), logits.sum()
    extent = bank.extent * 0
    scale = float(cfg.xyz_scale_m)
    if stem.extent is not None:
        extent = F.smooth_l1_loss(bank.extent / scale, stem.extent / scale)
    if len(logits):
        axis = F.smooth_l1_loss(xyz / scale, targets.xyz[targets.valid] / scale)
        positive_weight = logits.new_tensor(float(cfg.seeds.necessity_positive_weight))
        labels = targets.necessity[targets.valid]
        necessity = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=positive_weight)
        count = (logits.sigmoid().sum() - labels.sum()).abs() / len(bank.relative_height)
    return dict(axis=axis, extent=extent, necessity=necessity, necessity_count=count), diagnostics
