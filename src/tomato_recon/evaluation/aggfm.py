"""Geometry and topology metrics under one-to-one spatial node matching."""

from collections import Counter, defaultdict
from datetime import timedelta
import time

import torch
from scipy.optimize import linear_sum_assignment

from tomato_recon.data.aggfm import from_sample, sample_points
from tomato_recon.data.schemas import ORGAN_TYPE_NAMES, OrganType
from tomato_recon.models.flow_matching.axial import soft_coverage
from tomato_recon.models.flow_matching.axial_supervision import (
    axial_targets, covered_nodes, main_stem_chain, observed_stem_coverage,
)
from tomato_recon.models.flow_matching.losses import chamfer, matched_geometry_losses
from tomato_recon.models.flow_matching.matching import match_slots
from tomato_recon.models.flow_matching.runtime import predict
from tomato_recon.models.flow_matching.seeds import SeedType


def sample_skeleton(xyz, parent, samples=8):
    children = (parent >= 0).nonzero().flatten()
    if not len(children):
        return xyz
    fraction = torch.linspace(0, 1, samples, device=xyz.device)[None, :, None]
    lines = xyz[parent[children], None] * (1 - fraction) + xyz[children, None] * fraction
    return torch.cat((xyz, lines.flatten(0, 1)))


def metrics(prediction, data, *, threshold_m=0.02):
    p, gt = prediction.node_xyz, data.target_xyz
    distances = torch.cdist(p.float(), gt.float())
    distances_cpu = distances.detach().cpu().numpy()
    rows, cols = linear_sum_assignment(distances_cpu)
    threshold = distances_cpu.dtype.type(threshold_m)
    mapping = {int(i): int(j) for i, j in zip(rows, cols) if distances_cpu[i, j] <= threshold}
    # Matching and set operations run on the CPU. Transfer complete arrays once
    # instead of synchronizing CUDA for every scalar used by a Python loop.
    edge_pairs = prediction.edges.detach().cpu().tolist()
    target_parents = data.target_parent.detach().cpu().tolist()
    predicted_parents = prediction.parent_index.detach().cpu().tolist()
    predicted_edges = {(mapping[a], mapping[b]) for a, b in edge_pairs
                       if a in mapping and b in mapping}
    gt_edges = {(parent, child) for child, parent in enumerate(target_parents) if parent >= 0}
    correct = len(predicted_edges & gt_edges)
    gt_root = [node for node, parent in enumerate(target_parents) if parent < 0]
    root_correct = mapping.get(prediction.graph.root_node_id, -1) in gt_root
    pred_degree = Counter(parent for parent in predicted_parents if parent >= 0)
    gt_degree = Counter(parent for parent in target_parents if parent >= 0)
    pred_junction = [node for node, degree in pred_degree.items() if degree >= 2]
    gt_junction = {node for node, degree in gt_degree.items() if degree >= 2}
    junction_correct = sum(mapping.get(i, -1) in gt_junction for i in pred_junction)
    try:
        prediction.graph.validate()
        valid = 1.0
    except ValueError:
        valid = 0.0
    result = {
        "node_chamfer_m": float((distances.min(0).values.mean() + distances.min(1).values.mean()) / 2),
        "skeleton_chamfer_m": float(chamfer(sample_skeleton(p, prediction.parent_index),
                                                         sample_skeleton(gt, data.target_parent))),
        "count_absolute_error": abs(len(p) - len(gt)),
        "edge_precision": correct / max(len(prediction.edges), 1),
        "edge_recall": correct / max(len(gt_edges), 1),
        "parent_accuracy": correct / max(len(gt_edges), 1),
        "junction_precision": junction_correct / max(len(pred_junction), 1),
        "junction_recall": junction_correct / max(len(gt_junction), 1),
        "root_accuracy": float(root_correct),
        "root_distance_m": float((p[prediction.graph.root_node_id] - gt[gt_root[0]]).norm()),
        "tree_validity": valid,
    }
    result["junction_f1"] = 2 * result["junction_precision"] * result["junction_recall"] / max(
        result["junction_precision"] + result["junction_recall"], 1e-8)
    # Labels come from the original scan. They do not imply visibility in every partial view.
    if data.visibility is not None:
        nearest = distances.min(0).values
        for label, name in ((0, "observed"), (1, "partial"), (2, "inferred_unknown")):
            select = data.visibility == label
            if select.any():
                result[f"annotated_{name}_target_recall"] = float((nearest[select] <= threshold_m).float().mean())
                result[f"annotated_{name}_target_distance_m"] = float(nearest[select].mean())
    return result


def aggregate(rows):
    totals = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            if isinstance(value, (int, float)):
                totals[key].append(value)
    return {key: sum(values) / len(values) for key, values in totals.items()}


def necessity_metrics(bank, targets, threshold):
    probability = bank.necessity_logits.sigmoid()
    result = {
        "necessity_probabilities": probability.tolist(),
        "necessity_probability_mean": float(probability.mean()),
        "necessity_labelled_queries": int(targets.valid.sum()),
        "necessity_targets": [int(label) if valid else None
                              for label, valid in zip(targets.necessity.tolist(), targets.valid.tolist())],
        "axial_query_active": bank.active.tolist(),
    }
    if targets.valid.any():
        p = probability[targets.valid] >= threshold
        t = targets.necessity[targets.valid].bool()
        tp = int((p & t).sum())
        precision = tp / max(int(p.sum()), 1)
        recall = tp / max(int(t.sum()), 1)
        error = (bank.xyz[targets.valid] - targets.xyz[targets.valid]).norm(dim=-1)
        result.update(necessity_accuracy=float((p == t).float().mean()),
                      necessity_precision=precision, necessity_recall=recall,
                      necessity_f1=2 * precision * recall / max(precision + recall, 1e-8),
                      initial_axial_error_m=float(error.mean()))
    return result


@torch.no_grad()
def seed_metrics(seeds, prediction, data, cfg):
    observed = seeds.provenance == SeedType.OBSERVED
    observed_count = int(observed.sum())
    provisional_count = len(seeds.provisional.state) if seeds.provisional is not None else observed_count
    result = {"provisional_observed_seeds": provisional_count, "retained_observed_seeds": observed_count,
              "active_axial_seeds": len(observed) - observed_count}
    match = match_slots(seeds, data, cfg.matching, float(cfg.xyz_scale_m))
    _, _, geometry = matched_geometry_losses(seeds.state[:, :3], data, match)
    result.update({key: float(value) for key, value in geometry.items()})
    for kind in SeedType:
        key = kind.name.lower()
        slots = seeds.provenance == kind
        matched = int(slots[match.source].sum())
        survived = int(slots[prediction.source_slots].sum())
        count = int(slots.sum())
        result[f"matched_{key}_count"] = matched
        result[f"surviving_{key}_count"] = survived
        result[f"matching_coverage_{key}"] = matched / count if count else None
        result[f"survival_rate_{key}"] = survived / count if count else None

    stem = main_stem_chain(data)
    covered, coverage = observed_stem_coverage(seeds, stem, cfg.seeds)
    if len(stem.xyz):
        result.update({key: float(value) for key, value in coverage.items()})
    annotated_stem = (data.target_xyz[data.organ_type == OrganType.MAIN_STEM]
                      if data.organ_type is not None else data.target_xyz[:0])
    result["gt_main_stem_node_count"] = len(annotated_stem)
    if len(annotated_stem):
        radius = float(cfg.seeds.coverage_match_radius_m)
        confident = seeds.stem_confidence >= float(cfg.seeds.coverage_confidence_threshold)
        initial_stem = torch.cat((seeds.state[observed, :3][confident], seeds.state[~observed, :3]))
        reconstructed_stem = [node.organ_type == ORGAN_TYPE_NAMES[OrganType.MAIN_STEM]
                              for node in prediction.graph.nodes]
        pred_stem = prediction.node_xyz[prediction.node_xyz.new_tensor(reconstructed_stem, dtype=torch.bool)]
        for key, points in (("initial_main_stem_coverage", initial_stem), ("final_main_stem_coverage", pred_stem),
                            ("gt_main_stem_node_recall", prediction.node_xyz)):
            result[key] = float(covered_nodes(points, annotated_stem, radius).float().mean())
    bank = seeds.axial
    if bank is not None:
        targets = axial_targets(stem, covered, bank.relative_height)
        result.update(necessity_metrics(bank, targets, float(cfg.seeds.necessity_threshold)))
        retained_coverage, _ = soft_coverage(bank.xyz, seeds.state[observed, :3], seeds.stem_confidence,
                                             float(cfg.seeds.coverage_sigma_m))
        result.update(soft_coverage_before=float(bank.coverage.mean()), soft_coverage_after=float(retained_coverage.mean()))
    return result


def _print_sample_progress(label, completed, total, started, previous_width=0):
    elapsed = time.perf_counter() - started
    eta = timedelta(seconds=int(elapsed / completed * (total - completed))) if completed else "--:--:--"
    message = (f"{label} | Samples {completed}/{total} ({completed / total:.1%}) | "
               f"elapsed {timedelta(seconds=int(elapsed))} | ETA {eta}")
    padding = " " * max(previous_width - len(message), 0)
    print(f"\r{message}{padding}", end="\n" if completed == total else "", flush=True)
    return len(message)


@torch.no_grad()
def evaluate_dataset(model, encoder, cfg, dataset, *, steps=None, max_samples=None,
                     progress_label=None):
    rows = []
    device = next(model.parameters()).device
    sample_total = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    if sample_total <= 0:
        raise ValueError("selected evaluation split/views contain no samples")
    evaluation_started = time.perf_counter()
    progress_width = 0
    if progress_label is not None:
        progress_width = _print_sample_progress(
            progress_label, 0, sample_total, evaluation_started, progress_width)
    for index in range(sample_total):
        data = sample_points(from_sample(dataset[index]), int(cfg.model.aggfm.max_points),
                             int(cfg.seed) + index).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        prediction, seeds = predict(model, encoder, data.points_only(), cfg, steps=steps)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        runtime = time.perf_counter() - started
        row = {"plant_id": data.plant_id, "dataset": data.dataset, "view": data.view,
               **metrics(prediction, data), **seed_metrics(seeds, prediction, data, cfg.model.aggfm),
               "inference_seconds": runtime}
        rows.append(row)
        if progress_label is not None:
            progress_width = _print_sample_progress(
                progress_label, len(rows), sample_total, evaluation_started, progress_width)
    groups = defaultdict(list)
    for row in rows:
        groups[f'{row["dataset"]}/{row["view"]}'].append(row)
    return {"overall": aggregate(rows), "by_source_view": {key: aggregate(items) for key, items in groups.items()},
            "sample_count": len(rows), "samples": rows,
            "visibility_basis": "original full-scan cached annotations; partial-view visibility is not relabelled"}
