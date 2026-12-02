"""Ordered skeletal curves and matching that respects their parent curves."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from tomato_recon.data.schemas import ORGAN_TYPE_NAMES, OrganType


@dataclass
class Curve:
    xyz: np.ndarray
    organ: str
    parent: int | None = None
    attachment: float = 0.0
    confidence: float = 1.0
    attachment_confidence: float = 1.0


def arc_lengths(xyz):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]


def at_fraction(xyz, fraction):
    length = arc_lengths(xyz)
    return np.stack([np.interp(length[-1] * fraction, length, column) for column in xyz.T], axis=-1)


def project_onto_curve(points, xyz):
    """Closest position, arc-length fraction and segment direction for each point."""
    if len(xyz) == 1:
        return np.linalg.norm(points - xyz[0], axis=1), np.zeros(len(points)), np.zeros_like(points)
    lengths = arc_lengths(xyz)
    segments = np.diff(xyz, axis=0)
    norm = np.maximum(np.diff(lengths), 1e-9)
    unit = segments / norm[:, None]
    relative = points[:, None, :] - xyz[:-1]
    along = np.clip(np.einsum("ijk,jk->ij", relative, unit), 0.0, norm)
    distances = np.linalg.norm(relative - along[:, :, None] * unit, axis=-1)
    nearest = distances.argmin(axis=1)
    rows = np.arange(len(points))
    fraction = (lengths[nearest] + along[rows, nearest]) / max(lengths[-1], 1e-9)
    return distances[rows, nearest], fraction, unit[nearest]


def tree_curves(xyz, parents, organs, attachment_edges=()):
    """Follow same-organ continuations and preserve branch points on each parent."""
    root_ids = np.flatnonzero(np.asarray(parents) < 0)
    if len(root_ids) != 1:
        return []
    children = [[] for _ in xyz]
    for child, parent in enumerate(parents):
        if parent >= 0:
            children[parent].append(child)
    explicit = set(attachment_edges)
    curves = []
    pending = [(int(root_ids[0]), None, 0.0, None)]
    while pending:
        start, parent_curve, fraction, anchor = pending.pop()
        curve_id = len(curves)
        chain, branches = [start], []
        while children[chain[-1]]:
            node = chain[-1]
            continuation = [
                child for child in children[node]
                if organs[child] == organs[node] and (node, child) not in explicit
            ]
            previous = parents[node]
            if len(continuation) > 1 and previous >= 0:
                direction = xyz[node] - xyz[previous]

                def alignment(child):
                    outgoing = xyz[child] - xyz[node]
                    return float(direction @ outgoing / max(np.linalg.norm(outgoing), 1e-9))

                lead = max(continuation, key=alignment)
            else:
                lead = continuation[0] if continuation else None
            branches.extend((child, len(chain) - 1) for child in children[node] if child != lead)
            if lead is None:
                break
            chain.append(lead)
        path = xyz[chain] if anchor is None else np.vstack((anchor, xyz[chain]))
        curves.append(Curve(path, organs[start], parent_curve, fraction))
        length = arc_lengths(path)
        for child, position in reversed(branches):
            parent_position = position + int(anchor is not None)
            fraction = float(length[parent_position] / max(length[-1], 1e-9))
            pending.append((child, curve_id, fraction, path[parent_position]))
    return curves


def reference_curves(data):
    parents = data.target_parent.detach().cpu().tolist()
    organs = (data.organ_type.detach().cpu().tolist() if data.organ_type is not None
              else [int(OrganType.UNKNOWN)] * len(parents))
    attachments = data.target_attachments
    if attachments is None:
        official = data.metadata.get("official_gt_edge_types", [])
        attachments = [(parent, child) for child, parent in enumerate(parents)
                       if parent >= 0 and child < len(official) and official[child] == "+"]
    return tree_curves(data.target_xyz.detach().cpu().numpy(), parents,
                       [ORGAN_TYPE_NAMES.get(o, "unknown") for o in organs], attachments)


def match_curves(predicted, target, threshold_m):
    """Pair children only once their parents correspond, preferring valid matches."""
    if not predicted or not target:
        return []
    matches = [(0, 0)]
    for pred_parent, gt_parent in matches:
        pred_ids = [i for i, c in enumerate(predicted) if c.parent == pred_parent]
        gt_ids = [i for i, c in enumerate(target) if c.parent == gt_parent]
        if not pred_ids or not gt_ids:
            continue
        p_curves = [predicted[i] for i in pred_ids]
        g_curves = [target[i] for i in gt_ids]
        p_attach = at_fraction(predicted[pred_parent].xyz, np.array([c.attachment for c in p_curves]))
        g_attach = at_fraction(target[gt_parent].xyz, np.array([c.attachment for c in g_curves]))
        distance = cdist(p_attach, g_attach)
        valid = distance <= threshold_m
        for i, p in enumerate(p_curves):
            for j, g in enumerate(g_curves):
                valid[i, j] &= p.organ == g.organ or "unknown" in (p.organ, g.organ)
        # Tip distance breaks competition between branches sharing an attachment.
        tips = cdist([c.xyz[-1] for c in p_curves], [c.xyz[-1] for c in g_curves])
        cost = np.where(valid, distance / threshold_m + 0.25 * np.minimum(tips / threshold_m, 1.0),
                        2 * (min(distance.shape) + 1))
        rows, cols = linear_sum_assignment(cost)
        matches.extend((pred_ids[i], gt_ids[j]) for i, j in zip(rows, cols) if valid[i, j])
    return matches
