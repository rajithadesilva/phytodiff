"""Anatomical seeds sampled from the input point cloud."""

from dataclasses import dataclass
from enum import IntEnum

import torch
from torch import Tensor, nn

from tomato_recon.data.schemas import EncoderOutput, SemanticClass


class SeedType(IntEnum):
    OBSERVED = 0
    AXIAL_LATENT = 1


def seed_type_names(provenance: Tensor) -> list[str]:
    return [SeedType(value).name.lower() for value in provenance.detach().cpu().tolist()]


@dataclass
class AxialBank:
    xyz: Tensor
    extent: Tensor
    relative_height: Tensor
    necessity_logits: Tensor
    coverage: Tensor
    active: Tensor


@dataclass
class Seeds:
    state: Tensor
    features: Tensor
    organ_logits: Tensor
    structure: Tensor  # log(1 + root path / xyz_scale), junction probability
    provenance: Tensor | None = None
    stem_confidence: Tensor | None = None
    junction_confidence: Tensor | None = None
    provisional: "Seeds | None" = None
    axial: AxialBank | None = None


def structure_descriptor(raw: Tensor) -> Tensor:
    return torch.stack((torch.nn.functional.softplus(raw[:, 0]), raw[:, 1].sigmoid()), -1)


@torch.no_grad()
def retain_observed(seeds: Seeds, count: int, radius: float, confidence: float) -> Tensor:
    """Reserve confident stem and junction representatives, then fill in FPS order."""
    indices = torch.arange(len(seeds.state), device=seeds.state.device)
    if count == 0 or count >= len(indices):
        return indices[:count]
    xyz = seeds.state[:, :3]
    nearby_earlier = (torch.cdist(xyz, xyz) <= radius).tril(diagonal=-1)
    protected = torch.zeros_like(indices, dtype=torch.bool)
    for scores in (seeds.stem_confidence, seeds.junction_confidence):
        supported = scores >= confidence
        protected |= supported & ~(nearby_earlier & supported[None]).any(dim=1)
    selected = torch.cat((indices[protected], indices[~protected]))[:count]
    return selected.sort().values


@torch.no_grad()
def diverse_indices(xyz: Tensor, priority: Tensor, count: int, min_distance: float = 0.0) -> Tensor:
    """Confidence-weighted farthest sampling, without selecting an index twice."""
    count = min(count, len(xyz))
    if count == 0:
        return torch.empty(0, dtype=torch.long, device=xyz.device)
    distance = torch.full_like(priority, torch.inf)
    available = torch.ones_like(priority, dtype=torch.bool)
    selected = []
    index = priority.argmax()
    for _ in range(count):
        selected.append(index)
        available[index] = False
        distance = torch.minimum(distance, (xyz - xyz[index]).square().sum(-1))
        available &= distance > min_distance ** 2
        if not available.any():
            break
        index = (distance * (0.25 + priority)).masked_fill(~available, -1).argmax()
    return torch.stack(selected)


class AnatomicalSeeds(nn.Module):
    def __init__(self, point_dim, cfg):
        super().__init__()
        self.cfg = cfg
        width = int(cfg.hidden_dim)
        self.feature_projection = nn.Linear(point_dim + 7, width)
        self.organ_head = nn.Linear(width, 5)
        self.structure_head = nn.Linear(width, 2)
        self.class_embedding = nn.Embedding(5, width) if cfg.anatomical_embedding else None

    def forward(self, output: EncoderOutput) -> Seeds:
        xyz, feat = output.point_xyz[0], output.point_features[0]
        semantic = output.semantic_logits[0].softmax(-1)
        skel = output.skeleton_logits[0, :, 0]
        skeleton_probability = skel.sigmoid()
        junction = output.junction_logits[0, :, 0].sigmoid()
        shifted = xyz + output.centreline_offset[0]
        indices = diverse_indices(shifted.detach(), (skeleton_probability + junction).detach(),
                                  int(self.cfg.observed_seeds), float(self.cfg.min_seed_distance_m))
        features = self.feature_projection(torch.cat((
            feat[indices], semantic[indices], skeleton_probability[indices, None],
            junction[indices, None],
        ), -1))
        state = torch.cat((shifted[indices], skel[indices, None].clamp(-3, 3)), -1)
        organs = self.organ_head(features)
        # Stage 1 semantics: background, leaf, main stem, support, side stem.
        # Skeleton organ labels use a different ordering; map explicitly.
        prior = torch.stack((semantic[:, 2], semantic[:, 4], semantic[:, 1],
                             semantic[:, 0] * 0, semantic[:, 0] + semantic[:, 3]), -1)
        prior = prior[indices].clamp_min(1e-5).log()
        organs = organs + prior
        structure = structure_descriptor(self.structure_head(features))
        if self.class_embedding is not None:
            features = features + organs.softmax(-1) @ self.class_embedding.weight
        return Seeds(state, features, organs, structure,
                     provenance=torch.full_like(indices, SeedType.OBSERVED),
                     stem_confidence=semantic[indices, SemanticClass.MAIN_STEM] * skeleton_probability[indices],
                     junction_confidence=junction[indices])
