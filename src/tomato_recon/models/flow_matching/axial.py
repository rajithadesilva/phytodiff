"""Point-conditioned axial hypotheses, soft coverage and candidate activation."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tomato_recon.data.schemas import OrganType, SemanticClass

from .seeds import AxialBank, Seeds, SeedType, structure_descriptor


def soft_coverage(xyz: Tensor, observed_xyz: Tensor, confidence: Tensor, sigma: float) -> tuple[Tensor, Tensor]:
    """Return confidence-weighted coverage and the nearest seed distance in metres."""
    if not len(observed_xyz):
        return xyz.new_zeros(len(xyz)), xyz.new_full((len(xyz),), 4 * sigma)
    distance = torch.cdist(xyz.float(), observed_xyz.float(), compute_mode="donot_use_mm_for_euclid_dist")
    coverage = (-0.5 * (distance / sigma).square()).exp() * confidence
    return coverage.amax(dim=1), distance.amin(dim=1)


def activation_mask(relative_height, logits, coverage, cfg):
    if cfg.mode == "fixed_axial":
        count = int(cfg.fixed_axial_count)
        active = torch.zeros_like(relative_height, dtype=torch.bool)
        if count == 1:
            active[(len(active) - 1) // 2] = True
        elif count:
            indices = torch.linspace(0, len(active) - 1, count, device=active.device).round().long()
            active[indices] = True
        return active
    scores = logits.sigmoid() if cfg.activation == "learned" else 1 - coverage
    return scores >= float(cfg.necessity_threshold)


class AxialCurveHead(nn.Module):
    def __init__(self, global_dim, cfg, count, *, free_height=False):
        super().__init__()
        self.cfg = cfg.seeds
        self.scale = float(cfg.xyz_scale_m)
        width, heads = int(cfg.hidden_dim), int(cfg.heads)
        self.queries = nn.Embedding(count, width)
        self.global_projection = nn.Linear(global_dim, width)
        self.height_embedding = nn.Sequential(nn.Linear(1, width), nn.GELU(), nn.Linear(width, width))
        self.extent_head = nn.Sequential(nn.Linear(2 * width + 3, width), nn.GELU(), nn.Linear(width, 4))
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        self.self_norm = nn.LayerNorm(width)
        self.displacement = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, 3 if free_height else 2),
        )

    def forward(self, output, memory, anchor_xyz):
        points = output.point_xyz[0]
        lower, upper = points.amin(dim=0), points.amax(dim=0)
        span = upper - lower
        context = self.global_projection(output.global_feature[0])
        extent_features = torch.cat((context, memory.mean(dim=0), torch.log1p(span / self.scale)))
        parameters = self.extent_head(extent_features)
        reference_height = span[2].clamp_min(self.scale)
        base = lower[2] + reference_height * parameters[0]
        extent = reference_height * F.softplus(parameters[1] + 0.5413) + 1e-5
        centre = (lower[:2] + upper[:2]) / 2 + self.scale * parameters[2:]

        height = torch.linspace(0, 1, self.queries.num_embeddings, device=points.device, dtype=points.dtype)
        z = base + height * extent
        queries = self.queries.weight + context + self.height_embedding(height[:, None])
        strength = float(self.cfg.height_attention_bias)
        bias = (-0.5 * strength * ((z[:, None] - anchor_xyz[:, 2]) / reference_height).square()
                if strength else None)
        attended, _ = self.cross_attention(queries, memory, memory, attn_mask=bias, need_weights=False)
        queries = self.cross_norm(queries + attended)
        coordinated, _ = self.self_attention(queries, queries, queries, need_weights=False)
        queries = self.self_norm(queries + coordinated)
        delta = self.scale * self.displacement(queries)
        if delta.shape[-1] == 3:
            z = z + delta[:, 2]
        xyz = torch.cat((centre + delta[:, :2], z[:, None]), dim=-1)
        return xyz, queries, height, extent, context


class AxialSeedGenerator(AxialCurveHead):
    def __init__(self, global_dim, cfg):
        super().__init__(global_dim, cfg, int(cfg.seeds.max_axial_queries))
        width = int(cfg.hidden_dim)
        self.necessity_head = nn.Sequential(nn.Linear(2 * width + 4, width), nn.GELU(), nn.Linear(width, 1))
        self.existence_head = nn.Linear(width, 1)
        self.organ_head = nn.Linear(width, len(OrganType))
        self.structure_head = nn.Linear(width, 2)

    def forward(self, output, memory, anchor_xyz, observed):
        xyz, queries, height, extent, context = super().forward(output, memory, anchor_xyz)
        sigma = float(self.cfg.coverage_sigma_m)
        coverage, nearest = soft_coverage(xyz, observed.state[:, :3], observed.stem_confidence, sigma)
        points = output.point_xyz[0]
        shifted = points + output.centreline_offset[0]
        distance = torch.cdist(xyz.float(), shifted.float())
        local_weights = (-0.5 * (distance / sigma).square()).exp()
        point_confidence = (output.semantic_logits[0].softmax(-1)[:, SemanticClass.MAIN_STEM]
                            * output.skeleton_logits[0, :, 0].sigmoid())
        density = local_weights.mean(dim=1)
        confidence = (local_weights @ point_confidence.float()) / local_weights.sum(dim=1).clamp_min(1e-6)
        evidence = torch.stack((coverage, torch.log1p(nearest / sigma), density, confidence), dim=-1)
        logits = self.necessity_head(torch.cat((queries, evidence, context.expand_as(queries)), dim=-1))[:, 0]
        active = activation_mask(height, logits, coverage, self.cfg)

        features = queries[active]
        state = torch.cat((xyz[active], self.existence_head(features).clamp(-3, 3)), dim=-1)
        prior = features.new_zeros(len(OrganType))
        prior[OrganType.MAIN_STEM] = float(self.cfg.stem_prior_strength)
        organs = self.organ_head(features) + prior
        structure = structure_descriptor(self.structure_head(features))
        provenance = torch.full_like(active.nonzero().flatten(), SeedType.AXIAL_LATENT)
        return Seeds(state, features, organs, structure, provenance), AxialBank(
            xyz, extent, height, logits, coverage, active,
        )
