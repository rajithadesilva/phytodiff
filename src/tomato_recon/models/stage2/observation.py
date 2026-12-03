from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from tomato_recon.data.schemas import EncoderOutput, PlantBatch
from tomato_recon.models.encoders.base import PointEncoder, masked_mean
from tomato_recon.models.stage2.attention import QueryBlock


PREDICTOR_FEATURES = {
    "point_features": "point_features",
    "semantic": "semantic_logits",
    "skeleton": "skeleton_logits",
    "offset": "centreline_offset",
    "junction": "junction_logits",
}


@dataclass
class Observation:
    xyz: Tensor
    rgb: Tensor
    normals: Tensor
    valid: Tensor

    @classmethod
    def from_batch(cls, batch: PlantBatch) -> Observation:
        return cls(batch.xyz, batch.rgb, batch.normals, batch.point_valid)

    def to(self, device: torch.device) -> Observation:
        return Observation(*(value.to(device) for value in vars(self).values()))


@dataclass
class PointContext:
    tokens: Tensor
    valid: Tensor
    global_feature: Tensor


class Stage1Features(nn.Module):
    def __init__(self, encoder: PointEncoder, *, frozen: bool = True) -> None:
        super().__init__()
        self.encoder = encoder
        self.frozen = frozen
        if frozen:
            self.encoder.requires_grad_(False).eval()

    def train(self, mode: bool = True) -> Stage1Features:
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def forward(self, observation: Observation) -> EncoderOutput:
        valid = observation.valid[..., None]
        xyz = observation.xyz.masked_fill(~valid, 0)
        features = torch.cat((observation.rgb, observation.normals), dim=-1).masked_fill(~valid, 0)
        if self.frozen:
            with torch.no_grad():
                return self.encoder(xyz, features, observation.valid)
        return self.encoder(xyz, features, observation.valid)


class LatentPredictor(nn.Module):
    def __init__(
        self, queries: Tensor, *, hidden_dim: int, heads: int, layers: int,
        point_dim: int, global_dim: int, semantic_dim: int,
        point_features: bool = True, global_features: bool = True,
        semantic: bool = False, skeleton: bool = False, offset: bool = False,
        junction: bool = False, global_token: bool = False,
    ) -> None:
        super().__init__()
        latent_dim = queries.shape[-1]
        self.global_token = global_token
        self.queries = nn.Parameter(queries.detach().clone())
        self.query_projection = nn.Linear(latent_dim, hidden_dim)
        self.position = nn.Sequential(nn.Linear(3, hidden_dim), nn.GELU(),
                                      nn.Linear(hidden_dim, hidden_dim))
        dims = (point_dim, semantic_dim, 1, 3, 1)
        enabled = (point_features, semantic, skeleton, offset, junction)
        self.point_projections = nn.ModuleDict({
            name: nn.Linear(dim, hidden_dim)
            for name, dim, use in zip(PREDICTOR_FEATURES.values(), dims, enabled, strict=True) if use
        })
        self.global_projection = nn.Linear(global_dim, hidden_dim) if global_features else None
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList(QueryBlock(hidden_dim, heads) for _ in range(layers))
        self.output = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, latent_dim))

    @property
    def needs_stage1(self) -> bool:
        return bool(self.point_projections) or self.global_projection is not None

    def forward(
        self, observation: Observation, features: EncoderOutput | None,
    ) -> tuple[Tensor, PointContext]:
        valid = observation.valid
        if not valid.any(dim=1).all():
            raise ValueError("point encoding requires at least one valid point per plant")
        xyz = observation.xyz if features is None else features.point_xyz
        tokens = self.position(xyz.masked_fill(~valid[..., None], 0))
        for name, projection in self.point_projections.items():
            value = getattr(features, name)
            tokens = tokens + projection(value.masked_fill(~valid[..., None], 0))
        global_feature = tokens.new_zeros((len(tokens), tokens.size(-1)))
        if self.global_projection is not None:
            global_feature = self.global_projection(features.global_feature)
            tokens = torch.cat((tokens, global_feature[:, None]), dim=1)
            valid = torch.cat((valid, torch.ones_like(valid[:, :1])), dim=1)
        context = PointContext(self.memory_norm(tokens), valid, global_feature)
        queries = self.query_projection(self.queries).expand(len(tokens), -1, -1)
        if self.global_token:
            summary = masked_mean(context.tokens, valid, dim=1)[:, None]
            queries = torch.cat((queries[:, :-1], queries[:, -1:] + summary), dim=1)
        for block in self.blocks:
            queries = block(queries, context.tokens, context.valid)
        return self.output(queries), context
