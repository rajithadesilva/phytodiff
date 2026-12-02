"""Replaceable AG-GFM condition encoder, seed generator and vector field."""

import torch
from torch import nn

from .axial import AxialSeedGenerator
from .seeds import AnatomicalSeeds, Seeds, SeedType, diverse_indices, retain_observed
from .transformer import QueryTransformer


def pool_memory(output, projection, cfg):
    xyz, features = output.point_xyz[0], output.point_features[0]
    # Spatial pooling into nearest sampled anchors. All input features contribute.
    indices = diverse_indices(xyz, xyz.new_ones(len(xyz)), int(cfg.memory_points))
    with torch.no_grad():
        assignment = torch.cdist(xyz.float(), xyz[indices].float()).argmin(-1)
    pooled = features.new_zeros((len(indices), features.shape[-1]))
    pooled.index_add_(0, assignment, features)
    counts = torch.bincount(assignment, minlength=len(indices)).clamp_min(1)[:, None]
    anchors = xyz[indices]
    return projection(torch.cat((pooled / counts, anchors / cfg.xyz_scale_m), -1)), anchors


class AGGFMModel(nn.Module):
    def __init__(self, point_dim, cfg, *, global_dim=None, max_nodes=None):
        super().__init__()
        self.cfg = cfg
        self.seeds = AnatomicalSeeds(point_dim, cfg)
        self.memory_projection = nn.Linear(point_dim + 3, int(cfg.hidden_dim))
        self.field = QueryTransformer(cfg)
        settings = cfg.get("seeds")
        self.axial = None
        if settings is not None and settings.mode != "observed_only":
            if global_dim is None or max_nodes is None:
                raise ValueError("Axial seed generation requires global_dim and max_nodes")
            self.axial = AxialSeedGenerator(global_dim, cfg)
            self.seed_type_embedding = nn.Embedding(len(SeedType), int(cfg.hidden_dim))
            with torch.no_grad():
                self.seed_type_embedding.weight[SeedType.OBSERVED].zero_()
            self.max_nodes = max_nodes

    def condition(self, output):
        observed = self.seeds(output)
        memory, anchors = pool_memory(output, self.memory_projection, self.cfg)
        if self.axial is None:
            return observed, memory

        axial, bank = self.axial(output, memory, anchors, observed)
        settings = self.cfg.seeds
        retained = retain_observed(observed, self.max_nodes - len(axial.state),
                                   float(settings.coverage_match_radius_m),
                                   float(settings.coverage_confidence_threshold))
        provenance = torch.cat((observed.provenance[retained], axial.provenance))
        axial_features = axial.features
        if self.seeds.class_embedding is not None:
            axial_features = axial_features + axial.organ_logits.softmax(-1) @ self.seeds.class_embedding.weight
        features = torch.cat((observed.features[retained], axial_features))
        seeds = Seeds(
            state=torch.cat((observed.state[retained], axial.state)),
            features=features + self.seed_type_embedding(provenance),
            organ_logits=torch.cat((observed.organ_logits[retained], axial.organ_logits)),
            structure=torch.cat((observed.structure[retained], axial.structure)),
            provenance=provenance,
            stem_confidence=observed.stem_confidence[retained],
            provisional=observed,
            axial=bank,
        )
        return seeds, memory

    def forward(self, state, time, seeds, memory):
        return self.field(state, time, seeds.features, memory)

    def predict_velocity(self, state, time, seeds, memory):
        """Skip final topology/classification heads during intermediate ODE steps."""
        return self.field(state, time, seeds.features, memory, velocity_only=True)["velocity"]
