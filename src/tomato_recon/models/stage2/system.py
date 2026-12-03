from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from omegaconf import OmegaConf
from torch import Tensor, nn

from tomato_recon.data.schemas import EncoderOutput
from tomato_recon.models.encoders.base import PointEncoder
from tomato_recon.models.encoders.registry import create_backbone_from_config
from tomato_recon.models.stage2.autoencoder import (
    GraphPrediction, Skeleton, SkeletonDecoder, SkeletonEncoder,
)
from tomato_recon.models.stage2.latent_flow import (
    ADAPTIVE_VARIANTS, LatentNormalisation, LatentVelocity, UncertaintyHead, integrate,
)
from tomato_recon.models.stage2.observation import (
    LatentPredictor, Observation, PointContext, Stage1Features,
)


PHASES = ("ae", "predictor", "uncertainty", "flow")
MODELS = {"autoencoder": "ae", "latent_predictor": "predictor", "easlf": "flow"}


@dataclass
class Hypothesis:
    prediction: GraphPrediction
    states: dict[int, GraphPrediction]


@dataclass
class Reconstruction:
    hypotheses: list[Hypothesis]
    deterministic: GraphPrediction | None = None
    mean: Tensor | None = None
    sigma: Tensor | None = None
    learned_sigma: bool = False


class Stage2System(nn.Module):
    """Compose the learned stages and expose an observation-only inference API."""

    def __init__(
        self, architecture: dict[str, Any], phase: str, *, teacher: bool = True,
    ) -> None:
        super().__init__()
        self.phase = phase
        self.architecture = architecture
        ae = architecture["ae"]
        self.teacher = SkeletonEncoder(
            **{key: value for key, value in ae.items() if key not in {"junction", "anatomy_output"}},
        ) if teacher or phase == "ae" else None
        self.decoder = SkeletonDecoder(
            max_nodes=architecture["max_nodes"],
            **{key: ae[key] for key in (
                "latent_dim", "hidden_dim", "heads", "layers", "junction", "anatomy_output",
            )},
        )
        self.normalisation = LatentNormalisation(ae["latent_dim"])
        self.stage1 = None
        self.predictor = None
        self.uncertainty = None
        self.velocity = None
        if phase == "ae":
            return

        stage1 = architecture.get("stage1")
        point_dim = global_dim = semantic_dim = 0
        if stage1 is not None:
            backbone = create_backbone_from_config(OmegaConf.create(stage1))
            semantic_dim = int(stage1["num_semantic_classes"])
            self.stage1 = Stage1Features(PointEncoder(backbone, semantic_dim), frozen=False)
            point_dim, global_dim = backbone.output_dim, backbone.global_dim
        shape = (ae["latent_tokens"] + int(ae["global_token"]), ae["latent_dim"])
        queries = self.teacher.queries if self.teacher is not None else torch.zeros(shape)
        self.predictor = LatentPredictor(
            queries, **architecture["predictor"], point_dim=point_dim, global_dim=global_dim,
            semantic_dim=semantic_dim, global_token=ae["global_token"],
        )
        if phase == "uncertainty" or (phase == "flow" and architecture["variant"] in ADAPTIVE_VARIANTS):
            self.uncertainty = UncertaintyHead(ae["latent_dim"], **architecture["uncertainty"])
        if phase == "flow":
            self.velocity = LatentVelocity(
                ae["latent_dim"], **architecture["flow"],
                context_dim=architecture["predictor"]["hidden_dim"],
            )

    def configure_training(self, *, freeze_stage1: bool, joint_source: bool) -> None:
        if self.phase == "ae":
            return
        self.teacher.requires_grad_(False).eval()
        self.decoder.requires_grad_(False).eval()
        train_predictor = self.phase == "predictor" or joint_source
        self.predictor.requires_grad_(train_predictor)
        if self.uncertainty is not None:
            self.uncertainty.requires_grad_(self.phase == "uncertainty" or joint_source)
        if self.stage1 is not None:
            self.stage1.frozen = freeze_stage1 or not train_predictor
            if self.stage1.frozen:
                self.stage1.encoder.requires_grad_(False).eval()

    def train(self, mode: bool = True) -> Stage2System:
        super().train(mode)
        for module in (self.teacher, self.decoder, self.predictor, self.uncertainty):
            if module is not None and not any(parameter.requires_grad for parameter in module.parameters()):
                module.eval()
        return self

    def encode_target(self, target: Skeleton) -> Tensor:
        return self.normalisation.encode(self.teacher(target))

    def decode_latent(self, latent: Tensor) -> GraphPrediction:
        return self.decoder(self.normalisation.decode(latent))

    def condition(
        self, observation: Observation, *, evidence: bool = False,
    ) -> tuple[Tensor, PointContext, EncoderOutput | None]:
        features = (
            self.stage1(observation) if self.predictor.needs_stage1 or evidence else None
        )
        mean, context = self.predictor(observation, features)
        return mean, context, features

    def source_parameters(self, mean: Tensor) -> tuple[Tensor, Tensor]:
        if self.architecture["variant"] == "gaussian":
            return torch.zeros_like(mean), torch.ones_like(mean[..., :1])
        if self.uncertainty is not None:
            return mean, self.uncertainty(mean)
        return mean, torch.full_like(mean[..., :1], self.architecture["fixed_sigma"])

    @torch.no_grad()
    def reconstruct(
        self, observation: Observation, *, steps: int = 20, solver: str = "heun",
        hypotheses: int = 1, seed: int = 42, trace_steps: tuple[int, ...] = (),
        deterministic: bool = False, include_baseline: bool = False,
    ) -> Reconstruction:
        if self.phase == "ae":
            raise ValueError("autoencoder reconstruction requires a complete skeleton")
        if hypotheses < 1:
            raise ValueError("hypotheses must be positive")
        mean, context, _ = self.condition(observation)
        if self.velocity is None or deterministic:
            prediction = self.decode_latent(mean)
            sigma = self.uncertainty(mean) if self.uncertainty is not None else None
            return Reconstruction([Hypothesis(prediction, {})], prediction, mean, sigma, sigma is not None)

        source_mean, sigma = self.source_parameters(mean)
        generator = torch.Generator(device=mean.device).manual_seed(seed)
        predictions = []
        for _ in range(hypotheses):
            noise = torch.randn(mean.shape, generator=generator, dtype=mean.dtype, device=mean.device)
            endpoint, trace = integrate(
                lambda state, t: self.velocity(state, t, source_mean, sigma, context),
                source_mean + sigma * noise, steps=steps, solver=solver, trace_steps=trace_steps,
            )
            predictions.append(Hypothesis(
                self.decode_latent(endpoint),
                {step: self.decode_latent(state) for step, state in trace.items()},
            ))
        baseline = self.decode_latent(mean) if include_baseline else None
        return Reconstruction(predictions, baseline, source_mean, sigma, self.uncertainty is not None)
