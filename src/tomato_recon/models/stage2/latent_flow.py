from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import torch
from torch import Tensor, nn

from tomato_recon.models.stage2.attention import QueryBlock
from tomato_recon.models.stage2.observation import PointContext


FLOW_VARIANTS = ("gaussian", "fixed_variance", "adaptive_variance", "evidence_adaptive")
ADAPTIVE_VARIANTS = ("adaptive_variance", "evidence_adaptive")


class LatentNormalisation(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(channels))
        self.register_buffer("scale", torch.ones(channels))

    def encode(self, latent: Tensor) -> Tensor:
        return (latent - self.mean) / self.scale

    def decode(self, latent: Tensor) -> Tensor:
        return latent * self.scale + self.mean


class UncertaintyHead(nn.Module):
    def __init__(
        self, latent_dim: int, *, hidden_dim: int, sigma_min: float, sigma_max: float,
        initial_sigma: float, per_channel: bool = False,
    ) -> None:
        super().__init__()
        self.minimum = sigma_min
        self.maximum = sigma_max
        output = nn.Linear(hidden_dim, latent_dim if per_channel else 1)
        self.network = nn.Sequential(
            nn.LayerNorm(latent_dim), nn.Linear(latent_dim, hidden_dim), nn.GELU(), output,
        )
        nn.init.normal_(output.weight, std=0.01)
        initial_fraction = (initial_sigma - sigma_min) / (sigma_max - sigma_min)
        nn.init.constant_(output.bias, math.log(initial_fraction / (1 - initial_fraction)))

    def forward(self, mean: Tensor) -> Tensor:
        return self.minimum + (self.maximum - self.minimum) * self.network(mean).sigmoid()


def gaussian_nll(target: Tensor, mean: Tensor, sigma: Tensor) -> Tensor:
    sigma = sigma.float().clamp_min(1e-6)
    return (0.5 * ((target.float() - mean.float()) / sigma).square() + sigma.log()).mean()


def interpolate(source: Tensor, target: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    velocity = target - source
    return source + t[:, None, None] * velocity, velocity


class LatentVelocity(nn.Module):
    def __init__(
        self, latent_dim: int, *, hidden_dim: int, heads: int, layers: int, context_dim: int,
    ) -> None:
        super().__init__()
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, math.log(1000), 16)))
        self.input = nn.Linear(3 * latent_dim, hidden_dim)
        self.condition = nn.Sequential(
            nn.Linear(32 + context_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        self.blocks = nn.ModuleList(
            QueryBlock(hidden_dim, heads, memory_width=context_dim) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.output = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self, state: Tensor, t: Tensor, mean: Tensor, sigma: Tensor, context: PointContext,
    ) -> Tensor:
        time = t[:, None] * self.frequencies
        condition = torch.cat((time.sin(), time.cos(), context.global_feature), dim=-1)
        scale, shift = self.condition(condition)[:, None].chunk(2, dim=-1)
        value = self.input(torch.cat((state, mean, sigma.expand_as(state).log()), dim=-1))
        for block in self.blocks:
            value = block(value + shift + scale * self.norm(value), context.tokens, context.valid)
        return self.output(self.norm(value))


def integrate(
    velocity: Callable[[Tensor, Tensor], Tensor], source: Tensor, *, steps: int,
    solver: str, trace_steps: Iterable[int] = (),
) -> tuple[Tensor, dict[int, Tensor]]:
    if solver not in {"euler", "heun"} or steps < 1:
        raise ValueError("integration requires euler or heun and at least one step")
    keep = set(trace_steps)
    state = source
    trace = {0: state} if 0 in keep else {}
    dt = 1 / steps
    for step in range(steps):
        t = source.new_full((len(source),), step / steps)
        slope = velocity(state, t)
        proposal = state + dt * slope
        if solver == "heun":
            slope_next = velocity(proposal, t + dt)
            proposal = state + (dt / 2) * (slope + slope_next)
        state = proposal
        if step + 1 in keep:
            trace[step + 1] = state
    return state, trace
