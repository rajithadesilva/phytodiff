"""An ordered stem and scan-supported branches with optional curve-only refinement."""

from dataclasses import replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tomato_recon.data.schemas import ORGAN_TYPE_NAMES, OrganType

from .axial import AxialCurveHead
from .axial_supervision import main_stem_chain
from .branch_tracing import assemble_graph, scan_evidence, trace_branches
from .curves import arc_lengths, at_fraction, match_curves, reference_curves
from .flow import integrate_state, interpolate
from .model import pool_memory


class CurveRefiner(nn.Module):
    def __init__(self, global_dim, width, scale):
        super().__init__()
        self.scale = scale
        self.context = nn.Linear(global_dim, width)
        self.velocity = nn.Sequential(nn.Linear(width + 8 + len(OrganType), width), nn.GELU(),
                                      nn.Linear(width, width), nn.GELU(), nn.Linear(width, 3))
        nn.init.zeros_(self.velocity[-1].weight)
        nn.init.zeros_(self.velocity[-1].bias)

    def forward(self, state, time, source, organ, global_feature):
        context = self.context(global_feature).expand(*state.shape[:2], -1)
        s = torch.linspace(0, 1, state.shape[1], device=state.device, dtype=state.dtype)
        relative_position = s.view(1, -1, 1).expand(len(state), -1, -1)
        features = torch.cat((source / self.scale, (state - source) / self.scale, relative_position,
                              time.expand_as(relative_position), organ, context), dim=-1)
        return self.velocity(features) * self.scale


class StemBranchModel(nn.Module):
    def __init__(self, point_dim, global_dim, cfg):
        super().__init__()
        self.cfg = cfg
        self.settings = cfg.stem_branch
        self.count = int(self.settings.curve_points)
        self.scale = float(cfg.xyz_scale_m)
        width = int(cfg.hidden_dim)
        self.memory_projection = nn.Linear(point_dim + 3, width)
        self.stem = AxialCurveHead(global_dim, cfg, self.count, free_height=True)
        self.refiner = None
        if self.settings.refine:
            self.stem.requires_grad_(False)
            self.memory_projection.requires_grad_(False)
            self.refiner = CurveRefiner(global_dim, width, self.scale)

    def stem_curve(self, output):
        memory, anchors = pool_memory(output, self.memory_projection, self.cfg)
        xyz, *_ = self.stem(output, memory, anchors)
        return xyz

    def trace(self, output):
        evidence = scan_evidence(output)
        stem = self.stem_curve(output).detach().cpu().numpy()
        curves, unresolved = trace_branches(stem, evidence, self.settings)
        return curves, unresolved, evidence

    def refinement_inputs(self, curves, output):
        fraction = np.linspace(0, 1, self.count)
        xyz = output.point_xyz.new_tensor(np.stack([at_fraction(c.xyz, fraction) for c in curves]))
        ids = {name: i for i, name in ORGAN_TYPE_NAMES.items()}
        organ = torch.tensor([ids[c.organ] for c in curves], device=xyz.device)
        one_hot = F.one_hot(organ, num_classes=len(OrganType)).to(xyz)
        return xyz, one_hot[:, None, :].expand(-1, self.count, -1), output.global_feature[0]

    def predict(self, output, data, *, steps, solver, on_step=None):
        curves, unresolved, evidence = self.trace(output)
        if self.refiner is not None and steps:
            source, organ, context = self.refinement_inputs(curves, output)
            state = integrate_state(source, lambda xyz, t: self.refiner(xyz, t, source, organ, context),
                                    steps=steps, solver=solver, on_step=on_step)
            displacements = (state - source).cpu().numpy()
            samples = np.linspace(0, 1, self.count)
            direct = list(curves)
            for i, (curve, delta) in enumerate(zip(curves, displacements)):
                length = arc_lengths(curve.xyz)
                fractions = length / max(length[-1], 1e-9)
                offsets = np.stack([np.interp(fractions, samples, dim) for dim in delta.T], axis=-1)
                if curve.parent is not None:
                    before = at_fraction(direct[curve.parent].xyz, curve.attachment)
                    after = at_fraction(curves[curve.parent].xyz, curve.attachment)
                    # Move the child base with its parent to preserve the connector.
                    offsets += (1 - fractions[:, None]) * (after - before - offsets[0])
                curves[i] = replace(curve, xyz=curve.xyz + offsets)
        elif on_step:
            xyz, _, _ = self.refinement_inputs(curves, output)
            on_step(0, 0.0, xyz)
        result = assemble_graph(curves, unresolved, evidence, data, self.settings)
        result.graph.source["refinement_steps"] = steps if self.refiner is not None else 0
        return result

    def training_loss(self, output, data):
        stem = main_stem_chain(data)
        if self.refiner is None:
            xyz = self.stem_curve(output)
            zero = xyz.sum() * 0
            shape, base, tip = zero, zero, zero
            if len(stem.xyz):
                base = F.smooth_l1_loss(xyz[0] / self.scale, stem.xyz[0] / self.scale)
                if stem.complete:
                    target = at_fraction(stem.xyz.detach().cpu().numpy(), np.linspace(0, 1, self.count))
                    target = xyz.new_tensor(target)
                    shape = F.smooth_l1_loss(xyz / self.scale, target / self.scale)
                    tip = F.smooth_l1_loss(xyz[-1] / self.scale, target[-1] / self.scale)
                elif len(stem.xyz) > 1:
                    # A known prefix supervises coverage, leaving the unannotated tip free.
                    shape = torch.cdist(stem.xyz, xyz).amin(dim=1).mean() / self.scale
            return {"loss": shape + base + tip, "stem_curve": shape, "stem_base": base,
                    "stem_tip": tip, "complete_stem_target": float(stem.complete)}

        with torch.no_grad():
            curves, _, _ = self.trace(output)
            targets = reference_curves(data)
            pairs = match_curves(curves, targets, threshold_m=float(self.settings.max_attachment_m))
            pairs = [(p, g) for p, g in pairs if p != 0 or stem.complete]
        if not pairs:
            zero = sum(p.sum() for p in self.refiner.parameters()) * 0
            return {"loss": zero, "matched_curves": 0.0}
        source, organ, context = self.refinement_inputs([curves[p] for p, _ in pairs], output)
        fractions = np.linspace(0, 1, self.count)
        endpoint = source.new_tensor(np.stack([at_fraction(targets[g].xyz, fractions) for _, g in pairs]))
        time = source.new_empty(()).uniform_()
        state, velocity = interpolate(source, endpoint, time)
        predicted = self.refiner(state, time, source, organ, context)
        return {"loss": F.mse_loss(predicted / self.scale, velocity / self.scale),
                "matched_curves": float(len(pairs))}
