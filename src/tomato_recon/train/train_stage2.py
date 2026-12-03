from __future__ import annotations

import json
import random
from pathlib import Path
from shutil import copy2

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.nn import functional as F

from tomato_recon.config import save_resolved_config
from tomato_recon.data.processed import processed_dataset_compatibility
from tomato_recon.evaluation.stage2 import uncertainty_metrics
from tomato_recon.models.stage2.autoencoder import Skeleton
from tomato_recon.models.stage2.latent_flow import gaussian_nll, interpolate
from tomato_recon.models.stage2.losses import graph_losses, observation_consistency
from tomato_recon.models.stage2.observation import Observation
from tomato_recon.train.common import TrainingProgress, selected_point_cloud_types, write_metrics
from tomato_recon.train.stage2_checkpoints import (
    COORDINATES, REPRESENTATION, SCHEMA, check_lineage, experiment_dir,
    initialise_training, read_stage2, restore_model, save_stage2,
)
from tomato_recon.train.stage2_data import make_loader, split_membership


def flow_weights(cfg: DictConfig) -> tuple[float, float]:
    flow = cfg.stage2.flow
    evidence = flow.variant == "evidence_adaptive"
    preserve = float(flow.preserve_weight) if flow.preserve_weight is not None else 0.1 * evidence
    observation = float(flow.observation_weight) if flow.observation_weight is not None else 1.0 * evidence
    return preserve, observation


def _graph(prediction, target, cfg: DictConfig) -> dict:
    stage = cfg.stage2
    return graph_losses(
        prediction, target, stage.graph_loss, match_root=float(stage.matching.root),
        match_junction=float(stage.matching.junction),
    )


def _uncertainty(target, mean, sigma, cfg):
    nll = gaussian_nll(target, mean, sigma)
    centre = float(cfg.stage2.uncertainty.initial_sigma)
    penalty = (sigma.log() - np.log(centre)).square().mean()
    return nll, penalty


def train_objective(model, batch, cfg: DictConfig, device: torch.device, generator=None):
    phase = model.phase
    if phase == "ae":
        target = batch.to(device)
        losses = _graph(model.decode_latent(model.encode_target(target)), target, cfg)
        return {"loss": losses["graph"], **losses}, len(target.xyz)

    target = Skeleton.from_batch(batch).to(device)
    observation = Observation.from_batch(batch).to(device)
    with torch.no_grad():
        latent = model.encode_target(target)
    stage = cfg.stage2
    preserve, obs = flow_weights(cfg) if phase == "flow" else (0.0, 0.0)
    mean, context, features = model.condition(observation, evidence=bool(obs))
    size = len(latent)
    if phase == "predictor":
        loss = F.mse_loss(mean, latent)
        metrics = {"latent": loss}
        total = stage.predictor.latent_weight * loss
        if stage.predictor.graph_weight:
            graph = _graph(model.decode_latent(mean), target, cfg)
            total = total + stage.predictor.graph_weight * graph["graph"]
            metrics.update(graph)
        return {"loss": total, **metrics}, size
    if phase == "uncertainty":
        sigma = model.uncertainty(mean)
        nll, penalty = _uncertainty(latent, mean, sigma, cfg)
        loss = nll + stage.uncertainty.regularisation * penalty
        return {
            "loss": loss, "nll": nll, "sigma_regularisation": penalty,
            **uncertainty_metrics(latent.detach(), mean.detach(), sigma.detach()),
        }, size

    source_mean, sigma = model.source_parameters(mean)
    noise = torch.randn(latent.shape, device=device, dtype=latent.dtype, generator=generator)
    source = source_mean + sigma * noise
    t = torch.rand((size,), device=device, dtype=latent.dtype, generator=generator)
    state, target_velocity = interpolate(source, latent, t)
    velocity = model.velocity(state, t, source_mean, sigma, context)
    fm = F.mse_loss(velocity, target_velocity.detach())
    total = fm
    metrics = {"flow_matching": fm}
    endpoint = state + (1 - t[:, None, None]) * velocity
    flow = stage.flow
    if preserve:
        confidence = (1 + sigma.detach()).pow(-float(flow.confidence_power))
        loss = (confidence * (endpoint - source_mean.detach()).square()).mean()
        total = total + preserve * loss
        metrics["preserve"] = loss
    if flow.graph_weight or obs:
        graph = model.decode_latent(endpoint)
        if flow.graph_weight:
            endpoint_losses = _graph(graph, target, cfg)
            total = total + flow.graph_weight * endpoint_losses["graph"]
            metrics.update({f"endpoint_{name}": value for name, value in endpoint_losses.items()})
        if obs:
            loss = observation_consistency(
                graph, (features.point_xyz + features.centreline_offset).detach(),
                features.skeleton_logits.detach().squeeze(-1).sigmoid(), observation.valid,
                probability_min=float(flow.probability_min), max_candidates=int(flow.max_candidates),
                huber_m=float(flow.huber_m), existence_threshold=float(stage.evaluation.existence_threshold),
            )
            total = total + obs * loss
            metrics["observation"] = loss
    if model.uncertainty is not None:
        metrics.update(uncertainty_metrics(latent.detach(), mean.detach(), sigma.detach()))
        if flow.joint_source and flow.joint_nll_weight:
            nll, penalty = _uncertainty(latent, mean, sigma, cfg)
            total = total + flow.joint_nll_weight * (nll + stage.uncertainty.regularisation * penalty)
            metrics.update(nll=nll, sigma_regularisation=penalty)
    return {"loss": total, **metrics}, size


@torch.no_grad()
def fit_latent_statistics(model, loader, device: torch.device) -> None:
    model.eval()
    sums = torch.zeros_like(model.normalisation.mean, dtype=torch.float64)
    squares = torch.zeros_like(sums)
    count = 0
    for target in loader:
        values = model.teacher(target.to(device)).flatten(0, 1).double()
        sums += values.sum(dim=0)
        squares += values.square().sum(dim=0)
        count += len(values)
    mean = sums / count
    model.normalisation.mean.copy_(mean)
    model.normalisation.scale.copy_((squares / count - mean.square()).clamp_min(1e-8).sqrt())


def _epoch(model, loader, cfg, device, epoch, optimizer=None):
    training = optimizer is not None
    model.train(training)
    progress = (
        TrainingProgress(model.phase, epoch, int(cfg.trainer.max_epochs), len(loader))
        if training else None
    )
    rng = None if training else torch.Generator(device=device).manual_seed(int(cfg.seed) + 1)
    totals, counts = {}, {}
    sample_count = 0
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader, start=1):
            if training:
                optimizer.zero_grad(set_to_none=True)
            metrics, size = train_objective(model, batch, cfg, device, generator=rng)
            if not torch.isfinite(metrics["loss"]):
                raise FloatingPointError(f"non-finite {model.phase} loss at epoch {epoch}, batch {step}")
            if training:
                metrics["loss"].backward()
                if cfg.trainer.gradient_clip:
                    parameters = (p for p in model.parameters() if p.requires_grad)
                    torch.nn.utils.clip_grad_norm_(parameters, float(cfg.trainer.gradient_clip))
                optimizer.step()
            sample_count += size
            for key, value in metrics.items():
                if value is not None:
                    totals[key] = totals.get(key, 0.0) + size * float(value)
                    counts[key] = counts.get(key, 0) + size
            if progress:
                progress.update({"loss": totals["loss"]}, step, sample_count=sample_count)
            if cfg.trainer.fast_dev_run:
                break
    values = {key: totals[key] / counts[key] for key in totals}
    if progress:
        progress.close(values)
    return values


def _rng_state(loader_rng, device):
    return {
        "torch": torch.get_rng_state(), "loader": loader_rng.get_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python": random.getstate(), "numpy": np.random.get_state(),
    }


def _restore_rng(payload, loader_rng, device):
    rng = payload["rng"]
    torch.set_rng_state(rng["torch"])
    loader_rng.set_state(rng["loader"])
    if device.type == "cuda" and rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"], device)
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])


def _resume_config(cfg, payload, phase):
    previous = OmegaConf.create(payload["config"])
    if phase != "ae" and selected_point_cloud_types(cfg) != tuple(payload["views"]):
        raise ValueError("resume requires the original ordered observation views")
    fields = ["graph_loss", "matching"]
    if phase == "predictor":
        fields += ["predictor"]
    if phase in {"uncertainty", "flow"}:
        fields += ["uncertainty"]
    if phase == "flow":
        fields += ["flow"]
    for field in fields:
        if cfg.stage2[field] != previous.stage2[field]:
            raise ValueError(f"resume requires the original stage2.{field} settings")
    if phase != "ae" and cfg.stage2.freeze_stage1 != previous.stage2.freeze_stage1:
        raise ValueError("resume requires the original Stage 1 freezing setting")
    if cfg.seed != previous.seed or cfg.trainer.batch_size != previous.trainer.batch_size:
        raise ValueError("resume requires the original seed and batch size")
    if phase != "ae" and cfg.data.max_points != previous.data.max_points:
        raise ValueError("resume requires the original point budget")


def run_training(cfg: DictConfig, phase: str, device: torch.device, resume: str | None) -> Path:
    if cfg.data.split != "train" or cfg.trainer.validation_split != "val":
        raise ValueError("Stage 2 training uses data.split=train and trainer.validation_split=val")
    compatibility = processed_dataset_compatibility(cfg.data.processed_root, cfg.data.dataset)
    membership = split_membership(cfg)
    output = experiment_dir(cfg, phase)
    resume_path = output / "last.ckpt" if resume == "last" else Path(resume) if resume else None
    if not resume_path and (output / "last.ckpt").exists():
        raise FileExistsError(f"experiment exists at {output}; use --resume last or set stage2.run")
    rng = torch.Generator().manual_seed(int(cfg.seed))
    train_loader = make_loader(cfg, "train", complete=phase == "ae", shuffle=True, generator=rng)
    val_loader = make_loader(cfg, "val", complete=phase == "ae", shuffle=False,
                             generator=torch.Generator().manual_seed(int(cfg.seed) + 2))
    payload = None
    if resume_path is None:
        model, upstream = initialise_training(cfg, phase, compatibility, membership)
    else:
        payload = read_stage2(resume_path, (phase,))
        check_lineage(payload, compatibility, membership, exact=True)
        _resume_config(cfg, payload, phase)
        model = restore_model(payload, teacher=True, for_training=True)
        joint = (phase == "uncertainty" and cfg.stage2.uncertainty.joint_predictor) or (
            phase == "flow" and cfg.stage2.flow.joint_source
        )
        model.configure_training(freeze_stage1=bool(cfg.stage2.freeze_stage1), joint_source=bool(joint))
        upstream = payload["upstream"]
    model.to(device)
    ae = model.architecture["ae"]
    stage = cfg.stage2
    graph_enabled = phase == "ae" or (
        phase in {"predictor", "flow"} and stage[phase].graph_weight > 0
    )
    if graph_enabled and not any(stage.graph_loss.values()):
        raise ValueError("enable at least one Stage 2 graph loss")
    if graph_enabled and (
        (stage.graph_loss.junction or stage.matching.junction) and not ae["junction"]
        or (stage.graph_loss.organ or stage.graph_loss.role) and not ae["anatomy_output"]
    ):
        raise ValueError("the skeleton autoencoder checkpoint must contain the requested optional heads")
    if phase == "flow" and flow_weights(cfg)[1] and model.stage1 is None:
        raise ValueError(
            "observation consistency requires Stage 1 evidence; supply a Stage 1 checkpoint in Phase B"
        )
    if phase == "predictor" and payload is None and model.architecture["normalise_latent"]:
        fit_latent_statistics(model, make_loader(cfg, "train", complete=True, shuffle=False), device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=float(cfg.trainer.learning_rate), weight_decay=float(cfg.trainer.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=float(cfg.trainer.lr_decay))
    start, best = 1, float("inf")
    output.mkdir(parents=True, exist_ok=True)
    history_path = output / "history.jsonl"
    history = []
    if payload is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        _restore_rng(payload, rng, device)
        start, best = payload["epoch"] + 1, payload["best_validation_loss"]
        previous_best = resume_path.parent / "best.ckpt"
        if previous_best.is_file() and previous_best.resolve() != (output / "best.ckpt").resolve():
            copy2(previous_best, output / "best.ckpt")
        if history_path.is_file():
            history = [row for line in history_path.read_text().splitlines()
                       if (row := json.loads(line))["epoch"] < start]
    save_resolved_config(cfg, output)
    end = start if cfg.trainer.fast_dev_run else int(cfg.trainer.max_epochs)
    for epoch in range(start, end + 1):
        train = _epoch(model, train_loader, cfg, device, epoch, optimizer)
        validation = _epoch(model, val_loader, cfg, device, epoch)
        scheduler.step()
        improved = validation["loss"] < best
        best = min(best, validation["loss"])
        metrics = {"epoch": epoch, "train": train, "validation": validation, "best_validation_loss": best}
        history.append(metrics)
        write_metrics(output, metrics)
        history_path.write_text("".join(json.dumps(row) + "\n" for row in history), encoding="utf-8")
        checkpoint = {
            "schema_version": SCHEMA, "stage": "stage2", "phase": phase,
            "architecture": model.architecture, "coordinates": COORDINATES,
            "skeleton": {**REPRESENTATION}, "dataset_compatibility": compatibility,
            "split_membership": membership,
            "views": [] if phase == "ae" else list(selected_point_cloud_types(cfg)),
            "upstream": upstream, "epoch": epoch, "metrics": metrics,
            "best_validation_loss": best, "config": OmegaConf.to_container(cfg, resolve=True),
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(), "rng": _rng_state(rng, device),
        }
        if improved:
            save_stage2(output / "best.ckpt", checkpoint)
        save_stage2(output / "last.ckpt", checkpoint)
        print(f"[{phase}] validation loss={validation['loss']:.6f} | best={best:.6f}", flush=True)
    return output
