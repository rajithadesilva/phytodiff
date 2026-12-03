"""Train, evaluate, visualise and run inference with EA-SLF."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch
from omegaconf import DictConfig

from tomato_recon.config import load_config
from tomato_recon.data.collate import collate_plant_samples
from tomato_recon.data.processed import processed_dataset_compatibility
from tomato_recon.evaluation.stage2 import aggregate, evaluate_tree, uncertainty_metrics
from tomato_recon.models.stage2.autoencoder import Skeleton
from tomato_recon.models.stage2.graph_decode import DecodedTree, decode_tree
from tomato_recon.models.stage2.latent_flow import FLOW_VARIANTS
from tomato_recon.models.stage2.observation import Observation
from tomato_recon.models.stage2.system import MODELS, PHASES
from tomato_recon.train.common import seed_everything, select_device, selected_point_cloud_types
from tomato_recon.train.stage2_checkpoints import (
    COORDINATES, check_lineage, experiment_dir, predecessor, read_stage2, restore_model,
)
from tomato_recon.train.stage2_data import load_observation, split_membership, stage2_dataset
from tomato_recon.train.train_stage2 import flow_weights, run_training


COMMANDS = ("train", *(f"train-{phase}" for phase in PHASES), "evaluate", "infer", "visualize")


def _validate(cfg: DictConfig) -> None:
    stage = cfg.stage2
    if cfg.data.dataset not in {"combined", "tomatowur", "tomatopgt", "pheno4d"}:
        raise ValueError("Stage 2 dataset must be combined, tomatowur, tomatopgt or pheno4d")
    if stage.model not in MODELS or stage.flow.variant not in FLOW_VARIANTS:
        raise ValueError(
            f"Stage 2 model must be one of {tuple(MODELS)} and flow variant one of {FLOW_VARIANTS}"
        )
    if min(cfg.data.max_points, cfg.trainer.batch_size, cfg.trainer.max_epochs) < 1:
        raise ValueError("point budget, batch size and epoch count must be positive")
    if cfg.trainer.learning_rate <= 0 or cfg.trainer.lr_decay <= 0 or cfg.trainer.gradient_clip < 0:
        raise ValueError("invalid learning rate, decay or gradient clipping")
    for network in (stage.autoencoder, stage.predictor, stage.flow):
        if min(network.hidden_dim, network.heads, network.layers) < 1 or network.hidden_dim % network.heads:
            raise ValueError(
                "each network needs positive dimensions and a width divisible by its head count"
            )
    ae = stage.autoencoder
    if min(ae.latent_dim, ae.latent_tokens) < 1 or ae.hidden_dim < 2:
        raise ValueError("invalid structural latent configuration")
    uncertainty = stage.uncertainty
    if not 0 < uncertainty.sigma_min < uncertainty.initial_sigma < uncertainty.sigma_max:
        raise ValueError("require 0 < sigma_min < initial_sigma < sigma_max")
    if uncertainty.hidden_dim < 1:
        raise ValueError("uncertainty hidden dimension must be positive")
    flow = stage.flow
    if flow.solver not in {"euler", "heun"} or min(flow.steps, flow.max_candidates) < 1:
        raise ValueError("invalid ODE solver, step count or observation budget")
    if min(flow.fixed_sigma, flow.huber_m, flow.confidence_power) <= 0 or not 0 <= flow.probability_min <= 1:
        raise ValueError("invalid flow variance, Huber scale, confidence power or probability threshold")
    if min(
        *stage.graph_loss.values(), *stage.matching.values(), *flow_weights(cfg),
        stage.predictor.latent_weight, stage.predictor.graph_weight, uncertainty.regularisation,
        flow.graph_weight, flow.joint_nll_weight,
    ) < 0:
        raise ValueError("loss and matching weights must be non-negative")
    if stage.predictor.latent_weight + stage.predictor.graph_weight <= 0:
        raise ValueError("enable at least one predictor loss")
    evaluation = stage.evaluation
    if evaluation.split not in {"train", "val", "test"}:
        raise ValueError("evaluation split must be train, val or test")
    if evaluation.hypotheses < 1 or evaluation.vis_count < 0:
        raise ValueError("hypotheses must be positive and visualisation count non-negative")
    if (not 0 < evaluation.existence_threshold < 1 or evaluation.match_threshold_m <= 0
            or not evaluation.thresholds_m or min(evaluation.thresholds_m) <= 0
            or any(not 0 < value < 1 for value in evaluation.trace_fractions)):
        raise ValueError("invalid evaluation thresholds or trace fractions")


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _export(output: Path, label: str, tree: DecodedTree, *, source: dict | None = None) -> None:
    tree.graph.coordinate_frame = dict(COORDINATES)
    if source is not None:
        tree.graph.source = source
    write_json(output / f"{label}.graph.json", tree.graph.to_dict())
    write_json(output / f"{label}.skeleton.json", {
        "coordinate_frame": COORDINATES,
        "node_xyz": tree.xyz.tolist(), "root_index": tree.root,
        "parent_index": tree.parent.tolist(), "raw_parent_index": tree.raw_parent.tolist(),
        "source_slots": [node.source_slot for node in tree.graph.nodes],
        "fallback_node": tree.fallback_node,
    })


def _write_rows(output: Path, name: str, rows: list[dict]) -> None:
    write_json(output / f"{name}.json", rows)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _render(
    output: Path, sample, baseline: DecodedTree | None, result,
    trees: list[tuple[str, DecodedTree]], cfg: DictConfig,
) -> None:
    # Import the renderer only for the visualisation workflow.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xyz = sample.xyz[sample.point_valid]
    gt_slots = sample.node_valid.nonzero().flatten()
    gt = sample.node_xyz[gt_slots]
    gt_mapping = {slot: i for i, slot in enumerate(gt_slots.tolist())}
    gt_parent = [gt_mapping.get(parent, -1) for parent in sample.parent_index[gt_slots].tolist()]
    panels = [("Input point cloud", xyz, None), ("Complete ground truth", gt, gt_parent)]
    if baseline is not None:
        panels.append(("Skeleton autoencoder", baseline.xyz, baseline.parent.tolist()))
    for label, tree in trees:
        panels.append((label, tree.xyz, tree.parent.tolist()))
    all_xyz = torch.cat([coords for _, coords, _ in panels])
    lower, upper = all_xyz.amin(dim=0), all_xyz.amax(dim=0)
    centre = (lower + upper) / 2
    half_width = max(float((upper - lower).max()) * 0.55, 0.001)
    columns = min(4, len(panels))
    rows = (len(panels) + columns - 1) // columns
    fig = plt.figure(figsize=(4 * columns, 4 * rows), layout="constrained")
    for i, (label, coordinates, parents) in enumerate(panels, start=1):
        ax = fig.add_subplot(rows, columns, i, projection="3d")
        ax.set_title(label)
        ax.set_xlim(float(centre[0]) - half_width, float(centre[0]) + half_width)
        ax.set_ylim(float(centre[1]) - half_width, float(centre[1]) + half_width)
        ax.set_zlim(float(centre[2]) - half_width, float(centre[2]) + half_width)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=cfg.stage2.evaluation.elevation_deg, azim=cfg.stage2.evaluation.azimuth_deg)
        ax.set_axis_off()
        if parents is None:
            ax.scatter(*coordinates.T.numpy(), s=0.5, color="#63726c", alpha=0.55)
        else:
            ax.scatter(*coordinates.T.numpy(), s=6, color="#22725c", depthshade=False)
            for child, parent in enumerate(parents):
                if parent >= 0:
                    ax.plot(*coordinates[[parent, child]].T.numpy(), color="#22725c", linewidth=1)
    fig.savefig(output / "reconstruction.png", dpi=150)
    plt.close(fig)
    if result is not None and result.learned_sigma:
        sigma = result.sigma[0].detach().cpu()
        token_sigma = sigma.square().mean(dim=-1).sqrt()
        fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
        ax.bar(range(len(token_sigma)), token_sigma.numpy(), color="#286b86")
        ax.set(xlabel="Latent token index", ylabel="Predicted standard deviation",
               ylim=(0, max(float(token_sigma.max()) * 1.15, 1e-3)))
        fig.savefig(output / "latent_uncertainty.png", dpi=150)
        plt.close(fig)
        write_json(output / "latent_uncertainty.json", {"sigma": sigma.tolist()})


def _seed(base: int, plant_id: str, view: str) -> int:
    digest = hashlib.sha256(f"{base}/{plant_id}/{view}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


@torch.no_grad()
def run_predictions(cfg: DictConfig, command: str, device: torch.device, input_path: Path | None) -> Path:
    stage = cfg.stage2
    phase = MODELS[stage.model]
    allowed = ("predictor", "uncertainty") if phase == "predictor" else (phase,)
    path = predecessor(cfg, "checkpoint", phase)
    payload = read_stage2(path, allowed)
    phase = payload["phase"]
    if command == "infer" and phase == "ae":
        raise ValueError("autoencoder needs a complete skeleton; use evaluate or visualize")
    if input_path is not None and command != "infer":
        raise ValueError("--input is available for target-free inference")
    complete = phase == "ae"
    evaluation = stage.evaluation
    split = str(evaluation.split)
    variant = payload["architecture"].get("variant")
    output = experiment_dir(cfg, phase, variant=variant) / command
    if input_path is None:
        compatibility = processed_dataset_compatibility(cfg.data.processed_root, cfg.data.dataset)
        check_lineage(payload, compatibility, split_membership(cfg))
        # Evaluation views may differ deliberately from the checkpoint's training views.
        views = "complete" if complete else "+".join(sorted(selected_point_cloud_types(cfg)))
        output /= Path(split) / views
    else:
        output /= input_path.stem

    need_teacher = complete or command == "visualize" or (
        command == "evaluate" and phase in {"flow", "uncertainty"}
    )
    model = restore_model(payload, teacher=need_teacher).to(device).eval()
    threshold = float(evaluation.existence_threshold)
    steps = int(stage.flow.steps)
    hypotheses = int(evaluation.hypotheses) if phase == "flow" and command != "evaluate" else 1
    trace_steps = ((0, *sorted({
        max(1, min(steps - 1, round(steps * fraction)))
        for fraction in evaluation.trace_fractions if steps > 1
    })) if command == "visualize" else ())
    # The count reflects the deployed model. For A0 both skeleton modules are deployed.
    parameters = sum(parameter.numel() for name, parameter in model.named_parameters()
                     if complete or not name.startswith("teacher."))
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "run.json", {
        "checkpoint": str(path), "phase": phase, "variant": variant,
        "dataset": cfg.data.dataset if input_path is None else None,
        "split": split if input_path is None else None, "input": str(input_path) if input_path else None,
        "checkpoint_views": payload["views"],
        "evaluation_views": (
            list(selected_point_cloud_types(cfg)) if not complete and input_path is None else []
        ),
        "seed": cfg.seed, "solver": str(stage.flow.solver), "steps": steps,
        "hypotheses": hypotheses, "primary_hypothesis": 0,
        "existence_threshold": threshold, "match_threshold_m": evaluation.match_threshold_m,
        "thresholds_m": list(evaluation.thresholds_m), "parameter_count": parameters,
    })

    if input_path is None:
        samples = stage2_dataset(cfg, split, complete=complete, visuals=True)
        views_per_plant = 1 if complete else len(selected_point_cloud_types(cfg))
        limit = int(evaluation.vis_count) * views_per_plant if command == "visualize" else 0
        inputs = (samples[i] for i in range(min(limit or len(samples), len(samples))))
    else:
        inputs = [None]
    metrics = []
    for sample in inputs:
        plant_id = sample.plant_id if sample is not None else input_path.stem
        dataset = sample.metadata.get("dataset", cfg.data.dataset) if sample is not None else "input"
        view = "complete" if complete else sample.metadata.get("pcl_type", "full") if sample else "input"
        batch = collate_plant_samples([sample]) if sample is not None else None
        target = Skeleton.from_batch(batch).to(device) if need_teacher else None
        if complete:
            observation = None
        elif batch is not None:
            observation = Observation.from_batch(batch).to(device)
        else:
            observation = load_observation(input_path, int(cfg.data.max_points), int(cfg.seed)).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        if complete:
            reconstruction = None
            primary = decode_tree(
                model.decode_latent(model.encode_target(target)), 0, plant_id=plant_id, threshold=threshold,
            )
        else:
            reconstruction = model.reconstruct(
                observation, steps=steps, solver=str(stage.flow.solver),
                hypotheses=hypotheses, seed=_seed(int(cfg.seed), plant_id, view),
                trace_steps=trace_steps, include_baseline=command == "visualize",
            )
            primary = decode_tree(
                reconstruction.hypotheses[0].prediction, 0, plant_id=plant_id, threshold=threshold,
            )
        elapsed = time.perf_counter() - started
        if command == "evaluate":
            calibration = {}
            if reconstruction is not None and reconstruction.sigma is not None:
                calibration = uncertainty_metrics(
                    model.encode_target(target), reconstruction.mean, reconstruction.sigma,
                )
            metrics.append({
                "plant_id": plant_id, "dataset": dataset, "view": view,
                "inference_seconds": elapsed, "parameter_count": parameters, **calibration,
                **evaluate_tree(primary, sample, thresholds=list(evaluation.thresholds_m),
                                match_threshold=float(evaluation.match_threshold_m)),
            })
            continue

        destination = output / dataset / view / plant_id if batch is not None else output
        destination.mkdir(parents=True, exist_ok=True)
        source = {"dataset": dataset, "view": view}
        if sample is not None and "normalised_to_original" in sample.metadata:
            source["normalised_to_original"] = sample.metadata["normalised_to_original"]
        _export(destination, "prediction_00", primary, source=source)
        panels = []
        baseline = primary if complete else None
        if reconstruction is not None:
            if command == "visualize":
                baseline = decode_tree(
                    model.decode_latent(model.encode_target(target)), 0, plant_id=plant_id,
                    threshold=threshold,
                )
                _export(destination, "autoencoder", baseline, source=source)
                prediction = decode_tree(reconstruction.deterministic, 0, plant_id=plant_id,
                                         threshold=threshold)
                _export(destination, "deterministic", prediction, source=source)
                panels.append(("Deterministic predictor", prediction))
                for step, prediction in reconstruction.hypotheses[0].states.items():
                    tree = decode_tree(prediction, 0, plant_id=plant_id, threshold=threshold)
                    _export(destination, f"flow_step_{step:03d}", tree, source=source)
                    label = "Flow initialisation" if step == 0 else f"Flow at t = {step / steps:.2f}"
                    panels.append((label, tree))
                if phase == "flow":
                    panels.append(("Final flow reconstruction", primary))
            for index, hypothesis in enumerate(reconstruction.hypotheses[1:], start=1):
                tree = decode_tree(hypothesis.prediction, 0, plant_id=plant_id, threshold=threshold)
                _export(destination, f"prediction_{index:02d}", tree, source=source)
                panels.append((f"Hypothesis {index + 1}", tree))
        if command == "visualize":
            _render(destination, sample, baseline, reconstruction, panels, cfg)
    if command == "evaluate":
        _write_rows(output, "per_plant", metrics)
        _write_rows(output, "aggregate", aggregate(metrics))
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Configuration uses --config, --resume and OmegaConf key=value overrides."
    ))
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--input", type=Path, help="Target-free observation NPZ for inference.")
    args, options = parser.parse_known_args(argv)
    cfg, known = load_config("stage2", options)
    _validate(cfg)
    seed_everything(int(cfg.seed), bool(cfg.trainer.deterministic))
    device = select_device(cfg)
    if args.command.startswith("train"):
        if args.input is not None:
            parser.error("--input is available for inference")
        phase = MODELS[cfg.stage2.model] if args.command == "train" else args.command.removeprefix("train-")
        output = run_training(cfg, phase, device, known.resume)
    else:
        if known.resume:
            parser.error("--resume is available for training")
        output = run_predictions(cfg, args.command, device, args.input)
    print(output, flush=True)


if __name__ == "__main__":
    main()
