"""Train AG-GFM on selected source datasets and views, choosing best on validation."""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tomato_recon.config import load_config, save_resolved_config
from tomato_recon.data.aggfm import dataset_compatibility, from_sample, prepare_input
from tomato_recon.data.processed import PointCloudViewDataset
from tomato_recon.evaluation.aggfm import evaluate_dataset
from tomato_recon.models.flow_matching.losses import training_loss
from tomato_recon.models.flow_matching.runtime import (
    create_model, create_stage1, extract_stage1, load_checkpoint, require_schema, save_checkpoint,
)
from tomato_recon.train.common import TrainingProgress, seed_everything, select_device


def validation_view(cfg):
    if "top_down" in cfg.data.pcl_types:
        return "top_down"
    return str(cfg.trainer.validation_view or cfg.data.pcl_types[0])


def validation_views(cfg):
    if cfg.trainer.selection_metric == "attachment":
        return ((str(cfg.trainer.validation_view),) if cfg.trainer.validation_view is not None
                else tuple(cfg.data.pcl_types))
    return (validation_view(cfg),)


def selection_score(validation, metric):
    if metric == "attachment":
        row = validation["plant_averaged"]
        return (-row.get("attachment_f1_20mm", 0.0), row["root_distance_m"], row["skeleton_chamfer_m"])
    return (validation["overall"]["skeleton_chamfer_m"],)


def make_dataset(cfg, split, views=None):
    return PointCloudViewDataset(cfg.data.processed_root, split=split, dataset=cfg.data.dataset,
                                 pcl_types=tuple(cfg.data.pcl_types) if views is None else views)


def check_split_isolation(train, val):
    """Also check repeated scans of the same source plant across every manifest split."""
    groups = {}
    for item in train.full_dataset.manifest["instances"]:
        if item.get("status") != "complete":
            continue
        if train.dataset != "combined" and item["dataset"] != train.dataset:
            continue
        key = (item["dataset"], item["source_plant_id"])
        split = item.get("split")
        if key in groups and groups[key] != split:
            raise ValueError(f"plant-level split leakage for {key}")
        groups[key] = split
    if not len(train) or not len(val):
        raise ValueError("selected dataset needs nonempty train and validation splits")


def main(argv=None):
    cfg, known = load_config("aggfm", argv)
    use_curves = cfg.model.aggfm.variant == "stem_branch"
    if use_curves and cfg.model.aggfm.stem_branch.refine and not (known.resume or known.warm_start):
        raise ValueError("stem_branch refinement requires --warm-start from a baseline or --resume")
    output = Path(str(cfg.output.dir))
    if output == Path(f"outputs/aggfm/{cfg.data.dataset}"):
        output = output / "_".join(cfg.data.pcl_types)
        cfg.output.dir = str(output)
    if not known.resume and any((output / name).exists() for name in ("last.ckpt", "best.ckpt")):
        raise FileExistsError(f"{output} contains checkpoints; use --resume or a new output.dir")
    if known.warm_start and Path(known.warm_start).resolve().parent == output.resolve():
        raise FileExistsError(f"warm-start requires a new output.dir outside {output}")

    seed_everything(int(cfg.seed), bool(cfg.trainer.deterministic))
    device = select_device(cfg)
    train = make_dataset(cfg, "train")
    views = validation_views(cfg)
    val = make_dataset(cfg, "val", views)
    check_split_isolation(train, val)
    loader = DataLoader(train, batch_size=int(cfg.trainer.batch_size), shuffle=True,
                        num_workers=int(cfg.trainer.num_workers), collate_fn=list)
    compatibility = dataset_compatibility(cfg.data.processed_root, str(cfg.data.dataset))
    checkpoint_path = known.resume or known.warm_start
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False) if checkpoint_path else None
    if checkpoint is not None:
        require_schema(checkpoint)
    encoder, stage1_hash = create_stage1(cfg, device, compatibility=compatibility, source=checkpoint is None)
    model = create_model(cfg).to(device)
    frozen = bool(cfg.trainer.freeze_stage1)
    encoder.requires_grad_(not frozen)
    groups = [{"params": model.parameters(), "lr": float(cfg.trainer.learning_rate)},
              {"params": encoder.parameters(), "lr": float(cfg.trainer.stage1_learning_rate)}]
    optimizer = torch.optim.AdamW(groups, weight_decay=float(cfg.trainer.weight_decay))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    start, best, stale = 0, (float("inf"),), 0
    best_chamfer = float("inf")
    if checkpoint is not None:
        load_checkpoint(checkpoint_path, model, encoder, cfg, compatibility=compatibility,
                        optimizer=optimizer, scheduler=scheduler, resume=bool(known.resume),
                        warm_start=bool(known.warm_start), payload=checkpoint)
        stage1_hash = checkpoint["stage1_checkpoint_sha256"]
        if known.resume:
            start = int(checkpoint["epoch"]) + 1
            best_chamfer = float(checkpoint["metrics"]["best_val_skeleton_chamfer_m"])
            best = tuple(checkpoint["metrics"].get("best_validation_selection", [best_chamfer]))
            stale = int(checkpoint.get("stale", 0))
        else:
            cfg.model.encoder.checkpoint = checkpoint["stage1_checkpoint"]
    save_resolved_config(cfg, output)
    epochs = start + 1 if cfg.trainer.fast_dev_run else int(cfg.trainer.max_epochs)
    for epoch in range(start, epochs):
        model.train()
        encoder.train(not frozen)
        totals, count = {}, 0
        batch_total = 1 if cfg.trainer.fast_dev_run else len(loader)
        print(f"[aggfm/train] Epoch {epoch + 1}/{epochs} | Starting training | "
              f"batches={batch_total} | device={device}", flush=True)
        progress = TrainingProgress("aggfm/train", epoch + 1, epochs, batch_total, log_interval=1)
        for batch_index, plants in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            for plant in plants:
                legacy_seed = (int(cfg.seed) + epoch * len(train) + count
                               if cfg.data.stage2_frame == "cached" else None)
                data = prepare_input(from_sample(plant), cfg, legacy_seed, epoch=epoch).to(device)
                condition = extract_stage1(encoder, data.points_only(), frozen=frozen)
                if use_curves:
                    losses, diagnostics = model.training_loss(condition, data), {}
                else:
                    seeds, memory = model.condition(condition)
                    losses, diagnostics = training_loss(model, seeds, memory, data, cfg.model.aggfm)
                if not torch.isfinite(losses["loss"]):
                    raise FloatingPointError(f"non-finite loss for {data.plant_id}")
                (losses["loss"] / len(plants)).backward()
                for key, value in {**losses, **{f"match_{k}": v for k, v in diagnostics.items()}}.items():
                    totals[key] = totals.get(key, 0.0) + float(value.detach() if isinstance(value, torch.Tensor) else value)
                count += 1
            torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]],
                                           float(cfg.trainer.gradient_clip), error_if_nonfinite=True)
            optimizer.step()
            progress.update({"loss": totals["loss"]}, batch_index + 1, sample_count=count)
            if cfg.trainer.fast_dev_run:
                break
        summary = {key: value/count for key, value in totals.items()}
        progress.close({"loss": summary["loss"]})
        validate_now = cfg.trainer.fast_dev_run or (epoch + 1) % int(cfg.trainer.validation_interval) == 0
        improved = False
        if validate_now:
            validation_count = 1 if cfg.trainer.fast_dev_run else len(val)
            print(f"[aggfm/val] Epoch {epoch + 1}/{epochs} | Validating {validation_count} samples "
                 f"(views={','.join(views)})", flush=True)
            validation = evaluate_dataset(model, encoder, cfg, val,
                                           max_samples=1 if cfg.trainer.fast_dev_run else None,
                                           progress_label=f"[aggfm/val] Epoch {epoch + 1}/{epochs}")
            score = selection_score(validation, cfg.trainer.selection_metric)
            scheduler.step(score[0])
            improved = score < best
            best, stale = (score, 0) if improved else (best, stale + 1)
            best_chamfer = min(best_chamfer, validation["overall"]["skeleton_chamfer_m"])
            summary.update({f"val_{k}": v for k, v in validation["overall"].items()})
            (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
        summary["best_val_skeleton_chamfer_m"] = best_chamfer
        summary["best_validation_selection"] = list(best)
        summary["selection_metric"] = str(cfg.trainer.selection_metric)
        summary["selection_view"] = views[0] if len(views) == 1 else "all"
        summary["selection_views"] = list(views)
        for name in (["last.ckpt", "best.ckpt"] if improved else ["last.ckpt"]):
            save_checkpoint(output / name, model, encoder, optimizer, cfg, epoch, summary,
                             stage1_hash, compatibility, scheduler=scheduler, stale=stale)
        (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        score_name, score_value = ("attachment F1", -best[0]) if cfg.trainer.selection_metric == "attachment" else (
            "skeleton Chamfer (m)", best[0])
        print(f"AG-GFM epoch {epoch + 1}: loss={summary['loss']:.5f}; best {score_name}={score_value:.6f}",
              flush=True)
        if stale >= int(cfg.trainer.early_stop_patience):
            break


if __name__ == "__main__":
    main()
