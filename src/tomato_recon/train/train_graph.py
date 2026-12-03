from __future__ import annotations

import sys
import json

import torch

from tomato_recon.config import load_config
from tomato_recon.data.schemas import SkeletonPrediction
from tomato_recon.evaluation.graph_metrics import graph_metrics
from tomato_recon.models.encoders.base import PointEncoder
from tomato_recon.models.encoders.registry import create_backbone_from_config
from tomato_recon.models.graph.edge_head import BiologicalGraphModel, graph_training_loss
from tomato_recon.models.graph.decode import decode_plant_graph
from tomato_recon.train.common import (
    TrainingProgress,
    create_training_loader,
    epoch_range,
    load_checkpoint,
    load_training_batch,
    maybe_load_upstream,
    selected_point_cloud_types,
    seed_everything,
    select_device,
    stage_output_dir,
    save_checkpoint,
    training_dataset_compatibility,
    write_metrics,
    write_run_metadata,
)


def main(argv: list[str] | None = None) -> None:
    raise RuntimeError("Stage 3 training requires a Stage 2 implementation")
    cfg, known = load_config("graph", argv)
    seed_everything(int(cfg.seed), bool(cfg.trainer.deterministic))
    device = select_device(cfg)
    batch = load_training_batch(cfg, device)
    backbone = create_backbone_from_config(cfg.model.encoder)
    encoder = PointEncoder(backbone, int(cfg.model.encoder.num_semantic_classes)).to(device)
    encoder_hash = maybe_load_upstream(cfg.model.encoder.checkpoint, encoder, batch.samples[0], cfg)
    encoder.requires_grad_(False).eval()
    upstream = {"encoder": encoder_hash} if encoder_hash else {}
    model = BiologicalGraphModel(
        int(cfg.model.encoder.output_dim), int(cfg.model.graph.hidden_dim),
        int(cfg.model.graph.knn_candidates), float(cfg.model.graph.max_edge_length_m)
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.trainer.learning_rate))
    start_epoch = 0
    if known.resume:
        checkpoint = load_checkpoint(
            known.resume, model, optimizer=optimizer,
            expected_dataset_compatibility=training_dataset_compatibility(
                cfg, batch.samples[0]
            ),
            expected_pcl_types=selected_point_cloud_types(cfg),
            expected_max_nodes=int(cfg.data.max_nodes)
        )
        start_epoch = int(checkpoint["epoch"]) + 1
    output_dir = stage_output_dir(cfg, "graph")
    write_run_metadata(cfg, output_dir)
    loader = create_training_loader(cfg)
    best_loss = float("inf")
    metrics = {}
    scores = skeleton = None
    epoch_total = (
        start_epoch + 1
        if bool(cfg.trainer.fast_dev_run)
        else max(int(cfg.trainer.max_epochs), start_epoch + 1)
    )
    for epoch in epoch_range(cfg, start_epoch):
        totals: dict[str, float] = {}
        steps = 0
        progress_bar = TrainingProgress("graph", epoch + 1, epoch_total, len(loader))
        progress = (epoch + 1) / max(int(cfg.trainer.max_epochs), 1)
        noise_std = 0.0 if progress <= 1 / 3 else (0.002 if progress <= 2 / 3 else 0.004)
        for cpu_batch in loader:
            batch = cpu_batch.to(device)
            with torch.no_grad():
                encoded = encoder(
                    batch.xyz, torch.cat([batch.rgb, batch.normals], -1), batch.point_valid
                )
            noisy_xyz = batch.node_xyz + (
                noise_std * torch.randn_like(batch.node_xyz) * batch.node_valid[..., None]
            )
            noisy_flow = batch.parent_flow + noise_std * 20 * torch.randn_like(batch.parent_flow)
            noisy_flow = torch.where(
                batch.parent_flow.norm(dim=-1, keepdim=True) > 0,
                torch.nn.functional.normalize(noisy_flow, dim=-1),
                torch.zeros_like(noisy_flow),
            )
            skeleton = SkeletonPrediction(
                node_xyz=noisy_xyz,
                parent_flow=noisy_flow,
                existence_logit=torch.where(batch.node_valid, 8.0, -8.0),
                confidence=batch.node_valid.float(),
                valid_mask=batch.node_valid,
            )
            scores = model(skeleton, encoded, batch.point_valid)
            loss, parts = graph_training_loss(
                scores,
                batch.organ_type,
                batch.topology_role,
                batch.visibility,
                batch.parent_index,
                batch.node_valid,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            values = {"loss": loss, **parts}
            for name, value in values.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach().cpu())
            steps += 1
            progress_bar.update(totals, steps)
            if bool(cfg.trainer.fast_dev_run):
                break
        metrics = {name: value / max(steps, 1) for name, value in totals.items()}
        metrics["curriculum_noise_std_m"] = noise_std
        progress_bar.close(metrics)
        if metrics["loss"] <= best_loss:
            best_loss = metrics["loss"]
            save_checkpoint(
                output_dir / "best.ckpt",
                stage="graph",
                model=model,
                optimizer=optimizer,
                cfg=cfg,
                sample=batch.samples[0],
                epoch=epoch,
                metrics=metrics,
                upstream=upstream,
            )
    assert scores is not None and skeleton is not None
    if batch.samples[0].graph_target is not None:
        predicted_graph = decode_plant_graph(
            batch.plant_ids[0], skeleton, scores, source={"dataset": "training"}
        )
        metrics.update(graph_metrics(predicted_graph, batch.samples[0].graph_target))
        (output_dir / "smoke_graph.json").write_text(
            json.dumps(predicted_graph.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    save_checkpoint(
        output_dir / "best.ckpt",
        stage="graph",
        model=model,
        optimizer=optimizer,
        cfg=cfg,
        sample=batch.samples[0],
        epoch=epoch,
        metrics=metrics,
        upstream=upstream,
    )
    write_metrics(output_dir, metrics)
    print(f"graph checkpoint: {output_dir / 'best.ckpt'}")


if __name__ == "__main__":
    main(sys.argv[1:])
