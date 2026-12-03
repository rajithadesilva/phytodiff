from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from tomato_recon.config import load_config, repository_root
from tomato_recon.data.processed import (
    make_tiny_sample, plant_instance_id, processed_dataset_compatibility,
    save_processed_sample, write_processed_dataset_manifest,
)
from tomato_recon.data.schemas import PlantGraph
from tomato_recon.data.side import SideSettings, ensure_side
from tomato_recon.data.top_down import TopDownSettings, ensure_top_down
from tomato_recon.models.encoders.base import PointEncoder
from tomato_recon.models.encoders.registry import create_backbone_from_config
from tomato_recon.stage2 import main
from tomato_recon.train.stage2_checkpoints import read_stage2, restore_model
from tomato_recon.train.stage2_data import collate_skeletons, split_membership, stage2_dataset


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "processed"
    manifest = {
        "schema_version": "1.0", "layout": "flat-plant-instance-v1",
        "datasets": {"tomatowur": {"dataset": "tomatowur"},
                     "tomatopgt": {"dataset": "tomatopgt"}},
        "instances": [],
    }
    for i, (source, split) in enumerate([
        ("tomatowur", "train"), ("tomatowur", "val"), ("tomatowur", "test"),
        ("tomatopgt", "train"), ("tomatopgt", "val"), ("tomatopgt", "test"),
    ], 1):
        sample = make_tiny_sample(num_points=24, seed=i)
        plant = plant_instance_id(i)
        entry = {
            "dataset": source, "split": split, "instance_id": plant, "plant_id": plant,
            "source_plant_id": f"source-{i}", "source_instance_id": f"instance-{i}",
            "status": "complete", "cache_file": f"{plant}/full.npz",
            "preprocessing_hash": f"{source}-v1",
        }
        sample = replace(sample, plant_id=plant, graph_target=None,
                         node_xyz=sample.node_xyz + (0 if split == "train" else 0.5),
                         metadata={**sample.metadata, **entry})
        save_processed_sample(sample, root / entry["cache_file"])
        ensure_top_down(root, entry, TopDownSettings())
        ensure_side(root, entry, SideSettings())
        manifest["instances"].append(entry)
    write_processed_dataset_manifest(root, manifest)
    return root, manifest


def options(root, output):
    return [
        f"data.processed_root={root}", f"paths.output_root={output}",
        "data.dataset=tomatowur", "data.pcl_types=[side,top_down]", "data.max_nodes=16",
        "data.max_points=24", "trainer.max_epochs=1", "trainer.devices=0",
        "stage2.autoencoder.latent_dim=8", "stage2.autoencoder.latent_tokens=3",
        *[f"stage2.{key}.{name}={value}"
          for key in ("autoencoder", "predictor", "flow")
          for name, value in (("hidden_dim", 16), ("heads", 2), ("layers", 1))],
        "stage2.flow.steps=2", "stage2.evaluation.vis_count=1",
        "stage2.flow.probability_min=0",
    ]


def stage1_checkpoint(root: Path, path: Path):
    config = OmegaConf.create({"name": "pointnext", "input_dim": 6, "output_dim": 12,
                               "global_dim": 9, "num_semantic_classes": 5})
    model = PointEncoder(create_backbone_from_config(config))
    torch.save({
        "stage": "encoder", "config": {"model": {"encoder": OmegaConf.to_container(config)}},
        "model_state": model.state_dict(),
        "dataset_compatibility": processed_dataset_compatibility(root, "combined"),
    }, path)


def test_stage2_train_resume_evaluate_visualise_and_target_free_infer(dataset, tmp_path):
    torch.set_num_threads(1)
    root, _ = dataset
    output = tmp_path / "output"
    opts = options(root, output)
    encoder = tmp_path / "stage1.ckpt"
    stage1_checkpoint(root, encoder)
    main(["train-ae", *opts])
    base = output / "tomatowur"
    ae = base / "ae"
    assert (ae / "best.ckpt").is_file()
    main(["train-ae", *opts, "--resume", "last", "trainer.max_epochs=2"])
    last = read_stage2(ae / "last.ckpt", ("ae",))
    assert last["epoch"] == 2 and last["scheduler_state"]["last_epoch"] == 2
    assert len((ae / "history.jsonl").read_text().splitlines()) == 2
    assert last["views"] == [] and len(last["split_membership"]["tomatowur"]) == 3
    main(["train", *opts, "stage2.model=autoencoder", "stage2.run=continuous",
          "trainer.max_epochs=2"])
    uninterrupted = read_stage2(ae / "continuous" / "last.ckpt", ("ae",))
    for name, state in last["model_state"].items():
        torch.testing.assert_close(state, uninterrupted["model_state"][name], rtol=0, atol=0)

    main(["train-predictor", *opts, f"stage2.encoder_checkpoint={encoder}",
          "stage2.predictor.normalise_latent=true"])
    run = base / "side+top_down"
    pred = read_stage2(run / "predictor" / "last.ckpt", ("predictor",))
    configuration, _ = load_config("stage2", opts)
    training_target = stage2_dataset(configuration, "train", complete=True)[0]
    predictor = restore_model(pred, teacher=True).eval()
    with torch.no_grad():
        tokens = predictor.teacher(collate_skeletons([training_target]))
    torch.testing.assert_close(pred["model_state"]["normalisation.mean"], tokens.mean(dim=(0, 1)))
    teacher_state = read_stage2(ae / "best.ckpt", ("ae",))["model_state"]
    for name in teacher_state:
        if name.startswith(("teacher.", "decoder.")):
            torch.testing.assert_close(teacher_state[name], pred["model_state"][name])
    assert predictor.predictor.point_projections["point_features"].in_features == 12
    assert predictor.predictor.global_projection.in_features == 9
    for variant in ("gaussian", "fixed_variance"):
        main(["train-flow", *opts, f"stage2.flow.variant={variant}"])
        ablation = read_stage2(run / "flow" / variant / "best.ckpt", ("flow",))
        assert {"flow_matching", "endpoint_graph"} <= ablation["metrics"]["train"].keys()
        assert "preserve" not in ablation["metrics"]["train"]
        assert ablation["architecture"]["variant"] == variant

    main(["train-uncertainty", *opts])
    calibrated = read_stage2(run / "uncertainty" / "last.ckpt", ("uncertainty",))
    for name, state in pred["model_state"].items():
        if name.startswith(("teacher.", "decoder.", "stage1.", "predictor.")):
            torch.testing.assert_close(calibrated["model_state"][name], state)
    assert "gaussian_coverage_error" in calibrated["metrics"]["validation"]
    main(["train-flow", *opts])
    flow = run / "flow" / "evidence_adaptive"
    flow_path = flow / "best.ckpt"
    payload = read_stage2(flow_path, ("flow",))
    for name, state in calibrated["model_state"].items():
        torch.testing.assert_close(payload["model_state"][name], state)
    assert {"preserve", "observation", "flow_matching"} <= payload["metrics"]["train"].keys()

    main(["evaluate", *opts, "stage2.model=autoencoder"])
    auto_rows = json.loads((ae / "evaluate/test/complete/per_plant.json").read_text())
    assert auto_rows[0]["view"] == "complete"
    main(["evaluate", *opts, "stage2.model=latent_predictor"])
    pred_rows = json.loads((run / "predictor/evaluate/test/side+top_down/per_plant.json").read_text())
    assert {row["view"] for row in pred_rows} == {"side", "top_down"}
    main(["evaluate", *opts, "stage2.evaluation.hypotheses=2"])
    evaluation = flow / "evaluate/test/side+top_down"
    rows = json.loads((evaluation / "per_plant.json").read_text())
    assert {row["view"] for row in rows} == {"side", "top_down"}
    assert all(row["tree_valid"] == 1 for row in rows)
    assert {"raw_valid", "repair_fraction", "occluded_recall", "sigma_mean"} <= rows[0].keys()
    assert (evaluation / "aggregate.csv").is_file()
    main(["visualize", *opts, "stage2.evaluation.hypotheses=2"])
    visual = flow / "visualize/test/side+top_down/tomatowur/side/plant_000003"
    for file in ("reconstruction.png", "latent_uncertainty.png", "autoencoder.graph.json",
                 "deterministic.graph.json", "flow_step_000.graph.json", "flow_step_001.graph.json",
                 "prediction_00.graph.json", "prediction_01.graph.json"):
        assert (visual / file).stat().st_size > 0

    for path in (encoder, ae / "best.ckpt", run / "predictor/best.ckpt", run / "uncertainty/best.ckpt"):
        path.unlink()
    observation = tmp_path / "observation.npz"
    np.savez(observation, xyz=make_tiny_sample(num_points=24).xyz.numpy())
    assert restore_model(payload, teacher=False).teacher is None
    main(["infer", *opts, "--input", str(observation),
          "data.processed_root=/unused", "stage2.evaluation.hypotheses=2"])
    for i in range(2):
        exported = flow / f"infer/observation/prediction_{i:02d}.graph.json"
        PlantGraph.from_dict(json.loads(exported.read_text())).validate()


def test_split_isolation_and_views(dataset, tmp_path):
    root, manifest = dataset
    cfg, _ = load_config("stage2", options(root, tmp_path))
    for split in ("train", "val", "test"):
        assert len(stage2_dataset(cfg, split, complete=True)) == 1
        observed = stage2_dataset(cfg, split)
        assert len(observed) == 2
        assert observed[0].plant_id == observed[1].plant_id
        assert {observed[i].metadata["pcl_type"] for i in range(2)} == {"top_down", "side"}
    assert set(split_membership(cfg)) == {"tomatowur"}
    manifest["instances"][1]["source_plant_id"] = manifest["instances"][0]["source_plant_id"]
    write_processed_dataset_manifest(root, manifest)
    with pytest.raises(ValueError, match="multiple splits"):
        split_membership(cfg)


def test_makefile_forwards_dataset_views_and_checkpoints():
    targets = ("stage2-train-ae", "stage2-train-predictor", "stage2-train-uncertainty",
               "stage2-train-flow", "stage2-train", "stage2-evaluate", "stage2-infer",
               "stage2-visualize", "check-smoke-stage2")
    result = subprocess.run([
        "make", "-n", *targets, "STAGE2_DATASET=pheno4d", "STAGE2_PCL_TYPES=side full top_down",
        "STAGE2_AE_CHECKPOINT=ae.ckpt", "STAGE2_PREDICTOR_CHECKPOINT=pred.ckpt",
        "STAGE2_ENCODER_CHECKPOINT=enc.ckpt", "STAGE2_CHECKPOINT=flow.ckpt",
        "STAGE2_PROCESSED_ROOT=processed", "STAGE2_FLOW_VARIANT=adaptive_variance",
        "STAGE2_RESUME=last", "STAGE2_OVERRIDES=trainer.devices=0",
    ], cwd=repository_root(), capture_output=True, text=True, check=True)
    for field in (
        "data.dataset=pheno4d", "data.pcl_types=[side,full,top_down]", "data.processed_root=processed",
        "stage2.ae_checkpoint=ae.ckpt", "stage2.predictor_checkpoint=pred.ckpt",
        "stage2.encoder_checkpoint=enc.ckpt", "stage2.checkpoint=flow.ckpt",
        "stage2.flow.variant=adaptive_variance", "trainer.devices=0",
    ):
        assert result.stdout.count(field) == len(targets) - 1
    assert result.stdout.count('--resume "last"') == 5
