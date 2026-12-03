from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from tomato_recon.models.stage2.latent_flow import ADAPTIVE_VARIANTS
from tomato_recon.models.stage2.observation import PREDICTOR_FEATURES
from tomato_recon.models.stage2.system import Stage2System
from tomato_recon.train.common import (
    dataset_compatibility_contains, load_checkpoint, selected_dataset, selected_point_cloud_types,
)


SCHEMA = "easlf-stage2-v1"
COORDINATES = {"up_axis": "Z", "meters_per_unit": 1.0, "origin": "processed_root_translation"}
REPRESENTATION = {
    "node_mask": "node_valid", "root_parent": -1, "indices": "padded_node_slots",
    "parent_logits": "[batch, child_slot, parent_slot]",
}


def experiment_dir(
    cfg: DictConfig, phase: str, *, variant: str | None = None, for_upstream: bool = False,
) -> Path:
    stage = cfg.stage2
    root = Path(cfg.paths.output_root) / selected_dataset(cfg)
    if phase != "ae":
        root /= "+".join(sorted(selected_point_cloud_types(cfg)))
    root /= phase
    if phase == "flow":
        root /= variant or str(stage.flow.variant)
    if stage.run and not for_upstream:
        run = Path(str(stage.run))
        if run.name != str(stage.run) or run.name in {"", ".", ".."}:
            raise ValueError("stage2.run must be a single directory name")
        root /= run
    return root


def predecessor(cfg: DictConfig, field: str, phase: str) -> Path:
    value = cfg.stage2.get(field)
    if value:
        return Path(value)
    return experiment_dir(cfg, phase, for_upstream=True) / "best.ckpt"


def read_stage2(path: Path, phases: tuple[str, ...]) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"required Stage 2 checkpoint for {', '.join(phases)} missing: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != SCHEMA or payload.get("phase") not in phases:
        raise ValueError(f"{path} must be an EA-SLF checkpoint for {', '.join(phases)}")
    if payload.get("coordinates") != COORDINATES or payload.get("skeleton") != REPRESENTATION:
        raise ValueError(f"incompatible Stage 2 skeleton representation in {path}")
    return payload


def check_lineage(
    payload: dict, compatibility: dict, members: dict, *, exact: bool = False,
) -> None:
    upstream = payload["dataset_compatibility"]
    upstream_members = payload["split_membership"]
    if exact and (upstream["signature"] != compatibility["signature"] or upstream_members != members):
        raise ValueError("resume requires the original dataset and plant splits")
    if not dataset_compatibility_contains(upstream, compatibility):
        raise ValueError("checkpoint preprocessing does not cover the selected datasets")
    if any(rows != upstream_members.get(source) for source, rows in members.items()):
        raise ValueError("checkpoint and requested dataset use different plant split membership")


def _mapping(cfg: DictConfig, *drop: str) -> dict:
    value = OmegaConf.to_container(cfg, resolve=True)
    return {key: option for key, option in value.items() if key not in drop}


def _uses_stage1(predictor: dict) -> bool:
    return any(predictor[key] for key in (*PREDICTOR_FEATURES, "global_features"))


def initialise_training(
    cfg: DictConfig, phase: str, compatibility: dict, members: dict,
) -> tuple[Stage2System, dict[str, str]]:
    stage = cfg.stage2
    architecture = {"ae": _mapping(stage.autoencoder), "max_nodes": int(cfg.data.max_nodes)}
    if phase == "ae":
        return Stage2System(architecture, phase), {}

    if phase == "predictor":
        path = predecessor(cfg, "ae_checkpoint", "ae")
        allowed = ("ae",)
    elif phase == "uncertainty":
        path = predecessor(cfg, "predictor_checkpoint", "predictor")
        allowed = ("predictor",)
    else:
        adaptive = str(stage.flow.variant) in ADAPTIVE_VARIANTS
        path = predecessor(cfg, "predictor_checkpoint", "uncertainty" if adaptive else "predictor")
        allowed = ("uncertainty",) if adaptive else ("predictor", "uncertainty")
    previous = read_stage2(path, allowed)
    check_lineage(previous, compatibility, members)
    architecture = deepcopy(previous["architecture"])
    upstream = {**previous.get("upstream", {}), previous["phase"]: str(path)}

    if phase == "predictor":
        predictor = _mapping(stage.predictor, "normalise_latent", "latent_weight", "graph_weight")
        architecture["predictor"] = predictor
        architecture["normalise_latent"] = bool(stage.predictor.normalise_latent)
        # A coordinates-only predictor has no Stage 1 dependency unless evidence is requested.
        encoder_path = stage.encoder_checkpoint or cfg.model.encoder.checkpoint
        if _uses_stage1(predictor) or stage.encoder_checkpoint:
            if not encoder_path or not Path(encoder_path).is_file():
                raise FileNotFoundError(
                    f"Stage 1 checkpoint missing: {encoder_path}; set stage2.encoder_checkpoint"
                )
            encoder_payload = torch.load(encoder_path, map_location="cpu", weights_only=False)
            if encoder_payload.get("stage") != "encoder":
                raise ValueError(f"expected a Stage 1 encoder checkpoint at {encoder_path}")
            architecture["stage1"] = deepcopy(encoder_payload["config"]["model"]["encoder"])
            del encoder_payload
            upstream["stage1"] = str(encoder_path)
    if phase == "uncertainty":
        architecture["uncertainty"] = _mapping(stage.uncertainty, "regularisation", "joint_predictor")
    if phase == "flow":
        architecture.update(
            variant=str(stage.flow.variant), fixed_sigma=float(stage.flow.fixed_sigma),
            flow={name: int(stage.flow[name]) for name in ("hidden_dim", "heads", "layers")},
        )
    joint = (phase == "uncertainty" and stage.uncertainty.joint_predictor) or (
        phase == "flow" and stage.flow.joint_source
    )
    if architecture.get("stage1") and not stage.freeze_stage1 and (phase == "predictor" or joint):
        if architecture["stage1"]["name"] == "sonata_ptv3":
            architecture["stage1"]["tune_mode"] = "full_finetune"
    model = Stage2System(architecture, phase)
    if phase == "predictor":
        with torch.no_grad():
            model.predictor.queries.copy_(previous["model_state"]["teacher.queries"])
        if model.stage1 is not None:
            load_checkpoint(
                encoder_path, model.stage1.encoder,
                expected_dataset_compatibility=compatibility, allow_dataset_subset=True,
            )

    # New heads are initialised independently. Verify every shared tensor was restored.
    state = previous["model_state"]
    if model.uncertainty is None:
        state = {key: tensor for key, tensor in state.items() if not key.startswith("uncertainty.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    prefixes = {
        "predictor": ("predictor.", "stage1."),
        "uncertainty": ("uncertainty.",),
        "flow": ("velocity.",),
    }
    if unexpected or any(not name.startswith(prefixes[phase]) for name in missing):
        raise ValueError(f"incompatible upstream model: missing {missing}, unexpected {unexpected}")
    model.configure_training(freeze_stage1=bool(stage.freeze_stage1), joint_source=bool(joint))
    return model, upstream


def restore_model(payload: dict, *, teacher: bool, for_training: bool = False) -> Stage2System:
    architecture = payload["architecture"]
    if not for_training and architecture.get("stage1") and not _uses_stage1(architecture["predictor"]):
        architecture = {key: value for key, value in architecture.items() if key != "stage1"}
    model = Stage2System(architecture, payload["phase"], teacher=teacher)
    state = payload["model_state"]
    omit = tuple(prefix for module, prefix in (
        (model.teacher, "teacher."), (model.stage1, "stage1."),
    ) if module is None)
    state = {key: tensor for key, tensor in state.items() if not key.startswith(omit)}
    model.load_state_dict(state)
    return model


def save_stage2(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(payload, handle)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
