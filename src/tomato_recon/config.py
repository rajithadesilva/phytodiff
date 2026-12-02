"""Small Hydra-compatible configuration loader used by all entry points."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import warnings
from pathlib import Path
from typing import Sequence

from omegaconf import DictConfig, OmegaConf


STAGE_CONFIGS = {
    "encoder": "encoder/kpconvx.yaml",
    "pointnext": "encoder/pointnext.yaml",
    "sonata_ptv3": "encoder/sonata_ptv3.yaml",
    "kpconvx": "encoder/kpconvx.yaml",
    "diffusion": "diffusion/default.yaml",
    "aggfm": "flow_matching/aggfm.yaml",
    "stem_branch": "flow_matching/stem_branch.yaml",
    "graph": "graph/default.yaml",
    "parametric": "parametric/default.yaml",
    "joint": "experiment/combined_stage1_K256.yaml",
    "infer": "infer.yaml",
    "smoke": "smoke/all.yaml",
}


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _parse_cli(stage: str, argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config-name")
    parser.add_argument("--config")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--resume")
    if stage == "aggfm":
        checkpoint.add_argument("--warm-start", metavar="PATH")
    parser.add_argument("--help", action="store_true")
    return parser.parse_known_args(argv)


def load_config(
    stage: str,
    argv: Sequence[str] | None = None,
    *,
    config_path: str | Path | None = None,
) -> tuple[DictConfig, argparse.Namespace]:
    known, overrides = _parse_cli(stage, argv)
    root = repository_root()
    base = OmegaConf.load(root / "configs/config.yaml")
    data = OmegaConf.load(root / "configs/data/combined.yaml")
    cfg = OmegaConf.merge(base, {"data": data})
    stage_relative = STAGE_CONFIGS.get(stage, f"{stage}/default.yaml")
    stage_path = root / "configs" / stage_relative
    if stage_path.exists():
        cfg = OmegaConf.merge(cfg, OmegaConf.load(stage_path))
    if stage == "aggfm":
        OmegaConf.set_struct(cfg.model.aggfm, True)
    requested = known.config or config_path
    if requested:
        selected_path = Path(requested)
        if not selected_path.is_absolute():
            selected_path = root / selected_path
    else:
        name = known.config_name or stage
        relative = STAGE_CONFIGS.get(name, STAGE_CONFIGS.get(stage, f"{stage}/default.yaml"))
        selected_path = root / "configs" / relative
    if selected_path.exists() and selected_path.resolve() != stage_path.resolve():
        cfg = OmegaConf.merge(cfg, OmegaConf.load(selected_path))
    elif not selected_path.exists():
        raise FileNotFoundError(f"configuration not found: {selected_path}")
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    OmegaConf.resolve(cfg)
    validate_config(cfg, stage)
    return cfg, known


def validate_config(cfg: DictConfig, stage: str | None = None) -> None:
    from tomato_recon.data.processed import (
        normalise_dataset_selection,
        normalise_point_cloud_types,
    )

    cfg.data.dataset = normalise_dataset_selection(cfg.data.get("dataset", "combined"))
    if "pcl_type" in cfg.data:
        raise ValueError("data.pcl_type is unsupported; configure the data.pcl_types array")
    cfg.data.pcl_types = list(
        normalise_point_cloud_types(cfg.data.get("pcl_types", ["full"]))
    )
    if int(cfg.data.max_nodes) <= 1:
        raise ValueError("data.max_nodes must be greater than one")
    if stage == "diffusion":
        if int(cfg.data.max_nodes) != 256:
            raise ValueError("DiffTS stage 2 requires data.max_nodes=256")
        if str(cfg.model.diffusion.variant) not in {"points", "points_stage1"}:
            raise ValueError("DiffTS variant must be points or points_stage1")
        if int(cfg.model.diffusion.max_points) < 2:
            raise ValueError("DiffTS max_points must be at least two")
    if stage == "aggfm":
        settings = cfg.model.aggfm
        if cfg.data.stage2_frame not in {"cached", "scan_median", "measured_base"}:
            raise ValueError("stage2_frame must be cached, scan_median or measured_base")
        if cfg.trainer.selection_metric not in {"chamfer", "attachment"}:
            raise ValueError("selection_metric must be chamfer or attachment")
        if settings.variant not in {"slots", "stem_branch"}:
            raise ValueError("AG-GFM variant must be slots or stem_branch")
        curves = settings.stem_branch
        if settings.variant == "stem_branch" and not cfg.trainer.freeze_stage1:
            raise ValueError("stem_branch requires a frozen Stage 1 encoder")
        if type(curves.refine) is not bool or (curves.refine and settings.variant != "stem_branch"):
            raise ValueError("stem_branch.refine requires the stem_branch variant")
        if type(curves.curve_points) is not int or curves.curve_points < 2:
            raise ValueError("stem_branch.curve_points must be an integer >= 2")
        for key in ("branch_voxel_m", "branch_radius_m", "branch_min_length_m", "max_attachment_m"):
            if not math.isfinite(curves[key]) or curves[key] <= 0:
                raise ValueError(f"stem_branch.{key} must be finite and positive")
        if not 0 <= curves.branch_skeleton_probability <= 1:
            raise ValueError("stem_branch.branch_skeleton_probability must be in [0, 1]")
        if settings.observed_seeds is None:
            settings.observed_seeds = int(cfg.data.max_nodes)
        if type(settings.observed_seeds) is not int or not 1 <= settings.observed_seeds <= int(cfg.data.max_nodes):
            raise ValueError("AG-GFM observed_seeds must be in 1..data.max_nodes")
        seeds = settings.seeds
        if seeds.mode not in ("observed_only", "fixed_axial", "adaptive_axial"):
            raise ValueError("AG-GFM seeds.mode must be observed_only, fixed_axial or adaptive_axial")
        if seeds.activation not in ("learned", "coverage"):
            raise ValueError("AG-GFM seeds.activation must be learned or coverage")
        if type(seeds.max_axial_queries) is not int or seeds.max_axial_queries < 2:
            raise ValueError("AG-GFM max_axial_queries must be an integer >= 2")
        if seeds.mode != "observed_only" and seeds.max_axial_queries > int(cfg.data.max_nodes):
            raise ValueError("AG-GFM max_axial_queries cannot exceed data.max_nodes in axial modes")
        if type(seeds.fixed_axial_count) is not int or not 0 <= seeds.fixed_axial_count <= seeds.max_axial_queries:
            raise ValueError("AG-GFM fixed_axial_count must be an integer in 0..max_axial_queries")
        for key in ("necessity_threshold", "coverage_confidence_threshold"):
            if type(seeds[key]) not in (int, float) or not 0 <= seeds[key] <= 1:
                raise ValueError(f"AG-GFM seeds.{key} must be in [0, 1]")
        for key in ("coverage_sigma_m", "coverage_match_radius_m", "necessity_positive_weight"):
            if type(seeds[key]) not in (int, float) or not math.isfinite(seeds[key]) or seeds[key] <= 0:
                raise ValueError(f"AG-GFM seeds.{key} must be finite and positive")
        for key in ("stem_prior_strength", "height_attention_bias"):
            if type(seeds[key]) not in (int, float) or not math.isfinite(seeds[key]) or seeds[key] < 0:
                raise ValueError(f"AG-GFM seeds.{key} must be finite and nonnegative")
        for key in ("hidden_dim", "heads", "blocks", "max_points", "memory_points", "graph_neighbors"):
            if int(settings[key]) < 1:
                raise ValueError(f"AG-GFM {key} must be positive")
        if int(settings.hidden_dim) % int(settings.heads):
            raise ValueError("AG-GFM hidden_dim must be divisible by heads")
        if float(settings.xyz_scale_m) <= 0 or float(settings.existence_scale) <= 0:
            raise ValueError("AG-GFM channel scales must be positive")
        if not 0 <= float(settings.dropout) < 1:
            raise ValueError("AG-GFM dropout must be in [0, 1)")
        if float(settings.min_seed_distance_m) < 0:
            raise ValueError("AG-GFM min_seed_distance_m must be nonnegative")
        if int(cfg.model.encoder.num_semantic_classes) != 5:
            raise ValueError("AG-GFM anatomical mapping requires the five Stage 1 semantic classes")
        if float(settings.active_logit) <= 0 or float(settings.inactive_logit) >= 0:
            raise ValueError("AG-GFM active/inactive logits must be positive/negative")
        for weights in (settings.matching, settings.loss):
            if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in weights.values()):
                raise ValueError("AG-GFM matching/loss weights must be finite and nonnegative")
        if int(cfg.trainer.batch_size) < 1 or int(cfg.trainer.validation_interval) < 1:
            raise ValueError("AG-GFM batch_size/validation_interval must be positive")
        if cfg.trainer.validation_view is not None and cfg.trainer.validation_view not in cfg.data.pcl_types:
            raise ValueError("validation_view must be among selected pcl_types")
        if int(cfg.inference.flow_steps) < 1 or str(cfg.inference.solver) not in {"euler", "heun"}:
            raise ValueError("AG-GFM requires positive flow_steps and euler/heun solver")
        if not 0 < float(cfg.inference.existence_threshold) < 1 or int(cfg.inference.min_nodes) < 1:
            raise ValueError("AG-GFM requires threshold in (0,1) and min_nodes >= 1")
    if float(cfg.model.encoder.skeleton_threshold_m) <= 0:
        raise ValueError("model.encoder.skeleton_threshold_m must be positive")
    if float(cfg.model.encoder.junction_threshold_multiplier) <= 0:
        raise ValueError("model.encoder.junction_threshold_multiplier must be positive")
    if str(cfg.export.up_axis) != "Z" or float(cfg.export.meters_per_unit) != 1.0:
        raise ValueError("USD export currently supports only Z-up and meters_per_unit=1.0")
    if bool(cfg.fruit.enabled) and not Path(str(cfg.fruit.pseudo_labels_dir)).is_dir():
        warnings.warn(
            "fruit pseudo-label cache is absent; disabling the optional fruit branch/losses",
            RuntimeWarning,
            stacklevel=2,
        )
        cfg.fruit.enabled = False
    if stage in {"encoder", "joint", "infer", None}:
        from tomato_recon.models.encoders.registry import ensure_backbone_available

        ensure_backbone_available(str(cfg.model.encoder.name))


def config_hash(cfg: DictConfig) -> str:
    payload = OmegaConf.to_container(cfg, resolve=True)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def save_resolved_config(cfg: DictConfig, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "resolved_config.yaml"
    OmegaConf.save(cfg, path)
    return path
