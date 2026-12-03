from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

from tomato_recon.data.collate import collate_plant_samples
from tomato_recon.data.processed import PointCloudViewDataset, ProcessedPlantDataset
from tomato_recon.data.schemas import PlantSample
from tomato_recon.models.stage2.autoencoder import Skeleton
from tomato_recon.models.stage2.observation import Observation
from tomato_recon.train.common import selected_dataset, selected_point_cloud_types


SKELETON_ARRAYS = ("node_xyz", "node_valid", "parent_index", "organ_type", "topology_role")


class CompleteSkeletons(Dataset):
    """Load only complete skeleton arrays, once per manifest instance."""

    def __init__(self, dataset: ProcessedPlantDataset) -> None:
        self.paths = dataset.paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Skeleton:
        with np.load(self.paths[index], allow_pickle=False) as cache:
            xyz, valid, parent, organ, role = (torch.from_numpy(cache[key]) for key in SKELETON_ARRAYS)
        return Skeleton(xyz.float(), valid.bool(), parent.long(), organ.long(), role.long())


def collate_skeletons(skeletons: Sequence[Skeleton]) -> Skeleton:
    return Skeleton(*(
        torch.stack([getattr(skeleton, name) for skeleton in skeletons])
        for name in ("xyz", "valid", "parent", "organ", "role")
    ))


def limit_points(sample: PlantSample, count: int, seed: int) -> PlantSample:
    valid = sample.point_valid.nonzero().flatten()
    if len(valid) > count:
        rng = torch.Generator().manual_seed(seed)
        valid = valid[torch.randperm(len(valid), generator=rng)[:count].sort().values]
    return replace(sample, **{
        key: getattr(sample, key)[valid]
        for key in ("xyz", "rgb", "normals", "semantic", "instance", "point_valid")
    })


class ObservedPlants(Dataset):
    def __init__(self, dataset: PointCloudViewDataset, max_points: int, seed: int) -> None:
        self.dataset = dataset
        self.max_points = max_points
        self.seed = seed

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> PlantSample:
        return limit_points(self.dataset[index], self.max_points, self.seed)


def stage2_dataset(cfg: DictConfig, split: str, *, complete: bool = False, visuals: bool = False):
    root = cfg.data.processed_root
    dataset = selected_dataset(cfg)
    if complete and not visuals:
        result = CompleteSkeletons(ProcessedPlantDataset(root, split=split, dataset=dataset))
    else:
        views = ("full",) if complete else selected_point_cloud_types(cfg)
        result = ObservedPlants(
            PointCloudViewDataset(root, split=split, dataset=dataset, pcl_types=views),
            int(cfg.data.max_points), int(cfg.seed),
        )
    if not len(result):
        raise ValueError(f"no samples for dataset {dataset!r}, split {split!r} at {root}")
    return result


def make_loader(
    cfg: DictConfig, split: str, *, complete: bool, shuffle: bool,
    generator: torch.Generator | None = None,
) -> DataLoader:
    dataset = stage2_dataset(cfg, split, complete=complete)
    return DataLoader(
        dataset, batch_size=int(cfg.trainer.batch_size), shuffle=shuffle,
        num_workers=int(cfg.trainer.num_workers),
        collate_fn=collate_skeletons if complete else collate_plant_samples,
        generator=generator,
    )


def split_membership(cfg: DictConfig) -> dict[str, list[list[str]]]:
    dataset = ProcessedPlantDataset(cfg.data.processed_root, dataset=selected_dataset(cfg))
    groups: dict[tuple[str, str], str] = {}
    result: dict[str, list[list[str]]] = {}
    for entry in dataset.instances:
        source = str(entry["dataset"])
        plant = str(entry["source_plant_id"])
        instance = str(entry["source_instance_id"])
        split = str(entry.get("split", dataset.manifest.get("split", "")))
        if split not in {"train", "val", "test"}:
            raise ValueError(f"{source}/{instance} has invalid plant split {split!r}")
        if groups.setdefault((source, plant), split) != split:
            raise ValueError(f"source plant {source}/{plant} appears in multiple splits")
        result.setdefault(source, []).append([instance, plant, split])
    return {source: sorted(rows) for source, rows in sorted(result.items())}


def load_observation(path: Path, max_points: int, seed: int) -> Observation:
    """Read a target-free observation already expressed in the model coordinate frame."""
    with np.load(path, allow_pickle=False) as cache:
        xyz = torch.as_tensor(cache["xyz"], dtype=torch.float32)
        if xyz.ndim != 2 or xyz.size(-1) != 3:
            raise ValueError("input xyz must have shape [N, 3]")
        valid = torch.as_tensor(cache.get("point_valid", np.ones(len(xyz))), dtype=torch.bool)
        if valid.shape != xyz.shape[:1]:
            raise ValueError("input point_valid must have shape [N]")
        rgb = torch.as_tensor(cache.get("rgb", np.zeros_like(xyz)), dtype=torch.float32)
        normals = torch.as_tensor(cache.get("normals", np.zeros_like(xyz)), dtype=torch.float32)
    if rgb.shape != xyz.shape or normals.shape != xyz.shape:
        raise ValueError("input rgb and normals must match xyz [N, 3]")
    slots = valid.nonzero().flatten()
    if len(slots) > max_points:
        rng = torch.Generator().manual_seed(seed)
        slots = slots[torch.randperm(len(slots), generator=rng)[:max_points].sort().values]
    if not len(slots) or not all(torch.isfinite(value[slots]).all() for value in (xyz, rgb, normals)):
        raise ValueError("input must contain finite, valid points and features")
    return Observation(xyz[slots][None], rgb[slots][None], normals[slots][None], valid[slots][None])
