"""Patch dataset for window-readable real C3 scenes."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Protocol

from torch import Tensor
from torch.utils.data import Dataset

from cwg_diff.data.spatial_split import PatchRegion


class C3WindowScene(Protocol):
    scene_id: str
    shape: tuple[int, int]

    def read_c3(
        self, row: int, col: int, height: int, width: int
    ) -> tuple[Tensor, Tensor]: ...


class RealC3PatchDataset(Dataset):
    """Index fixed-size scene windows while retaining scene provenance."""

    def __init__(
        self,
        scenes: Sequence[C3WindowScene],
        patch_size: int,
        stride: int | None = None,
        max_patches_per_scene: int | None = None,
        selection_seed: int = 0,
        regions: Sequence[PatchRegion] | None = None,
        positions: Sequence[tuple[int, int, int]] | None = None,
    ):
        if patch_size < 1:
            raise ValueError("patch_size must be positive")
        stride = patch_size if stride is None else stride
        if stride < 1:
            raise ValueError("stride must be positive")
        if max_patches_per_scene is not None and max_patches_per_scene < 1:
            raise ValueError("max_patches_per_scene must be positive")
        self.scenes = list(scenes)
        scene_ids = [scene.scene_id for scene in self.scenes]
        if len(set(scene_ids)) != len(scene_ids):
            raise ValueError("duplicate scene_id values are not allowed")
        self.scene_source_paths_by_id = {
            scene.scene_id: str(
                getattr(
                    scene,
                    "directory",
                    getattr(scene, "path", scene.scene_id),
                )
            )
            for scene in self.scenes
        }
        if regions is not None and len(regions) != len(self.scenes):
            raise ValueError("regions must contain exactly one region per scene")

        self.patch_size = patch_size
        self.index: list[tuple[int, int, int, str]] = []
        self.candidate_counts_by_scene: dict[str, int] = {}
        if positions is not None:
            # Fixed evaluation set: coordinates were chosen once and are shared
            # by every method and every polarization mode.
            for scene_index, row, col in positions:
                if not 0 <= scene_index < len(self.scenes):
                    raise ValueError("fixed patch refers to an unknown scene index")
                height, width = self.scenes[scene_index].shape
                if row < 0 or col < 0 or row + patch_size > height or col + patch_size > width:
                    raise ValueError(
                        f"fixed patch ({row},{col}) does not fit scene "
                        f"{self.scenes[scene_index].scene_id}"
                    )
                self.index.append((scene_index, int(row), int(col), "fixed"))
            for scene_index, _, _, _ in self.index:
                scene_id = self.scenes[scene_index].scene_id
                self.candidate_counts_by_scene[scene_id] = (
                    self.candidate_counts_by_scene.get(scene_id, 0) + 1
                )
            return
        randomizer = random.Random(selection_seed)
        for scene_index, scene in enumerate(self.scenes):
            height, width = scene.shape
            if regions is None:
                region = PatchRegion(0, height, 0, width, "full")
            else:
                region = regions[scene_index]
                if region.row_end > height or region.col_end > width:
                    raise ValueError(
                        "each region must be inside its corresponding scene"
                    )
                if min(region.shape) < patch_size:
                    raise ValueError("each region must fit a full patch")
            positions = [
                (scene_index, row, col, region.role)
                for row in range(region.row_start, region.row_end - patch_size + 1, stride)
                for col in range(region.col_start, region.col_end - patch_size + 1, stride)
            ]
            if max_patches_per_scene is not None and len(positions) > max_patches_per_scene:
                positions = randomizer.sample(positions, max_patches_per_scene)
            self.index.extend(positions)
            self.candidate_counts_by_scene[scene.scene_id] = len(positions)
        if not self.index:
            raise ValueError("no patch fits inside the supplied scenes")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> dict[str, object]:
        scene_index, row, col, region_role = self.index[index]
        scene = self.scenes[scene_index]
        c3, valid_mask = scene.read_c3(
            row, col, self.patch_size, self.patch_size
        )
        return {
            "c3": c3,
            "valid_mask": valid_mask,
            "scene_id": scene.scene_id,
            "source_path": self.scene_source_paths_by_id[scene.scene_id],
            "row": row,
            "col": col,
            "region_role": region_role,
        }
