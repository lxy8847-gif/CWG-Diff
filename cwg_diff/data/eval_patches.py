"""Deterministic dispersed patch selection for fixed evaluation sets.

Evaluation patches must be reproducible and shared by every method and every
polarization mode, so they are chosen once from the scene geometry and stored
as plain coordinates in JSON.  Selection is:

* **non-overlapping** - candidates live on a ``patch_size`` grid, so no two
  patches share a pixel;
* **valid** - the candidate must be fully inside the product's valid mask;
* **dispersed** - farthest-point sampling over the valid candidates, so picks
  spread over the whole scene instead of clustering.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Protocol, Sequence


class _Scene(Protocol):
    scene_id: str
    shape: tuple[int, int]

    def read_c3(self, row: int, col: int, height: int, width: int): ...


def _valid_candidates(
    scene: _Scene,
    patch_size: int,
    max_candidates: int,
) -> list[tuple[int, int]]:
    height, width = scene.shape
    positions: list[tuple[int, int]] = []
    for row in range(0, height - patch_size + 1, patch_size):
        for col in range(0, width - patch_size + 1, patch_size):
            _, valid = scene.read_c3(row, col, patch_size, patch_size)
            if bool(valid.all()):
                positions.append((row, col))
            if len(positions) >= max_candidates:
                return positions
    return positions


def _farthest_point_sample(
    candidates: Sequence[tuple[int, int]],
    count: int,
) -> list[tuple[int, int]]:
    """Greedy max-min spread; deterministic given the candidate order."""
    if not candidates:
        return []
    chosen = [candidates[0]]
    if count == 1:
        return chosen
    distances = [
        math.hypot(row - chosen[0][0], col - chosen[0][1]) for row, col in candidates
    ]
    for _ in range(count - 1):
        index = max(range(len(candidates)), key=lambda i: distances[i])
        chosen.append(candidates[index])
        row, col = candidates[index]
        for i, (other_row, other_col) in enumerate(candidates):
            distance = math.hypot(other_row - row, other_col - col)
            if distance < distances[i]:
                distances[i] = distance
    return chosen


def select_scene_patches(
    scene: _Scene,
    count: int,
    *,
    patch_size: int = 64,
    max_candidates: int = 20000,
) -> list[tuple[int, int]]:
    candidates = _valid_candidates(scene, patch_size, max_candidates)
    if len(candidates) < count:
        raise ValueError(
            f"scene {scene.scene_id} has only {len(candidates)} valid "
            f"{patch_size}x{patch_size} patches, {count} requested"
        )
    return _farthest_point_sample(candidates, count)


def build_patch_set(
    scenes: Sequence[Any],
    per_scene: int,
    *,
    patch_size: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    entries = []
    for scene in scenes:
        positions = select_scene_patches(scene, per_scene, patch_size=patch_size)
        # A seeded jitter keeps the order reproducible but not raster-ordered.
        order = list(range(len(positions)))
        random.Random(seed).shuffle(order)
        entries.append(
            {
                "scene_id": scene.scene_id,
                "scene_path": str(getattr(scene, "directory", getattr(scene, "path", ""))),
                "patches": [[int(positions[i][0]), int(positions[i][1])] for i in order],
            }
        )
    return {
        "patch_size": int(patch_size),
        "per_scene": int(per_scene),
        "total": int(sum(len(entry["patches"]) for entry in entries)),
        "scenes": entries,
    }


def save_patch_set(path: str | Path, patch_set: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(patch_set, indent=1, ensure_ascii=False), encoding="utf-8")
    return target


def load_patch_set(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "scenes" not in data or not data["scenes"]:
        raise ValueError(f"patch set is empty: {path}")
    declared = int(data.get("total", 0))
    actual = sum(len(entry["patches"]) for entry in data["scenes"])
    if declared and declared != actual:
        raise ValueError(
            f"patch set {path} declares {declared} patches but contains {actual}"
        )
    return data
