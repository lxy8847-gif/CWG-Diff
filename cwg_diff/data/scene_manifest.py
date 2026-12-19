"""Scene-level split manifests and leakage checks."""

from __future__ import annotations

from pathlib import Path


def read_manifest(path: str | Path) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]


def validate_disjoint_manifests(splits: dict[str, list[str]]) -> None:
    owner: dict[str, str] = {}
    for split, scenes in splits.items():
        for scene in scenes:
            if scene in owner:
                raise ValueError(
                    f"scene leakage: {scene!r} occurs in {owner[scene]!r} and {split!r}"
                )
            owner[scene] = split
