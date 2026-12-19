"""Training-run checkpoint paths and stable-latest publication."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


SHANGHAI_TIME_ZONE = ZoneInfo("Asia/Shanghai")


@dataclass(frozen=True)
class TrainingRunPaths:
    """Filesystem paths belonging to one training invocation."""

    run_id: str
    started_at: datetime
    directory: Path
    latest_checkpoint: Path

    @property
    def final_checkpoint(self) -> Path:
        return self.directory / "final.pt"

    @property
    def best_checkpoint(self) -> Path:
        return self.directory / "best.pt"

    def periodic_checkpoint(self, step: int) -> Path:
        if step < 1:
            raise ValueError("checkpoint step must be positive")
        return self.directory / f"step_{step:06d}.pt"


def create_training_run(
    latest_checkpoint: str | Path,
    started_at: datetime | None = None,
) -> TrainingRunPaths:
    """Allocate a unique timestamped archive directory for one training run."""
    latest = Path(latest_checkpoint)
    if started_at is None:
        started_at = datetime.now(SHANGHAI_TIME_ZONE)
    elif started_at.tzinfo is None or started_at.utcoffset() is None:
        raise ValueError("started_at must be timezone-aware")
    started_at = started_at.astimezone(SHANGHAI_TIME_ZONE)

    base_run_id = started_at.strftime("%Y%m%d_%H%M%S")
    run_root = latest.parent / "runs" / latest.stem
    run_root.mkdir(parents=True, exist_ok=True)
    for collision_index in range(10_000):
        suffix = "" if collision_index == 0 else f"_{collision_index:02d}"
        run_id = f"{base_run_id}{suffix}"
        directory = run_root / run_id
        try:
            directory.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return TrainingRunPaths(run_id, started_at, directory, latest)
    raise RuntimeError(f"could not allocate a run directory under {run_root}")


def publish_latest_checkpoint(
    run: TrainingRunPaths, archived_checkpoint: str | Path
) -> None:
    """Atomically publish an archived checkpoint as the stable latest model."""
    archived = Path(archived_checkpoint)
    latest = run.latest_checkpoint
    latest.parent.mkdir(parents=True, exist_ok=True)
    temporary = latest.with_name(f".{latest.name}.{run.run_id}.tmp")
    try:
        shutil.copyfile(archived, temporary)
        os.replace(temporary, latest)
    finally:
        temporary.unlink(missing_ok=True)
