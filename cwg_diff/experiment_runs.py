"""Timestamped experiment-run paths and stable-latest publication."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from cwg_diff.checkpointing import SHANGHAI_TIME_ZONE


@dataclass(frozen=True)
class ExperimentRunPaths:
    """Filesystem paths belonging to one experiment-suite invocation."""

    run_id: str
    started_at: datetime
    output_root: Path
    directory: Path
    stable_summary: Path

    @property
    def archived_summary(self) -> Path:
        return self.directory / self.stable_summary.name

    @property
    def latest_link(self) -> Path:
        return self.output_root / "latest"


def create_experiment_run(
    output_root: str | Path,
    stable_summary: str | Path,
    started_at: datetime | None = None,
) -> ExperimentRunPaths:
    """Allocate one Shanghai-time timestamped experiment directory."""
    root = Path(output_root)
    summary = Path(stable_summary)
    if started_at is None:
        started_at = datetime.now(SHANGHAI_TIME_ZONE)
    elif started_at.tzinfo is None or started_at.utcoffset() is None:
        raise ValueError("started_at must be timezone-aware")
    started_at = started_at.astimezone(SHANGHAI_TIME_ZONE)
    base_run_id = started_at.strftime("%Y%m%d_%H%M%S")
    for collision_index in range(10_000):
        suffix = "" if collision_index == 0 else f"_{collision_index:02d}"
        run_id = f"{base_run_id}{suffix}"
        directory = root / "runs" / run_id
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return ExperimentRunPaths(run_id, started_at, root, directory, summary)
    raise RuntimeError(f"could not allocate a run directory under {root / 'runs'}")


def _atomic_copy(source: Path, destination: Path, run_id: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{run_id}.tmp")
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def publish_latest_experiment(run: ExperimentRunPaths) -> None:
    """Publish reports and latest symlink only after a run completes."""
    archived_reports = (
        run.archived_summary,
        run.archived_summary.with_suffix(".csv"),
        run.archived_summary.with_suffix(".md"),
    )
    stable_reports = (
        run.stable_summary,
        run.stable_summary.with_suffix(".csv"),
        run.stable_summary.with_suffix(".md"),
    )
    for archived, stable in zip(archived_reports, stable_reports, strict=True):
        _atomic_copy(archived, stable, run.run_id)

    latest = run.latest_link
    latest.parent.mkdir(parents=True, exist_ok=True)
    temporary = latest.with_name(f".{latest.name}.{run.run_id}.tmp")
    relative_target = os.path.relpath(run.directory, latest.parent)
    try:
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(relative_target, target_is_directory=True)
        os.replace(temporary, latest)
    finally:
        temporary.unlink(missing_ok=True)
