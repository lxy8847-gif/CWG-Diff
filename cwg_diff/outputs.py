"""Stable on-disk representation of reconstruction ensembles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from torch import Tensor

from .inference.sampler import ReconstructionEnsemble


def _json_safe(value: Any) -> Any:
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, Tensor):
        array = value.detach().cpu().numpy()
        if np.iscomplexobj(array):
            return {
                "real": array.real.tolist(),
                "imag": array.imag.tolist(),
            }
        return array.tolist()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def save_ensemble(
    output_directory: str | Path,
    ensemble: ReconstructionEnsemble,
    observation_y: Tensor,
    metadata: dict[str, Any],
) -> None:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    np.save(output_directory / "samples_c3.npy", ensemble.samples.detach().cpu().numpy())
    np.save(output_directory / "mean_c3.npy", ensemble.mean.detach().cpu().numpy())
    np.save(output_directory / "variance_c3.npy", ensemble.variance.detach().cpu().numpy())
    np.save(output_directory / "observation_y.npy", observation_y.detach().cpu().numpy())
    complete_metadata = {"distribution": ensemble.distribution_label, **metadata}
    (output_directory / "metadata.json").write_text(
        json.dumps(_json_safe(complete_metadata), indent=2, sort_keys=True),
        encoding="utf-8",
    )
