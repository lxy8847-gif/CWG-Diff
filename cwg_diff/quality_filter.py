"""Reference-only patch screening before inference, with a shared mode mask."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from cwg_diff.physics.observation import preset_operator


RULE_VERSION = "reference_patch_median_snr_v1"


def reference_snr_decision(sample, *, modes, noise_power, threshold_db):
    """Use raw reference C3, matching the original six-mode sensitivity rule."""
    valid = bool(torch.as_tensor(sample["valid_mask"]).all())
    c3 = torch.as_tensor(sample["c3"]).detach().cpu().numpy()
    if c3.ndim != 4 or c3.shape[-2:] != (3, 3) or not np.iscomplexobj(c3):
        raise ValueError("reference quality screening requires complex [H,W,3,3] C3")
    finite = bool(np.isfinite(c3).all())
    ratios = {}
    if valid and finite:
        for mode in modes:
            b = preset_operator(mode).cpu().numpy()
            signal = np.einsum("ai,...ij,aj->...", b, c3, b.conj(), optimize=True).real / len(b)
            ratio = float(np.median(signal)) / noise_power
            if not math.isfinite(ratio):
                raise ValueError("reference median SNR is non-finite")
            ratios[mode] = ratio
    failed_modes = [mode for mode, ratio in ratios.items() if ratio < 10 ** (threshold_db / 10)]
    reasons = []
    if not valid:
        reasons.append("invalid_reference_mask")
    if not finite:
        reasons.append("nonfinite_reference")
    if failed_modes:
        reasons.append("reference_median_snr_below_threshold")
    return {
        "index": int(sample["patch_index"]),
        "scene": str(sample["scene_id"]),
        "row": int(sample["row"]),
        "col": int(sample["col"]),
        "valid_mask_all": valid,
        "median_snr_linear": ratios or None,
        "minimum_median_snr_linear": min(ratios.values()) if ratios else None,
        "failed_modes": failed_modes,
        "included": not reasons,
        "reasons": reasons,
    }


class ReferenceSNRFilter:
    """Cache one decision per coordinate across all modes in a suite."""

    def __init__(self, config, report_path):
        self.settings = dict(config["quality_filter"])
        if self.settings.get("rule") != RULE_VERSION:
            raise ValueError("unsupported quality_filter.rule")
        self.modes = list(self.settings.get("modes", []))
        if not self.modes or len(set(self.modes)) != len(self.modes):
            raise ValueError("quality_filter.modes must explicitly list unique shared modes")
        for mode in self.modes:
            preset_operator(mode)
        self.threshold_db = float(self.settings["threshold_db"])
        if not math.isfinite(self.threshold_db) or not -100 <= self.threshold_db <= 100:
            raise ValueError("quality_filter.threshold_db must be finite and within [-100,100]")
        self.common = dict(config["common"])
        self.noise_power = float(self.common.get("noise_power", 0))
        if not math.isfinite(self.noise_power) or self.noise_power <= 0:
            raise ValueError("reference SNR screening requires positive common.noise_power")
        if "input" not in self.common:
            raise ValueError("reference SNR screening requires common.input with reference C3")
        self.indices = [int(i) for i in config["patch_indices"]]
        if not self.indices or len(set(self.indices)) != len(self.indices) or min(self.indices) < 0:
            raise ValueError("quality screening requires unique nonnegative patch_indices")
        # A shared decision assumes identical reference coordinates and noise.
        for experiment in config["experiments"]:
            merged = {**self.common, **experiment}
            for key in ("input", "patch_selection_seed", "noise_power"):
                if merged.get(key) != self.common.get(key):
                    raise ValueError(f"quality screening requires shared {key} across modes")
            if "B" in merged or "Rn" in merged or merged.get("mode") not in self.modes:
                raise ValueError("quality screening requires listed preset modes and scalar noise_power")
        from cwg_diff.support import _real_patch_dataset

        self.dataset = _real_patch_dataset(self.common["input"], int(self.common.get("patch_selection_seed", 0)))
        self.records = {}
        self.report_path = Path(report_path)
        self.save()

    @classmethod
    def from_config(cls, config, report_path):
        settings = config.get("quality_filter", {})
        if not isinstance(settings, dict) or not isinstance(settings.get("enabled", False), bool):
            raise ValueError("quality_filter must be a mapping with a boolean enabled flag")
        if not settings.get("enabled", False):
            return None
        return cls(config, report_path)

    def accept(self, index):
        if index not in self.indices:
            raise ValueError("patch index is outside the screening candidate list")
        if index not in self.records:
            sample = {**self.dataset[index], "patch_index": index}
            record = reference_snr_decision(
                sample, modes=self.modes, noise_power=self.noise_power, threshold_db=self.threshold_db
            )
            self.records[index] = record
            self.save()
            action = "KEEP" if record["included"] else "SKIP"
            print(
                f"[quality {action}] patch={index} scene={record['scene']} "
                f"min_snr_linear={record['minimum_median_snr_linear']} reasons={record['reasons']}",
                flush=True,
            )
        return self.records[index]["included"]

    def report(self):
        records = [self.records[i] for i in self.indices if i in self.records]
        included = [r["index"] for r in records if r["included"]]
        return {
            "rule_version": RULE_VERSION,
            "threshold_db": self.threshold_db,
            "noise_power": self.noise_power,
            "modes": self.modes,
            "threshold_selection": self.settings.get("threshold_selection", "unspecified"),
            "reference_input": self.common["input"],
            "patch_selection_seed": int(self.common.get("patch_selection_seed", 0)),
            "candidate_indices": self.indices,
            "total": len(self.indices),
            "checked_count": len(records),
            "included_count": len(included),
            "excluded_count": len(records) - len(included),
            "included_indices": included,
            "excluded_indices": [r["index"] for r in records if not r["included"]],
            "records": records,
        }

    def save(self):
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.report_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.report(), indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(self.report_path)
