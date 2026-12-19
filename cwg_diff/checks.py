"""Read-only preflight checks. No optimizer, model forward or reverse sampling."""

from pathlib import Path

import torch

from . import core, evaluation, support
from .data.scene_manifest import read_manifest, validate_disjoint_manifests
from .quality_filter import reference_snr_decision


def check_train(cfg):
    train, val = cfg["data"], cfg["validation"]
    if train["format"] == "canonical_c3":
        image = support.load_c3(train["path"])
        print(f"OK: {train['path']} | {tuple(image.shape)} | training updates={cfg['training']['steps']}")
        return
    validate_disjoint_manifests({
        "train": read_manifest(train["manifest"]),
        "validation": read_manifest(val["manifest"]),
    })
    info = core._conditioning_config(cfg, core._target_representation_config(cfg))
    assert info["encoding_version"] == core.SCALE_SHAPE_CONDITION_VERSION
    scenes = support._real_scenes(train)
    validation = support._real_patch_dataset({
        **train, **val, "root": train["root"],
    }, val["seed"])
    for scene in scenes:
        c3, _ = scene.read_c3(0, 0, train["patch_size"], train["patch_size"])
        assert c3.shape[-2:] == (3, 3)
    for i in range(len(validation)):
        if not bool(validation[i]["valid_mask"].all()):
            raise ValueError(f"Invalid validation patch {i}")
    print(f"OK: {len(scenes)} training scenes, {len(validation)} validation patches, "
          f"{len(info['modes'])} modes, {cfg['training']['steps']} updates configured.")


def check_test(cfg):
    common = cfg["common"]
    state = torch.load(common["checkpoint"], map_location="cpu", weights_only=True)
    model = core._build_diffusion(state["model_config"], state["diffusion_config"])
    model.model.load_state_dict(state["model"], strict=True)
    core._target_standardizer_from_state(state["standardizer"])
    stats = core._condition_standardizer_from_state(
        state["condition_standardizer"], state["conditioning"]
    )
    support._validated_metric_protocol(common, state)
    modes = [entry["mode"] for entry in cfg["experiments"]]
    for mode in modes:
        core._condition_standardizer_for_mode(stats, mode)
    if "input_c3" in common:
        image, _ = support._reference_from_config(common)
        print(f"OK: {common['checkpoint']} | {common['input_c3']} | {tuple(image.shape)} | {modes[0]}")
        return
    measured = common["observation_source"] == "measured_gcov"
    if not measured:
        ds = support._real_patch_dataset(common["input"], common.get("patch_selection_seed", 0))
    count = 0
    for i in cfg["patch_indices"]:
        if measured:
            pair = evaluation.read_pair({**common, "patch_index": i})
            if pair["reference"].shape[-2:] != (3, 3):
                raise ValueError(f"Invalid reference at {i}")
        else:
            sample = ds[i]
            quality = cfg.get("quality_filter", {})
            if quality.get("enabled") and not reference_snr_decision(
                {**sample, "patch_index": i}, modes=quality["modes"],
                noise_power=common["noise_power"], threshold_db=quality["threshold_db"]
            )["included"]:
                continue
        for mode in modes:
            if measured:
                m = core.preset_operator(mode).shape[0]
                assert pair["observations"][mode].shape[-2:] == (m, m)
            elif "observation_y_dir" in common:
                tag = mode.lower().replace("-", "_").replace("/", "_")
                folder = common["observation_y_dir"].format(mode_tag=tag, mode=mode)
                path = Path(folder) / f"patch_{i:04d}.pt"
                if not path.is_file():
                    raise FileNotFoundError(path)
        count += 1
    if not count:
        raise ValueError("No valid patches in this selection")
    print(f"OK: {common['checkpoint']} | {cfg['dataset_name']} | "
          f"{count} patches x {len(modes)} modes | {common['num_samples']} trajectories")
