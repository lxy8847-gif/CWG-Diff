"""End-to-end CLI test with tiny, synthetic MLC scenes and no external data."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def scene(folder, seed):
    folder.mkdir()
    ann = ["mlc_pwr.set_rows = 16", "mlc_pwr.set_cols = 16",
           "Number of Range Looks in MLC = 2", "Number of Azimuth Looks in MLC = 2"]
    rng = np.random.default_rng(seed)
    for tag in ("HHHH", "HVHV", "VVVV", "HHHV", "HHVV", "HVVV"):
        if tag in ("HHHH", "HVHV", "VVVV"):
            raw = rng.uniform(1, 2, (16, 16)).astype("<f4")
        else:
            raw = ((rng.normal(size=(16, 16)) + 1j*rng.normal(size=(16, 16))) * .03).astype("<c8")
        raw.tofile(folder / tag)
        ann.append(f"mlc{tag} = {tag}")
    (folder / "scene.ann").write_text("\n".join(ann))
    manifest = folder.with_suffix(".txt")
    manifest.write_text(folder.name + "\n")
    return str(manifest)


def test_cli_roundtrip(tmp_path):
    def invoke(name, cfg, *extra):
        path = tmp_path / (name + ".yaml")
        path.write_text(yaml.safe_dump(cfg))
        subprocess.run(
            [sys.executable, str(ROOT / (name + ".py")), "--config", str(path),
             "--data-root", str(tmp_path), "--device", "cpu", *extra],
            cwd=tmp_path, check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""},
        )

    cfg = yaml.safe_load((ROOT / "configs/train.yaml").read_text())
    train = scene(tmp_path / "fit", 1)
    val = scene(tmp_path / "val", 2)
    test = scene(tmp_path / "eval", 3)
    cfg["data"].update(manifest=train, patch_size=8, stride=8)
    cfg["validation"].pop("patch_list")
    cfg["validation"].update(manifest=val, patch_size=8, stride=8, interval=1)
    cfg["conditioning"]["statistics_manifest"] = train
    cfg["training"].update(steps=1, batch_size=2, mixed_precision=False)
    cfg["diffusion"]["timesteps"] = 2
    cfg["model"]["base_channels"] = 8
    weight = tmp_path / "best.pt"
    cfg["checkpoint"] = str(weight)
    invoke("train", cfg)
    state = torch.load(weight, map_location="cpu", weights_only=True)
    assert state["training"]["steps"] == 1
    assert state["conditioning"]["encoding_version"].endswith("raw_projector")
    cfg = yaml.safe_load((ROOT / "configs/test.yaml").read_text())
    cfg["common"]["input"].pop("patch_list")
    cfg["common"]["input"].update(manifest=test, patch_size=8, stride=8)
    out = tmp_path / "results"
    invoke("test", cfg, "--weights", str(weight), "--limit", "1",
           "--samples", "2", "--output", str(out))
    res = json.loads((out / "summary.json").read_text())
    assert len(res["experiments"]) == 6
    assert all(np.isfinite(row["metrics"]["NMSE"]) for row in res["experiments"])
    for ext in ("md", "csv"):
        assert (out / ("summary." + ext)).is_file()



def test_bundled_inputs(monkeypatch):
    """A clean checkout uses one training image and the bundled network."""
    from cwg_diff import cli, checks
    from cwg_diff.data.c3_dataset import load_c3

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", ["train.py"])
    args = cli.options("train")
    cfg = yaml.safe_load(Path("configs/train.yaml").read_text())
    cli.train_config(cfg, args, Path("datasets"))
    assert cfg["training"]["steps"] == 1
    assert cfg["data"]["source_split"] == "uavsar_train"
    assert not cfg["validation"]["enabled"]
    assert "statistics_manifest" not in cfg["conditioning"]
    assert cfg["checkpoint"].startswith("outputs/demo/")
    image = load_c3(cfg["data"]["path"])
    assert image.shape == (1, 64, 64, 3, 3)
    assert torch.linalg.eigvalsh(image).amin() > 0

    monkeypatch.setattr(sys, "argv", ["test.py"])
    args = cli.options("test")
    cfg = yaml.safe_load(Path("configs/test.yaml").read_text())
    cli.test_config(cfg, args, Path("datasets"), {})
    assert Path(cfg["common"]["input_c3"]).as_posix() == "datasets/sample.tif"
    assert cfg["common"]["num_samples"] == 1
    assert [e["mode"] for e in cfg["experiments"]] == ["CP-RH"]
    checks.check_test(cfg)
