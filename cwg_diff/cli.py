"""Command-line options for single-model training and evaluation."""

import argparse
import json
from pathlib import Path

import torch
import yaml

from . import evaluation, training


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def options(command):
    parser = argparse.ArgumentParser(description=f"CWG-Diff {command}")
    parser.add_argument("--config", type=Path, help="YAML file, relative to project root")
    parser.add_argument("--device", help="auto, cpu, cuda:0, ...")
    parser.add_argument("--data-root", type=Path, help="root of the external sensor datasets")
    parser.add_argument("--check", action="store_true", help="check inputs without running the model")
    datasets = ("uavsar",) if command == "train" else ("uavsar", "airsar", "nisar")
    parser.add_argument("--dataset", choices=datasets, help="run on a full dataset instead of the example")
    parser.add_argument("--image", type=Path, help="one C3 image (default: datasets/sample.tif)")
    if command == "train":
        parser.add_argument("--steps", type=positive, help="total optimizer updates")
        parser.add_argument("--resume", type=Path, help="full training checkpoint")
    else:
        parser.add_argument("--weights", type=Path, help="override weights/cwg_diff.pt")
        parser.add_argument("--mode", help="one configured mode, e.g. SP-HH or CP-RH")
        parser.add_argument("--limit", type=positive, help="first N candidate patches per mode")
        parser.add_argument("--samples", type=positive, help="number of trajectories per patch")
        parser.add_argument("--output", type=Path, help="directory for reports and predictions")
    args = parser.parse_args()
    full = args.dataset or args.config or args.data_root or getattr(args, "resume", None)
    if args.image and full:
        parser.error("--image is for single-image runs only")
    if not full:
        args.image = args.image or Path("datasets/sample.tif")
    args.dataset = args.dataset or "uavsar"
    return args


def train_config(cfg, args, root):
    opts = cfg["training"]
    if args.image:
        cfg["data"] = {
            "format": "canonical_c3",
            "path": str(args.image),
            "source_split": cfg["data"]["source_split"],
        }
        cfg["conditioning"].pop("statistics_manifest", None)
        cfg["validation"] = {"enabled": False}
        cfg["checkpoint"] = "outputs/demo/train/last.pt"
        opts.update(steps=1, batch_size=1, mixed_precision=False, log_every=1)
    else:
        cfg["data"]["root"] = str(root)
    if args.steps:
        opts["steps"] = args.steps
    if args.device:
        opts["device"] = args.device
    if args.resume:
        opts["resume_from"] = str(args.resume)
    return opts["device"]


def test_config(cfg, args, root, local):
    common = cfg["common"]
    if args.device:
        common["device"] = args.device
    if args.weights:
        common["checkpoint"] = str(args.weights)
    if args.image:
        args.mode = args.mode or "CP-RH"
        args.samples = args.samples or 1
        args.output = args.output or Path("outputs/demo/test")
        common.pop("input")
        common["input_c3"] = str(args.image)
    if args.samples:
        if args.samples > len(common["seeds"]):
            raise ValueError("--samples exceeds the seed list")
        common["seeds"] = common["seeds"][:args.samples]
        common["num_samples"] = args.samples
    if args.mode:
        cfg["experiments"] = [e for e in cfg["experiments"] if e["mode"] == args.mode.upper()]
        if not cfg["experiments"]:
            raise ValueError("Unknown mode for this dataset: " + args.mode)
    if args.image:
        return common["device"]
    if args.limit:
        cfg["patch_indices"] = cfg["patch_indices"][:args.limit]
    if args.output or args.mode or args.limit or args.samples or args.weights:
        path = args.output or Path(cfg["output_root"]) / "custom"
        cfg.update(output_root=str(path), summary=str(path / "summary.json"))
    if common["observation_source"] == "measured_gcov":
        common["pairs"] = local.get("nisar_pairs", str(root / "NISAR/pairs"))
    else:
        common["input"]["root"] = str(root)
        # Frozen observations are optional. With no cache, use the configured seeds.
        sensor = cfg["dataset_name"].lower()
        cache = local.get(sensor + "_cache")
        if cache:
            suffix = "{mode_tag}/test" if sensor == "uavsar" else "{mode_tag}"
            common["observation_y_dir"] = str(Path(cache) / suffix)
    return common["device"]


def main(command):
    args = options(command)
    default = "train" if command == "train" else (
        "test" if args.dataset == "uavsar" else args.dataset
    )
    path = args.config or Path("configs") / (default + ".yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    settings = Path("local.json")
    local = {}
    if not args.image and settings.exists() and not args.data_root:
        local = json.loads(settings.read_text(encoding="utf-8"))
    root = args.data_root or Path(local.get("data_root", "datasets"))
    try:
        if command == "train":
            device = train_config(cfg, args, root)
        else:
            device = test_config(cfg, args, root, local)
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"CWG-Diff | {command} | {path} | {device}", flush=True)
        if args.image:
            if device == "cpu":
                torch.set_num_threads(min(torch.get_num_threads(), 4))
            task = (f"training updates={cfg['training']['steps']}" if command == "train"
                    else f"{args.mode}, trajectories={args.samples}")
            print(f"Single image: {args.image} | {task} | for pipeline verification only", flush=True)
        if args.check:
            from .checks import check_train, check_test
            (check_train if command == "train" else check_test)(cfg)
            return
        if command == "train":
            result = training.train(cfg)
        elif args.image:
            run = {**cfg["common"], **cfg["experiments"][0], "output": str(args.output)}
            result = evaluation.reconstruct(run)
            print(f"Pauli comparison: {result / 'pauli_comparison.png'}")
        else:
            result = evaluation.evaluate(cfg)
        print(f"Saved: {result}")
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
