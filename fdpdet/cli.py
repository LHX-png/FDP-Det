"""Shared command-line checks for local training and inference."""

import argparse
from pathlib import Path

import yaml

from fdpdet import CLASSES, DEFAULT_DATA, validate_seed


def device(value):
    if value == "cpu" or value.isdecimal():
        return value
    raise argparse.ArgumentTypeError("Choose cpu or one CUDA device index.")


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def data_path(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python prepare_data.py --help for setup.")
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    names = config["names"]
    if isinstance(names, dict):
        names = [v for _, v in sorted((int(i), name) for i, name in names.items())]
    if list(names) != list(CLASSES) or config.get("channels", 3) != 3:
        raise ValueError("Expected the FLIR classes and channels from prepare_data.py.")
    return str(path.resolve())


def add_data_args(parser: argparse.ArgumentParser):
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="FLIR dataset YAML")
    parser.add_argument("--workers", type=int, help="Number of worker processes")
    parser.add_argument("--batch", type=positive, help="Mini-batch size")


def checkpoint_args(description, *, validation=False):
    parser = argparse.ArgumentParser(description=description)
    from fdpdet.evidence import bundle_args

    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--weights", type=Path, help="Trusted checkpoint from train.py")
    choice.add_argument("--export", metavar="RUN", help="Run name from Weights/index.csv, e.g. subset_fdp")
    bundle_args(parser, weights=True)
    parser.add_argument("--imgsz", type=positive, default=640)
    parser.add_argument("--device", type=device, default="0", help="CUDA index or cpu")
    parser.add_argument("--project", type=Path, default=Path("runs"))
    if validation:
        add_data_args(parser)
        parser.set_defaults(workers=8, batch=16)
    else:
        parser.add_argument("--source", type=Path, required=True, help="Image or directory of images")
        parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    if args.weights is not None and not args.weights.is_file():
        parser.error(f"Missing checkpoint: {args.weights}")
    if validation and args.workers < 0:
        parser.error("--workers must be nonnegative")
    if not validation:
        if not args.source.exists():
            parser.error(f"Missing input: {args.source}")
        if not 0 <= args.conf <= 1:
            parser.error("--conf must be in [0, 1]")
    return args


def load_detector(path: Path):
    from ultralytics import YOLO

    detector = YOLO(str(path.resolve()), task="detect")
    if detector.names != dict(enumerate(CLASSES)):
        raise ValueError("The checkpoint does not use the FLIR class order.")
    settings = detector.ckpt.get("train_args") or {}
    return detector, validate_seed(settings.get("seed", 42))


def selected_detector(args):
    """Support both new training checkpoints and tensor-only FLIR exports."""
    if not args.export:
        return load_detector(args.weights)

    from ultralytics import YOLO
    from ultralytics.utils import DEFAULT_CFG_DICT

    from fdpdet.checkpoints import EXPORTS, load_export

    if args.export not in EXPORTS:
        raise ValueError(f"Unknown --export. Choose one of {tuple(EXPORTS)}.")
    model = load_export(args.export, args.records, args.weights_dir)
    model.args = {**DEFAULT_CFG_DICT, "task": "detect", "seed": 42}
    detector = YOLO("yolo11n.yaml", task="detect", verbose=False)
    detector.model = model
    detector.overrides = {"task": "detect", "model": str(args.weights_dir / f"{args.export}.pt")}
    return detector, 42
