"""Train YOLO11n and FDP-Det on the ten-class FLIR split."""

import argparse
from pathlib import Path

import yaml

from fdpdet import DEFAULT_TEXT, MODELS, ROOT, VARIANTS, modules_for, runtime_seed
from fdpdet.assets import public_asset, read_text_bank
from fdpdet.cli import add_data_args, data_path, device, positive


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", choices=(*MODELS, "both", "all"), default="fdp-det", help="Architecture")
    parser.add_argument("--seed", type=int, nargs="+", default=[42], help="One or more nonnegative integers, in run order")
    parser.add_argument("--device", type=device, default="0", help="CUDA index or cpu")
    parser.add_argument("--project", type=Path, default=Path("runs"), help="Output root")
    parser.add_argument("--text", type=Path, default=DEFAULT_TEXT, help="Generated class vectors")
    parser.add_argument("--pretrained", type=Path, help="Local COCO yolo11n.pt, downloaded on demand by default")
    parser.add_argument("--epochs", type=positive, help="Training epochs")
    parser.add_argument("--imgsz", type=positive, help="Training image size")
    add_data_args(parser)
    args = parser.parse_args()
    if any(value < 0 for value in args.seed):
        parser.error("--seed requires nonnegative integers")
    if len({runtime_seed(value) for value in args.seed}) != len(args.seed):
        parser.error("Supply distinct seeds with different runtime values.")
    if args.workers is not None and args.workers < 0:
        parser.error("--workers must be nonnegative")
    return args


def main():
    args = parse_args()
    variants = {"both": ("yolo11n", "fdp-det"), "all": tuple(VARIANTS)}.get(args.model, (args.model,))
    jobs = [(variant, seed) for seed in args.seed for variant in variants]
    for variant, seed in jobs:
        folder = args.project / variant / f"seed-{seed}"
        if folder.exists():
            raise FileExistsError(f"Run already exists at {folder}. Choose a new --project.")

    recipe = yaml.safe_load((ROOT / "configs/train.yaml").read_text(encoding="utf-8"))
    for key in ("epochs", "imgsz", "batch", "workers"):
        if getattr(args, key) is not None:
            recipe[key] = getattr(args, key)
    data = data_path(args.data)
    text = read_text_bank(args.text) if any("pcd" in modules_for(v) for v in variants) else None
    weights = public_asset("yolo11n.pt", args.pretrained)

    from fdpdet.training import FLIRTrainer

    for variant, seed in jobs:
        print(f"Training {variant} with seed {seed}", flush=True)
        trainer = FLIRTrainer(
            variant, text if "pcd" in modules_for(variant) else None,
            overrides={
                **recipe,
                "model": str(weights),
                "data": data,
                "device": args.device,
                "project": str((args.project / variant).resolve()),
                "name": f"seed-{seed}",
                "seed": seed,
            },
        )
        trainer.train()
        print(f"Best checkpoint: {trainer.best}", flush=True)
        del trainer


if __name__ == "__main__":
    main()
