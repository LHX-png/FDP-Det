"""Check the five exported detectors or evaluate the common FLIR validation split."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdpdet.cli import data_path, device
from fdpdet.evidence import bundle_args, require, save


def main():
    import torch
    from ultralytics.models.yolo.detect.val import DetectionValidator

    from fdpdet.checkpoints import EXPORTS, index, load_export

    parser = argparse.ArgumentParser(description=__doc__)
    bundle_args(parser, weights=True)
    parser.add_argument("--run", choices=(*EXPORTS, "all"), default="all")
    parser.add_argument("--device", type=device, default="cpu")
    parser.add_argument("--out", type=Path, default=Path("runs/reevaluation"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--data", type=Path, help="FLIR YAML from prepare_data.py")
    mode.add_argument("--check", action="store_true", help="Run a synthetic forward pass without images")
    args = parser.parse_args()
    table = index(args.records)
    torch.set_num_threads(3)
    for key in EXPORTS if args.run == "all" else [args.run]:
        model = load_export(key, args.records, args.weights_dir)
        if args.check:
            with torch.inference_mode():
                pred = model(torch.zeros(1, 3, 544, 672))[0]
            require(tuple(pred.shape) == (1, 14, 7497) and torch.isfinite(pred).all(), key)
            print(key, "PASS | file, state tensors, strict load and FP32 forward", flush=True)
            continue
        validator = DetectionValidator(args=dict(
            data=data_path(args.data), task="detect", mode="val", split="val", seed=42,
            imgsz=640, batch=16, rect=True, half=False, conf=0.001, iou=0.70, max_det=300,
            device=args.device, workers=0, verbose=False, plots=False, save_json=False,
            project=str(args.out.resolve()), name=key,
        ))
        validator(model=model)
        require(validator.seen == 1135, "Expected all 1,135 validation frames.")
        result = dict(run=key, device=args.device, images=validator.seen,
                      mAP50_percent=100 * float(validator.metrics.box.map50),
                      mAP50_95_percent=100 * float(validator.metrics.box.map))
        for field in ("mAP50_percent", "mAP50_95_percent"):
            result[field + "_change_pp"] = result[field] - float(table[key][field])
        save(validator.save_dir / "metrics.json", result)
        print(result, flush=True)


if __name__ == "__main__":
    main()
