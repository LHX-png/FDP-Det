"""Evaluate a locally trained detector on the FLIR validation split in FP32."""

from fdpdet import runtime_seed
from fdpdet.cli import checkpoint_args, data_path, selected_detector


def main():
    args = checkpoint_args(__doc__, validation=True)
    data = data_path(args.data)
    detector, seed = selected_detector(args)
    result = detector.val(
        data=data, split="val", seed=runtime_seed(seed), deterministic=True, half=False,
        device=args.device, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
        project=str(args.project.resolve()), name="val",
    )
    print(f"mAP50 {100 * result.box.map50:.3f}% | mAP50-95 {100 * result.box.map:.3f}%")


if __name__ == "__main__":
    main()
