"""Run thermal image detection and save annotated images and YOLO predictions."""

from fdpdet import runtime_seed
from fdpdet.cli import checkpoint_args, selected_detector


def main():
    args = checkpoint_args(__doc__)
    detector, seed = selected_detector(args)
    results = detector.predict(
        source=str(args.source.resolve()), device=args.device, imgsz=args.imgsz,
        seed=runtime_seed(seed), conf=args.conf, half=False, save=True, save_txt=True, save_conf=True,
        stream=True, project=str(args.project.resolve()), name="predict",
    )
    for result in results:
        print(f"{result.path}: {len(result.boxes)} detections")


if __name__ == "__main__":
    main()
