"""Build the FLIR thermal detection split from local ADAS v2 COCO annotations."""

import argparse
import csv
import json
import math
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import yaml

from fdpdet import CLASSES, DEFAULT_DATA, ROOT

SPLITS = ("train", "val")


def read_split(split: str, split_mode: int = 50) -> list[str]:
    if split not in SPLITS or split_mode not in (50, 100):
        raise ValueError("Choose train or val and a 50 or 100 percent split.")
    with (ROOT / "Datasets/FLIR/split.csv").open(encoding="utf-8-sig", newline="") as stream:
        names = [Path(row["image"]).name for row in csv.DictReader(stream)
                 if row["split"] == split and (split_mode == 100 or row["subset"] == "1")]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Missing or duplicate {split} entries.")
    if split_mode == 50 or split == "val":
        expected = (ROOT / "splits" / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        if sorted(names) != sorted(expected):
            raise ValueError(f"Split manifests disagree for {split}.")
    if any(Path(n).name != n or not n.endswith(".jpg") for n in names):
        raise ValueError(f"Invalid filename in {split} split.")
    return names


def box_to_yolo(box, width, height):
    """Clip a COCO box to the frame, then return normalized center and size."""
    x, y, w, h = map(float, box)
    if width <= 0 or height <= 0 or not all(map(math.isfinite, (x, y, w, h))):
        raise ValueError("Invalid image dimensions or box coordinates.")
    x1, x2 = max(x, 0), min(x + w, width)
    y1, y2 = max(y, 0), min(y + h, height)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
            (x2 - x1) / width, (y2 - y1) / height)


def collect(source: Path, split: str, split_mode: int = 50) -> list[tuple[Path, str]]:
    folder = source / f"images_thermal_{split}"
    with (folder / "coco.json").open(encoding="utf-8-sig") as stream:
        coco = json.load(stream)
    categories = {c["id"]: c["name"].strip() for c in coco["categories"]}
    missing = set(CLASSES) - set(categories.values())
    if missing:
        raise ValueError(f"Missing categories in {split}: {sorted(missing)}")
    frames = {Path(im["file_name"]).name: im for im in coco["images"]}
    if len(frames) != len(coco["images"]):
        raise ValueError(f"Duplicate COCO image names in {split}.")
    boxes = defaultdict(list)
    for obj in coco["annotations"]:
        boxes[obj["image_id"]].append(obj)

    records = []
    for name in read_split(split, split_mode):
        image = frames.get(name)
        if image is None:
            raise ValueError(f"Missing COCO record for {name} in {split}.")
        path = folder / "data" / name
        if not path.is_file():
            raise FileNotFoundError(path)
        lines = []
        for obj in boxes[image["id"]]:
            label = categories[obj["category_id"]]
            if label not in CLASSES:
                raise ValueError(f"Unexpected category {label!r} in {name}. Check your dataset version.")
            if obj.get("iscrowd", 0):
                continue
            values = box_to_yolo(obj["bbox"], image["width"], image["height"])
            if values is not None:
                coords = " ".join(f"{v:.8f}" for v in values)
                lines.append(f"{CLASSES.index(label)} {coords}\n")
        records.append((path, "".join(lines)))
    return records


def prepare(source: Path, output: Path, check_only: bool = False, split_mode: int = 50):
    if output.exists() and not check_only:
        raise FileExistsError(f"Choose a new output directory: {output}")
    records = {split: collect(source, split, split_mode) for split in SPLITS}
    for split, pairs in records.items():
        count = sum(labels.count("\n") for _, labels in pairs)
        print(f"{split}: {len(pairs):,} images, {count:,} boxes before duplicate removal")
    if check_only:
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "flir"
        for split, pairs in records.items():
            images = stage / "images" / split
            labels = stage / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for image, rows in pairs:
                shutil.copyfile(image, images / image.name)
                (labels / f"{image.stem}.txt").write_text(rows, encoding="utf-8", newline="\n")
        data = {"train": "images/train", "val": "images/val", "names": list(CLASSES)}
        (stage / "flir.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print(f"Dataset configuration: {output / 'flir.yaml'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory containing images_thermal_train and images_thermal_val")
    parser.add_argument("--split-mode", type=int, choices=(50, 100), default=50, help="Training pool percentage")
    parser.add_argument("--output", type=Path, help="New directory for the converted dataset")
    parser.add_argument("--check-only", action="store_true", help="Verify source records without copying files")
    options = parser.parse_args()
    default = DEFAULT_DATA.parent if options.split_mode == 50 else DEFAULT_DATA.parent.with_name("flir-full")
    prepare(options.source.resolve(), (options.output or default).resolve(), options.check_only, options.split_mode)
