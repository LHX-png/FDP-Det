"""Check the FLIR frame manifest, video quotas and all 51 label summaries."""

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdpdet import CLASSES, ROOT
from fdpdet.evidence import require, rows
from prepare_data import read_split
from make_flir_train50_balanced import choose, scan

HERE = Path(__file__).resolve().parent


def video_frame(name):
    match = re.fullmatch(r"(video-[a-zA-Z0-9]+)-frame-(\d+)-[a-zA-Z0-9]+\.jpg", name)
    require(match is not None, f"Unknown video frame {name}")
    return "./" + match[1], int(match[2])


def verify(selection, pool=None):
    items = rows(selection)
    picked = set()
    groups = {"train": Counter(), "val": Counter()}
    for item in items:
        split, name = item["split"], item["relative_path"]
        group, frame = video_frame(name)
        require(split in groups and name not in picked, f"Unexpected split or duplicate frame {name}")
        require(group == item["video_group"] and frame == int(item["frame"]), f"Frame mismatch {name}")
        picked.add(name)
        groups[split][group] += 1
    require(not set(groups["train"]) & set(groups["val"]), "Video overlap.")
    for part, count, videos in (("train", 5339, 133), ("val", 1135, 17)):
        selected = [r["relative_path"] for r in items if r["split"] == part]
        require(len(selected) == count and len(groups[part]) == videos, f"Unexpected {part} counts.")
        require(sorted(selected) == sorted(read_split(part)), f"{part} membership differs.")

    complete = defaultdict(list)
    for name in read_split("train", 100):
        key, frame = video_frame(name)
        complete[key].append((frame, name))
    quotas = rows(HERE / "video_distribution.csv")
    require(len(complete) == len(quotas) == 133 and sum(map(len, complete.values())) == 10678, "Training pool mismatch.")
    require({r["group"] for r in quotas} == set(complete) == set(groups["train"]), "Video manifest mismatch.")
    for row in quotas:
        key = row["group"]
        names = [name for _, name in sorted(complete[key])]
        n, k = len(names), groups["train"][key]
        require(n == int(row["original_images"]) and k == int(row["selected_images"]) and abs(2*k - n) <= 1,
                f"Video quota differs for {key}.")
        for first, second in zip(names[::2], names[1::2]):
            require((first in picked) != (second in picked), f"Expected one image per pair for {key}.")

    stats = rows(HERE / "distribution.csv")
    require(len(stats) == 51 and len({r["metric"] for r in stats}) == 51, "Expected 51 unique statistics.")
    for row in stats:
        n, k = int(row["original"]), int(row["selected"])
        require(0 <= k <= n, "Invalid retention count.")
        if n:
            require(abs(float(row["retained_fraction"]) - k / n) < 1e-12, "Retention fraction differs.")
    print("PASS | 5,339 / 10,678 training frames, 1,135 validation frames, 133 / 17 videos, zero overlap")
    print("Class | image retention | box retention")
    for i, label in enumerate(CLASSES):
        values = []
        for offset, field in ((0, "images"), (10, "boxes")):
            row = stats[offset + i]
            require(row["metric"] == f"class_{i}_{label}_{field}", "Class order mismatch.")
            values.append(f"{row['selected']}/{row['original']} ({float(row['retained_fraction']):.3%})")
        print(label, *values, sep=" | ")
    bins = rows(HERE / "area_bins.csv")
    require(len(bins) == 3, "Expected three area bins.")
    for i, row in enumerate(bins):
        n, k = [sum(int(r[key]) for r in stats[20+i:50:3]) for key in ("original", "selected")]
        require((n, k) == (int(row["original_boxes"]), int(row["selected_boxes"])), "Area-bin counts differ.")
        require(abs(100*k/n - float(row["retained_percent"])) < 1e-9, "Area-bin rate differs.")
        print(row["box_area_fraction"], f"{k}/{n} ({k/n:.3%})")

    if pool is not None:
        train, features = scan(pool, "train", 10)
        val, _ = scan(pool, "val", 10)
        require({r[2].name for r in train} == set(read_split("train", 100)), "Pool membership differs.")
        indices, _, before, after = choose(train, features, 42)
        expected = [(s, r[2].as_posix()) for s, frames in (("train", [train[i] for i in indices]), ("val", val))
                    for r in frames]
        require(expected == [(r["split"], r["relative_path"]) for r in items], "Ordered split differs.")
        for field, total in (("original", features.sum(0)), ("selected", features[indices].sum(0))):
            require(total.tolist() == [int(r[field]) for r in stats], f"Mismatch in {field} label totals.")
        print(f"PASS | exact ordered replay, 51 statistics, objective {before:.12f} to {after:.12f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Converted 100 percent dataset for an exact sampling replay.")
    parser.add_argument("--selection", type=Path, default=HERE / "selection.csv")
    args = parser.parse_args()
    verify(args.selection, args.root)
