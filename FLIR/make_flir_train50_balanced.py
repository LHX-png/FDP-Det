"""Read-only source sampling: temporal pairs + label-distribution balancing.

Copies train 50% and val 100% to a NEW directory. Never imports Ultralytics,
never creates source caches, never edits source YAML/labels/images.
Dependencies: numpy, PyYAML (normally present in the training environment).
"""
import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def scan(root, split, nc):
    base = root / "images" / split
    images = sorted((p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in EXT),
                    key=lambda p: p.relative_to(base).as_posix())
    if not images:
        raise FileNotFoundError(f"No images: {base}")
    records, vectors, seen = [], [], set()
    for p in images:
        rel = p.relative_to(base)
        label = root / "labels" / split / rel.with_suffix(".txt")
        key = str(rel.with_suffix(".txt")).lower()
        if key in seen:
            raise ValueError(f"Multiple images share a label: {rel}")
        seen.add(key)
        if not label.is_file():
            raise FileNotFoundError(f"Missing label (empty files ARE allowed): {label}")
        # Per-class image presence, box count, and class-specific size bins.
        v = np.zeros(nc * 5 + 1, dtype=np.float64)
        lines = label.read_text(encoding="utf-8-sig").splitlines()
        for line_no, line in enumerate(lines, 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f"Expected YOLO detection label: {label}:{line_no}")
            cid, x, y, w, h = map(float, fields)
            if not np.isfinite([cid, x, y, w, h]).all() or not cid.is_integer():
                raise ValueError(f"Invalid label: {label}:{line_no}")
            c = int(cid)
            if not (0 <= c < nc and 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError(f"Out-of-range label: {label}:{line_no}")
            v[c] = 1
            v[nc + c] += 1
            # Area is measured relative to the frame.
            b = 0 if w*h < 0.01 else (1 if w*h < 0.10 else 2)
            v[2*nc + 3*c + b] += 1
        v[-1] = int(v[nc:2*nc].sum() == 0)
        match = re.match(r"^(.*?)[_-]frame[_-]?(\d+)", p.stem, re.I)
        if match:
            group = rel.parent.as_posix() + "/" + match.group(1)
            frame = int(match.group(2))
        else:
            group = "UNPARSED/" + rel.parent.as_posix()
            frame = None
        records.append((p, label, rel, group, frame))
        vectors.append(v)
    return records, np.stack(vectors)


def choose(records, features, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[row[3]].append(i)
    chosen, pairs, leftovers = set(), [], []
    for group in sorted(groups):
        ids = groups[group]
        if group.startswith("UNPARSED/"):
            rng.shuffle(ids)  # No unsupported temporal assumption.
        else:
            ids.sort(key=lambda i: (records[i][4], records[i][2].as_posix()))
        for j in range(0, len(ids)-1, 2):
            pair = (ids[j], ids[j+1])
            pairs.append(pair)
            chosen.add(rng.choice(pair))
        if len(ids) % 2:
            leftovers.append(ids[-1])
    required = (len(records) + 1) // 2
    chosen.update(rng.sample(leftovers, required-len(chosen)))
    target = features.sum(axis=0) * (required / len(records))
    denominator = np.maximum(target, 1.0)
    current = features[sorted(chosen)].sum(axis=0)

    def score(value):
        return float(np.square((value-target)/denominator).sum())

    initial = score(current)
    # Exchanges within pairs preserve source quotas and temporal spread.
    # Odd-source leftovers may exchange across sources; each stays floor/ceil 50%.
    for _ in range(8):
        proposals = list(pairs)
        a = [i for i in leftovers if i in chosen]
        b = [i for i in leftovers if i not in chosen]
        rng.shuffle(a)
        rng.shuffle(b)
        proposals.extend(zip(a, b))
        rng.shuffle(proposals)
        improved = False
        for left, right in proposals:
            old, new = (left, right) if left in chosen else (right, left)
            candidate = current + features[new] - features[old]
            if score(candidate) + 1e-12 < score(current):
                chosen.remove(old)
                chosen.add(new)
                current = candidate
                improved = True
        if not improved:
            break
    return sorted(chosen), groups, initial, score(current)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--data", required=True, help="Existing dataset YAML, read names only")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pause-ms", type=float, default=0, help="Pause per copied image to reduce disk contention")
    args = p.parse_args()
    root, out = Path(args.root).resolve(), Path(args.output).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if out == root or root in out.parents or out in root.parents:
        raise ValueError("Source and output must be separate directory trees")
    if out.exists():
        raise FileExistsError(f"Output exists; refusing to overwrite: {out}")
    cfg = yaml.safe_load(Path(args.data).read_text(encoding="utf-8-sig"))
    names = cfg["names"]
    if isinstance(names, dict):
        names = {int(k): v for k, v in names.items()}
        if sorted(names) != list(range(len(names))):
            raise ValueError("Class IDs must be consecutive from zero")
    elif not isinstance(names, list):
        raise ValueError("names must be a list or dictionary")
    nc = len(names)
    if not nc:
        raise ValueError("Empty class names")
    train, features = scan(root, "train", nc)
    val, _ = scan(root, "val", nc)
    if args.seed < 0 or nc != 10:
        raise ValueError("Expected ten classes and a nonnegative sampling seed.")
    train_groups = {r[3] for r in train}
    val_groups = {r[3] for r in val}
    if (len(train), len(val), len(train_groups), len(val_groups)) != (10678, 1135, 133, 17):
        raise ValueError("Expected the full FLIR frame and video counts.")
    if train_groups & val_groups or any(r[4] is None for r in train + val):
        raise ValueError("Unexpected overlapping videos or unrecognized frame names.")
    ids, groups, initial, final = choose(train, features, args.seed)
    selected = set(ids)
    print(f"TRAIN: {len(train)} -> {len(ids)}; VAL: {len(val)} -> {len(val)}", flush=True)
    unparsed = sum(r[4] is None for r in train)
    total_bytes = sum(p.stat().st_size + l.stat().st_size
                      for p,l,*_ in [train[i] for i in ids] + val)
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out.parent).free < total_bytes + 512*1024*1024:
        raise OSError("Not enough free disk space for independent copies")
    out.mkdir(exist_ok=False)
    marker = out / "INCOMPLETE.txt"
    marker.write_text("Copy in progress. Do not train on this folder until SUCCESS.\n", encoding="utf-8")
    for split, rows in (("train", [train[i] for i in ids]), ("val", val)):
        for count, (image, label, rel, _, _) in enumerate(rows, 1):
            dest_image = out / "images" / split / rel
            dest_label = out / "labels" / split / rel.with_suffix(".txt")
            dest_image.parent.mkdir(parents=True, exist_ok=True)
            dest_label.parent.mkdir(parents=True, exist_ok=True)
            # Keep a separate working copy of the source files.
            shutil.copy2(image, dest_image)
            shutil.copy2(label, dest_label)
            if args.pause_ms > 0:
                time.sleep(args.pause_ms/1000)
            if count % 250 == 0 or count == len(rows):
                print(f"COPY {split}: {count}/{len(rows)}", flush=True)
    write_csv(out / "selection.csv", ["split", "relative_path", "video_group", "frame"],
              [(s, r[2].as_posix(), r[3], r[4]) for s, rows in
               (("train", [train[i] for i in ids]), ("val", val)) for r in rows])
    write_csv(out / "video_distribution.csv", ["group", "original_images", "selected_images"],
              [(g, len(v), sum(i in selected for i in v)) for g,v in sorted(groups.items())])
    full, sub = features.sum(axis=0), features[ids].sum(axis=0)
    labels = ([f"class_{c}_{names[c]}_images" for c in range(nc)] +
              [f"class_{c}_{names[c]}_boxes" for c in range(nc)] +
              [f"class_{c}_{names[c]}_relative_area_{b}" for c in range(nc)
               for b in ("lt_1pct", "1_to_10pct", "ge_10pct")] + ["background_images"])
    write_csv(out / "distribution.csv", ["metric", "original", "selected", "retained_fraction"],
              [(name, int(f), int(s), float(s/f) if f else "") for name,f,s in zip(labels, full, sub)])
    missing = [str(names[c]) for c in range(nc) if full[c] > 0 and sub[c] == 0]
    for c in range(nc):
        print(f"CLASS {c} {names[c]}: images {int(sub[c])}/{int(full[c])}, boxes {int(sub[nc+c])}/{int(full[nc+c])}")
    if missing:
        print("WARNING: classes absent from training subset: " + ", ".join(missing))
    new_cfg = {"train": "images/train", "val": "images/val", "nc": nc, "names": names}
    (out / "flir.yaml").write_text(yaml.safe_dump(new_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    report = {"status": "COMPLETE", "seed": args.seed,
              "train_original": len(train), "train_selected": len(ids), "val_selected": len(val),
              "unparsed_training_filenames": unparsed, "missing_train_classes": missing,
              "balance_score_before": initial, "balance_score_after": final,
              "size_bins": "normalized box area <1%, 1% to <10%, >=10%",
              "selection_sha256": hashlib.sha256((out/"selection.csv").read_bytes()).hexdigest()}
    (out / "sampling_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    marker.unlink()
    print(f"SUCCESS: {out / 'flir.yaml'}")


if __name__ == "__main__":
    main()
