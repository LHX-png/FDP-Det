"""Pooled AP on fixed, class-wise confidence rankings for 17 FLIR videos."""

from pathlib import Path
import struct
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdpdet import ROOT
from fdpdet.evidence import require, rows

VIDEOS = 17
ALL = (1 << VIDEOS) - 1
NAMES = ("mAP@50", "mAP@50:95")


def read_ranks(folder, pcd=False):
    videos = rows(folder / "videos.csv")
    require([int(v["video_index"]) for v in videos] == list(range(VIDEOS)), "Invalid video IDs.")
    frame_counts = Counter(r["video_group"] for r in rows(ROOT / "FLIR/selection.csv") if r["split"] == "val")
    require(sum(frame_counts.values()) == 1135 and
            frame_counts == {v["video_group"]: int(v["images"]) for v in videos}, "Validation videos disagree.")
    counts = np.array([[int(v[f"n{i}"]) for i in range(10)] for v in videos])
    total = counts.sum(axis=0)
    require(counts.sum() == 16552 and np.min(total - counts) > 0, "Unexpected target counts.")
    blocks = []
    path = folder / ("rank_pcd.bin" if pcd else "rank.bin")
    with path.open("rb") as stream:
        for j in range(10):
            n, length = struct.unpack("<ii", stream.read(8))
            require(n == total[j] and 0 < length <= 2 * 1135 * 300, "Invalid ranking header.")
            words = np.frombuffer(stream.read(length * 4), dtype="<u4")
            vid = words & 31
            require(len(words) == length and vid.max() < VIDEOS and words.max() < 1 << 16, "Invalid ranking block.")
            flags = ((words[:, None] >> (6 + np.arange(10))) & 1).astype(np.uint8)
            blocks.append((vid, (words >> 5) & 1, flags))
        require(not stream.read(1), "Unexpected content after class rankings.")
    return counts, blocks


def evaluate(data, mask, *, omitted=None):
    """Swap complete videos, remove a cluster if requested and rebuild the pooled precision envelope."""
    counts, blocks = data
    targets = counts.sum(0)
    if omitted is not None:
        targets -= counts[omitted]
    grid = np.linspace(0, 1, 101)
    ap = np.zeros((10, 10))
    for c, (video, detector, flags) in enumerate(blocks):
        selected = ((mask >> video) & 1) == detector
        if omitted is not None:
            selected &= video != omitted
        hits = flags[selected].cumsum(0)
        recall = hits / targets[c]
        precision = hits / np.arange(1, len(hits) + 1)[:, None]
        for j in range(10):
            x = np.r_[0., recall[:, j], 1.]
            y = np.r_[1., precision[:, j], 0.]
            envelope = np.maximum.accumulate(y[::-1])[::-1]
            ap[c, j] = np.trapezoid(np.interp(grid, x, envelope), grid)
    return np.array([ap[:, 0].mean() * 100, ap.mean() * 100])


def check_pair(records, data, pcd=False):
    folder = records / "video_test"
    pair = rows(folder / ("checkpoints_pcd.csv" if pcd else "checkpoints.csv"))
    require(len(pair) == 2, "Expected two fixed checkpoints.")
    index = {r["run"]: r for r in rows(records / "Weights/index.csv")}
    keys = ("subset_pcd" if pcd else "subset_baseline", "subset_fdp")
    for r, key, mask in zip(pair, keys, (0, ALL)):
        require(r["sha256_weights"] == index[key]["original_best_sha256"], "Checkpoint digest mismatch.")
        expected = [float(r[f"reevaluated_{k}"]) for k in ("mAP50", "mAP50_95")]
        np.testing.assert_allclose(evaluate(data, mask), expected, atol=1e-9, rtol=0)
