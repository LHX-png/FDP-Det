"""Exact two-sided paired video permutation test with Holm adjustment for two outcomes."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from metrics import ALL, NAMES, VIDEOS, check_pair, evaluate, read_ranks
from fdpdet.evidence import bundle_args, require, rows

HALF = 1 << (VIDEOS - 1)
HERE = Path(__file__).resolve().parent


def read_scores(path):
    values = np.loadtxt(path, skiprows=1, delimiter=",")
    require(values.shape == (HALF, 5) and np.isfinite(values).all(), "Invalid permutation table.")
    values = values[values[:, 0].argsort()]
    require(np.array_equal(values[:, 0], np.arange(HALF)), "Missing or duplicate mask.")
    return values[:, 1:]


def recompute(folder, data, engine):
    shell = shutil.which("pwsh")
    if engine == "powershell" and not shell:
        raise RuntimeError("Install PowerShell 7 or select --engine numpy.")
    if shell and engine != "numpy":
        # Work on a disposable input copy so the archived results remain untouched.
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copyfile(folder / "rank.bin", Path(tmp) / "rank.bin")
            subprocess.run([shell, "-NoProfile", "-NonInteractive", "-File", str(HERE / "enumerate.ps1"),
                            "-OutputDirectory", tmp], check=True)
            return read_scores(Path(tmp) / "perms65536.csv")
    return direct(data, range(HALF))


def direct(data, masks):
    values = []
    for mask in masks:
        a, b = evaluate(data, mask), evaluate(data, ALL ^ mask)
        values.append([a[0], b[0], a[1], b[1]])
    return np.array(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundle_args(parser)
    parser.add_argument("--engine", choices=("auto", "numpy", "powershell"), default="auto")
    parser.add_argument("--quick", action="store_true", help="Recompute sample masks and use the archived table for p-values")
    args = parser.parse_args()
    folder = args.records / "video_test"
    data = read_ranks(folder)
    check_pair(args.records, data)
    archived = read_scores(folder / "perms65536.csv")
    sample = np.linspace(0, HALF - 1, 11, dtype=int).tolist()
    np.testing.assert_allclose(direct(data, sample), archived[sample], atol=1e-9, rtol=0)
    if args.quick:
        scores = archived
        print("Quick check | 11 pairs recomputed, all archived assignments used for inference")
    else:
        scores = recompute(folder, data, args.engine)
        np.testing.assert_allclose(scores, archived, atol=1e-9, rtol=0)
        print("Full check | all 131,072 assignments recomputed")
    # Each row holds both complementary assignments. Swapping A and B negates the paired change.
    delta = scores[:, [1, 3]] - scores[:, [0, 2]]
    changes = np.vstack((delta, -delta))
    extreme = (np.abs(changes) >= np.abs(changes[0]) - 1e-12).sum(0)
    raw = extreme / len(changes)
    order = raw.argsort()
    holm = np.empty_like(raw)
    holm[order] = np.minimum(1, np.maximum.accumulate(raw[order] * [2, 1]))
    reference = rows(folder / "Table_A1.csv")
    require(len(reference) == len(NAMES), "Expected two test outcomes.")
    for j, r in enumerate(reference):
        require(r["metric"] == NAMES[j] and int(r["total"]) == len(changes)
                and int(r["extreme"]) == extreme[j], "Unexpected permutation counts.")
        calculated = [scores[0, 2*j], scores[0, 2*j+1], changes[0, j], raw[j], holm[j]]
        fields = ["YOLO11n_percent", "FDP_Det_percent", "difference_pp", "two_sided_p", "holm_p"]
        np.testing.assert_allclose(calculated, [float(r[k]) for k in fields], atol=1e-9, rtol=0)
        print(NAMES[j], f"change {changes[0,j]:+.6f} pp | {extreme[j]}/{len(changes)} | p {raw[j]:.8f} | Holm {holm[j]:.8f}")


if __name__ == "__main__":
    main()
