"""Leave out each FLIR video and estimate paired, marginal 95% jackknife intervals."""

import argparse
import numpy as np
from scipy.stats import t

from metrics import ALL, NAMES, VIDEOS, check_pair, evaluate, read_ranks
from fdpdet.evidence import bundle_args, require, rows


def compare(row, values):
    np.testing.assert_allclose([float(row[k]) for k in values], list(values.values()), rtol=0, atol=1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundle_args(parser)
    args = parser.parse_args()
    folder = args.records / "video_test"
    summary = rows(folder / "jackknife_summary.csv")
    detail = rows(folder / "jackknife_by_video.csv")
    require(len(summary) == 4 and len(detail) == 2 * (VIDEOS + 1), "Incomplete jackknife summaries.")
    critical = t.ppf(0.975, df=VIDEOS - 1)
    common = None
    for pcd, label in enumerate(("YOLO11n", "YOLO11n + PCD")):
        data = read_ranks(folder, pcd)
        check_pair(args.records, data, pcd)
        scores = np.array([[evaluate(data, mask, omitted=i) for mask in (0, ALL)] for i in [None, *range(VIDEOS)]])
        if common is not None:
            np.testing.assert_allclose(common, scores[:, 1], atol=1e-9, rtol=0)
        common = scores[:, 1]
        changes = scores[:, 1] - scores[:, 0]
        for i, (pair, shift) in enumerate(zip(scores, changes)):
            row = detail[pcd * (VIDEOS + 1) + i]
            require(row["reference"] == label and row["omitted_video"] == ("none" if i == 0 else str(i-1)),
                    "Unexpected omitted video.")
            compare(row, dict(reference_50=pair[0, 0], reference_50_95=pair[0, 1], full_50=pair[1, 0],
                              full_50_95=pair[1, 1], d_50_pp=shift[0], d_50_95_pp=shift[1]))
        loo = changes[1:]
        se = np.sqrt((VIDEOS - 1) / VIDEOS * np.square(loo - loo.mean(0)).sum(0))
        for j, metric in enumerate(NAMES):
            obs = changes[0, j]
            low, high = obs - critical * se[j], obs + critical * se[j]
            row = summary[2 * pcd + j]
            require((row["reference"], row["metric"]) == (label, metric), "Unexpected contrast.")
            compare(row, dict(difference_pp=obs, jackknife_se_pp=se[j], lower95_pp=low, upper95_pp=high,
                              min_loo_pp=loo[:, j].min(), max_loo_pp=loo[:, j].max()))
            print(f"FDP-Det vs {label} | {metric} | {obs:+.6f} pp | 95% interval [{low:.6f}, {high:.6f}]")


if __name__ == "__main__":
    main()
