"""Recompute R3-7 and reconcile the five FLIR exports with their validation records."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Experiments.verify import FIELDS, paired, read_ablation, read_score, report
from fdpdet.evidence import bundle_args, digest, require, rows, safe_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundle_args(parser, weights=True)
    parser.add_argument("--output", type=Path, help="Write R3-7 here.")
    parser.add_argument("--check-weights", action="store_true", help="Also verify exported .pt files.")
    args = parser.parse_args()
    folder = args.records / "Experiments"
    subset = read_ablation(folder)
    comparison = rows(folder / "FLIR_50_vs_100.csv")
    keys = [(size, tag) for size in (5339, 10678) for tag in ("baseline", "fdp")]
    values = {}
    for row, (size, tag) in zip(comparison, keys, strict=True):
        require((int(row["train_images"]), row["tag"], int(row["run"])) == (size, tag, 1), "Bad split or run.")
        require(int(row["val_images"]) == 1135 and int(row["epochs"]) == 150
                and int(row["batches_per_epoch"]) == (size + 15) // 16, "Unexpected run dimensions.")
        path = f"full/{tag}.json" if size == 10678 else f"metrics/{tag}_run1.json"
        require(row["validation_record"] == path, f"Invalid record path for {tag}.")
        pair = read_score(folder, row)
        for j, key in enumerate(("mAP50", "mAP50-95")):
            require(abs(pair[j] - float(row[key + " (%)"])) < 1e-9, "Score mismatch.")
            change = pair[j] - subset[tag, 1][j]
            require(abs(change - float(row["delta_vs_50_" + key + "_pp"])) < 1e-9, "Split change mismatch.")
        values[size, tag] = pair

    table = [["training_images", "baseline_50", "fdp_50", "delta_50_pp", "baseline_50_95", "fdp_50_95", "delta_50_95_pp"]]
    for size in (5339, 10678):
        table.append(paired(size, values[size, "baseline"], values[size, "fdp"]))
    report({"R3-7": table}, folder, args.output)

    from fdpdet.checkpoints import index
    exports = index(args.records)
    measurements = rows(args.records / "Weights/reevaluation.csv")
    require(len(measurements) == 5 and {r["run"] for r in measurements} == set(exports), "Missing reevaluations.")
    for row in measurements:
        key = row["run"]
        source = exports[key]
        tag = source["model"]
        original = subset[tag, 1] if key.startswith("subset_") else values[10678, tag]
        require(int(row["images"]) == 1135 and row["device"] == "cpu", "Invalid reevaluation metadata.")
        if args.check_weights:
            file = safe_file(args.weights_dir, Path(source["file"]).name)
            require(digest(file) == source["export_sha256"], f"Checksum mismatch for {key}.")
        for score, field in zip(original, FIELDS):
            require(abs(float(source[field]) - score) < 1e-9, "Weight index and source differ.")
            delta = float(row[field]) - score
            require(abs(delta - float(row[field + "_change_pp"])) < 1e-9, "Reevaluation delta mismatch.")
            require(abs(delta) < 0.0001, "Review the archived CPU reevaluation.")
    print("PASS | four paired records, five reevaluations" + (" and five file digests" if args.check_weights else ""))


if __name__ == "__main__":
    main()
