"""Recompute R3-1, R3-2, R3-4 and R3-5 from the 24 FLIR validation files."""

import argparse
import csv
import io
import sys
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdpdet import CLASSES, VARIANTS
from fdpdet.evidence import bundle_args, digest, read, require, rows, safe_file

RUNS = (1, 2, 3)
METRICS = ("mAP@50", "mAP@50:95")
FIELDS = ("mAP50_percent", "mAP50_95_percent")


def read_score(folder, row):
    path = safe_file(folder, row["validation_record"])
    require(digest(path) == row["sha256_record"], f"SHA-256 mismatch: {path.name}")
    data = read(path)
    if "overall" in data:
        scores = (data["overall"]["map50"], data["overall"]["map5095"])
        classes = {v["name"]: (v["map50"], v["map5095"]) for v in data["perclass"]}
        require(len(data["perclass"]) == 10, f"Invalid class list: {path.name}")
    else:
        scores = tuple(100 * data["results_dict"][k] for k in ("metrics/mAP50(B)", "metrics/mAP50-95(B)"))
        classes = {name: (100 * score, 100 * data["per_class_map50_95"][name])
                   for name, score in data["per_class_map50"].items()}
    require(set(classes) == set(CLASSES), f"Unexpected classes in {path.name}")
    for j, value in enumerate(scores):
        ap = [pair[j] for pair in classes.values()]
        require(all(0 <= x <= 100 for x in ap) and abs(mean(ap) - value) < 1e-6,
                f"Class AP and overall mAP disagree in {path.name}")
    return scores


def read_ablation(folder):
    table = rows(folder / "runs.csv")
    require(len(table) == 24 and len({r["sha256_record"] for r in table}) == 24,
            "Expected 24 distinct records.")
    expected = [(m, i) for m in VARIANTS for i in RUNS]
    result = {}
    for row, key in zip(table, expected, strict=True):
        name, i = key
        require((row["tag"], int(row["run"])) == key, "Run order disagrees with R3-9.")
        require(row["validation_record"] == f"metrics/{name}_run{i}.json", "Incorrect metric path.")
        scores = read_score(folder, row)
        require(all(abs(x - float(row[k])) < 1e-9 for x, k in zip(scores, FIELDS)),
                f"Indexed scores differ for {name}, run {i}.")
        result[key] = scores
    require({p.name for p in (folder / "metrics").glob("*.json")} ==
            {Path(r["validation_record"]).name for r in table}, "Unexpected files in the ablation metrics folder.")
    return result


def fmt(x, diff=False):
    digits = 5 if diff and 0 < abs(x) < 0.0005 else 3
    return format(x, f"+.{digits}f" if diff else f".{digits}f")


def summary(values, diff=False):
    return f"{fmt(mean(values), diff)} ± {stdev(values):.3f}"


def paired(label, first, second):
    return [label] + [fmt(v, j == 2) for x, y in zip(first, second)
                      for j, v in enumerate((x, y, y - x))]


def compute(data):
    def column(tag, metric):
        return [data[tag, i][metric] for i in RUNS]

    def difference(after, before, metric):
        return [data[after, i][metric] - data[before, i][metric] for i in RUNS]

    cols = ["run_1", "run_2", "run_3"]
    a = [["metric", "configuration", *cols, "mean ± SD"]]
    for j, metric in enumerate(METRICS):
        for name, values in (("pcd", column("pcd", j)), ("fdp", column("fdp", j)),
                             ("fdp - pcd", difference("fdp", "pcd", j))):
            diff = name == "fdp - pcd"
            a.append([metric, name, *[fmt(x, diff) for x in values], summary(values, diff)])

    b = [["run", "baseline_50", "fdp_50", "delta_50_pp", "baseline_50_95", "fdp_50_95", "delta_50_95_pp"]]
    for i in RUNS:
        b.append(paired(i, data["baseline", i], data["fdp", i]))
    stats = ["mean ± SD"]
    for j in range(2):
        stats.extend([summary(column("baseline", j)), summary(column("fdp", j)),
                      summary(difference("fdp", "baseline", j), True)])
    b.append(stats)

    c = [["configuration", *[f"{k}_50_95" for k in cols], "mAP50_95_mean ± SD", "mAP50_mean ± SD"]]
    for name in VARIANTS:
        c.append([name, *map(fmt, column(name, 1)), summary(column(name, 1)), summary(column(name, 0))])
    d = [["before_DGT", *[f"{k}_delta_50_95_pp" for k in cols], "delta_50_95_mean ± SD", "delta_50_mean ± SD"]]
    for before, after in (("baseline", "dgt"), ("hfse", "hfse_dgt"), ("pcd", "dgt_pcd"), ("hfse_pcd", "fdp")):
        values = difference(after, before, 1)
        d.append([before, *[fmt(x, True) for x in values], summary(values, True),
                  summary(difference(after, before, 0), True)])
    return {"R3-1": a, "R3-2": b, "R3-4": c, "R3-5": d}


def report(tables, folder, output=None):
    for name, values in tables.items():
        stream = io.StringIO(newline="")
        csv.writer(stream, lineterminator="\n").writerows(values)
        text = stream.getvalue()
        expected = folder / "tables" / f"{name}.csv"
        if expected.exists():
            require(expected.read_text(encoding="utf-8-sig") == text, f"{name} differs from the supplied table.")
        if output:
            output.mkdir(parents=True, exist_ok=True)
            (output / f"{name}.csv").write_text(text, encoding="utf-8", newline="\n")
        print(name)
        print(text, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundle_args(parser)
    parser.add_argument("--output", type=Path, help="Write recomputed tables to this directory.")
    args = parser.parse_args()
    folder = args.records / "Experiments"
    report(compute(read_ablation(folder)), folder, args.output)
    print("PASS | 24 record digests, ten classes per run, paired changes and sample SD")


if __name__ == "__main__":
    main()
