"""Check all split lists, class descriptions and archived text matrices."""

import argparse
import math
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdpdet import ROOT
from fdpdet.evidence import bundle_args, digest, read, require, rows, safe_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundle_args(parser)
    args = parser.parse_args()
    records = args.records
    index = rows(records / "Datasets/index.csv")
    prompts = rows(records / "prompts.csv")
    require(len(index) == 5 and {r["dataset"] for r in index} == {"FLIR", "M3FD", "LLVIP", "LSIFIR", "DVTOD"},
            "Expected five datasets.")
    for item in index:
        name = item["dataset"]
        root = ROOT if name == "FLIR" else records
        files = rows(safe_file(root, item["images"]))
        counts = Counter(r["split"] for r in files)
        require(counts == {"train": int(item["training"]), "val": int(item["validation"])}, f"Split mismatch for {name}")
        require(len(files) == len({r["image"] for r in files}) == len({r["label"] for r in files}),
                f"Duplicate paths in {name}")
        for row in files:
            for field, prefix in (("image", "images"), ("label", "labels")):
                path = PurePosixPath(row[field])
                require(path.parts[:2] == (prefix, row["split"]) and ".." not in path.parts, f"Invalid {name} path.")
        if name == "FLIR":
            selected = {(r["split"], Path(r["image"]).name) for r in files if r["subset"] == "1"}
            require(selected == {(r["split"], r["relative_path"]) for r in rows(ROOT / "FLIR/selection.csv")},
                    "FLIR subset differs.")
            available = rows(records / "Experiments/prompt_sets.csv")
            require(available == [r for r in prompts if r["dataset"] == name], "FLIR prompt sets disagree.")
            require(Counter(r["prompt_set"] for r in available) == {"original": 30, "A": 30, "B": 30},
                    "Missing FLIR prompts.")
        path = safe_file(records, item["text_bank"])
        require(digest(path) == item["bank_sha256"], f"{name} bank checksum differs.")
        bank = read(path)
        groups = bank.get("prompts", bank.get("class_prompts"))
        require(len(bank["names"]) == len(bank["class_embeddings"]), f"Invalid bank for {name}.")
        for i, label in enumerate(bank["names"]):
            vector = bank["class_embeddings"][i]
            require(len(vector) == 512 and all(map(math.isfinite, vector)), "Invalid embedding.")
            require(abs(math.sqrt(sum(v*v for v in vector)) - 1) < 1e-4, f"Non-unit vector for {label}")
            group = [p for p in prompts if p["dataset"] == name and p["prompt_set"] == "original"
                     and int(p["class_index"]) == i]
            expected = groups[label] if isinstance(groups, dict) else groups[i]
            require([p["wording"] for p in group] == expected and all(p["class_name"] == label for p in group),
                    f"Class or prompt mismatch for {name}, {label}.")
        print(name, counts["train"], counts["val"], len(bank["names"]), "classes | PASS")


if __name__ == "__main__":
    main()
