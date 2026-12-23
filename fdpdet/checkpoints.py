"""Read the five fingerprinted FLIR state dictionaries without unpickling model objects."""

import hashlib
from pathlib import Path

from fdpdet.evidence import digest, require, rows, safe_file


EXPORTS = {
    "subset_baseline": "baseline", "subset_pcd": "pcd", "subset_fdp": "fdp",
    "full_baseline": "baseline", "full_fdp": "fdp",
}


def index(records):
    entries = rows(records / "Weights/index.csv")
    require(len(entries) == len(EXPORTS), "Expected five weight records.")
    table = {r["run"]: r for r in entries}
    require(set(table) == set(EXPORTS), "Unexpected run labels in the weight index.")
    for key, variant in EXPORTS.items():
        row = table[key]
        require(row["model"] == variant and row["file"] == f"Weights/{key}.pt", f"Incorrect weights for {key}")
        require(int(row["training_images"]) == (5339 if key.startswith("subset_") else 10678)
                and int(row["validation_images"]) == 1135, f"Incorrect split for {key}")
    return table


def state_hash(state):
    check = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        check.update(name.encode())
        check.update(str((value.dtype, tuple(value.shape))).encode())
        check.update(value.numpy().tobytes())
    return check.hexdigest()


def load_export(key, records, weights_dir):
    import torch

    from fdpdet.model import build_model

    row = index(records)[key]
    path = safe_file(weights_dir, Path(row["file"]).name)
    require(digest(path) == row["export_sha256"], f"File checksum mismatch for {key}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(all(isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in state.values()),
            "Expected a finite tensor state dictionary.")
    bank = next((v for k, v in state.items() if k.endswith(".class_text")), None)
    model = build_model(row["model"], 42, text=bank).cpu().float()
    model.load_state_dict(state, strict=True)
    require(state_hash(model.state_dict()) == row["fp32_state_sha256"], f"Tensor checksum mismatch for {key}")
    return model.eval()
