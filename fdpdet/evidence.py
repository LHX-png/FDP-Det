"""Small, read-only helpers for the optional verification records."""

import csv
import hashlib
import json
from pathlib import Path

from fdpdet import ROOT


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def safe_file(root, name):
    root = Path(root).resolve()
    file = (root / name).resolve()
    require(file.is_relative_to(root) and file.is_file(), f"Missing or unsafe input: {name}")
    return file


def bundle_args(parser, *, weights=False):
    parser.add_argument("--records", type=Path, default=ROOT, help="Root of the verification records")
    if weights:
        parser.add_argument("--weights-dir", type=Path, default=ROOT / "Weights", help="Folder with the five exported .pt files")
