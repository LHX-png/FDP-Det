"""Check repository files and, if supplied separately, the original detector weights."""

import argparse
import csv
import hashlib
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
MAIN = "SHA256SUMS.txt"
RECORDS = "RECORDS.sha256"
WEIGHTS = "WEIGHTS.sha256"


def checksum(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def read_manifest(folder, name):
    manifest = folder / name
    if manifest.is_symlink() or not manifest.is_file():
        raise FileNotFoundError(manifest)
    entries = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  (.+)", line)
        if match is None:
            raise ValueError(f"Malformed checksum line in {name}.")
        expected, rel = match.groups()
        path = PurePosixPath(rel)
        if (rel in entries or rel == name or path.is_absolute() or path.as_posix() != rel
                or ".." in path.parts or ".git" in path.parts or "\\" in rel or ":" in rel):
            raise ValueError(f"Repeated or unsafe path in {name}: {rel}")
        entries[rel] = expected
    if not entries:
        raise ValueError(f"Empty checksum list: {name}")
    return entries


def verify(folder, name, *, expected=None):
    folder = folder.resolve()
    entries = read_manifest(folder, name)
    if expected is not None and entries != expected:
        raise ValueError(f"{name} disagrees with the repository index.")
    for rel, digest in entries.items():
        target = folder / rel
        if not target.resolve().is_relative_to(folder) or target.is_symlink() or not target.is_file():
            raise FileNotFoundError(f"Missing or unexpected file: {rel}")
        if checksum(target) != digest:
            raise ValueError(f"SHA-256 mismatch: {rel}")
    print(f"PASS | {name} | {len(entries)} files")
    return set(entries) | {name}


def check_tracked(folder, covered):
    if not (folder / ".git").exists() or not shutil.which("git"):
        return
    data = subprocess.check_output(["git", "-C", str(folder), "ls-files", "-z"])
    names = {p.decode("utf-8") for p in data.split(b"\x00") if p}
    if names - covered:
        raise ValueError(f"Tracked files missing from {MAIN}: {sorted(names - covered)}")
    print(f"PASS | all {len(names)} tracked paths covered")


def weight_digests(folder):
    with (folder / "Weights/index.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {row["file"]: row["export_sha256"] for row in rows}
    if len(rows) != 5 or len(expected) != 5:
        raise ValueError("Expected five distinct weight exports.")
    return expected


def verify_release(folder, *, records=None, checkpoints=None, require_weights=False):
    folder = folder.resolve()
    covered = verify(folder, MAIN)
    if not {RECORDS, "Weights/index.csv"} <= covered:
        raise ValueError(f"{MAIN} must include the record manifest and weight index.")
    main = read_manifest(folder, MAIN)
    subset = read_manifest(folder, RECORDS)
    if not subset.items() <= main.items():
        raise ValueError(f"{RECORDS} disagrees with {MAIN}.")
    print(f"PASS | {RECORDS} | {len(subset)} records included in the repository checks")
    if records is not None and records.resolve() != folder:
        verify(records, RECORDS, expected=subset)
    check_tracked(folder, covered)

    release = checkpoints or folder
    if require_weights or checkpoints is not None or (release / WEIGHTS).is_file():
        if not (release / WEIGHTS).is_file():
            raise FileNotFoundError(f"The public repository excludes the original detector weights. This check requires {WEIGHTS} from FDP-Det-weights.zip in {release}.")
        verify(release, WEIGHTS, expected=weight_digests(folder))
    else:
        print("Public repository verified. The five original detector weights are outside the scope of this check.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, help="Also check an external copy of the archived records")
    parser.add_argument("--checkpoints", type=Path, help="Directory containing the extracted WEIGHTS.sha256")
    parser.add_argument("--all", action="store_true", help="Also verify all five original weight files supplied separately")
    args = parser.parse_args()
    try:
        verify_release(ROOT, records=args.records, checkpoints=args.checkpoints, require_weights=args.all)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"FAIL | {error}\n")


if __name__ == "__main__":
    main()
