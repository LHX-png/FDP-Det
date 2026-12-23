"""Resolve public source assets and load a locally generated FLIR text bank."""

import hashlib
import json
from pathlib import Path

from fdpdet import CLASSES

CHECKSUMS = {
    "mobileclip_blt.ts": "a67804d1b0f07b8b9a20c1761ec0847f34660f5fa338ec70e8f3fce68ed95e54",
    "yolo11n.pt": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
}


def public_asset(name: str, local: Path | None) -> Path:
    """Use an explicit local file or fetch the pinned Ultralytics release asset."""
    if local is None:
        from ultralytics.utils.downloads import attempt_download_asset

        local = Path(attempt_download_asset(name, release="v8.3.0"))
    if not local.is_file():
        raise FileNotFoundError(f"Missing {name} at {local}")
    digest = hashlib.sha256()
    with local.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"Unexpected {name} checksum at {local}. Use the Ultralytics v8.3.0 asset.")
    return local.resolve()


def read_text_bank(path: Path):
    import torch

    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python build_text.py first.")
    bank = json.loads(path.read_text(encoding="utf-8"))
    if bank["names"] != list(CLASSES):
        raise ValueError("Text bank class order must match the FLIR class list.")
    text = torch.tensor(bank["embeddings"], dtype=torch.float32)
    if text.shape != (len(CLASSES), 512) or not torch.isfinite(text).all():
        raise ValueError("Expected a finite 10 x 512 text bank.")
    if not torch.allclose(text.norm(dim=1), torch.ones(len(CLASSES)), atol=1e-5):
        raise ValueError("Expected unit-length class vectors.")
    return torch.nn.functional.normalize(text, dim=1)
