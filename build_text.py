"""Encode the FLIR category descriptions once with the MobileCLIP-BLT text encoder."""

import argparse
import json
from pathlib import Path

from fdpdet import CLASSES, DEFAULT_TEXT, ROOT
from fdpdet.assets import public_asset


def generate(encoder: Path | None, output: Path):
    if output.exists():
        raise FileExistsError(f"Choose a new output path: {output}")
    import clip
    import torch
    from torch.nn import functional as F

    prompts = json.loads((ROOT / "configs/prompts.json").read_text(encoding="utf-8"))
    if set(prompts) != set(CLASSES) or any(len(group) != 3 for group in prompts.values()):
        raise ValueError("Supply three prompts for each FLIR class.")
    weights = public_asset("mobileclip_blt.ts", encoder)
    with weights.open("rb") as stream:
        model = torch.jit.load(stream, map_location="cpu").eval()

    vectors = []
    with torch.inference_mode():
        for name in CLASSES:
            features = model(clip.tokenize(prompts[name])).float()
            if features.shape != (3, 512) or not torch.isfinite(features).all():
                raise ValueError(f"Invalid text features for {name}.")
            mean = F.normalize(features, dim=1).mean(dim=0)
            if mean.norm() < 1e-8:
                raise ValueError(f"Degenerate text features for {name}.")
            vectors.append(F.normalize(mean, dim=0).tolist())

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump({"names": CLASSES, "embeddings": vectors}, stream, allow_nan=False)
    print(f"Saved 10 x 512 class vectors to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, help="Local mobileclip_blt.ts (downloaded on demand by default)")
    parser.add_argument("--output", type=Path, default=DEFAULT_TEXT)
    args = parser.parse_args()
    generate(args.encoder, args.output)
