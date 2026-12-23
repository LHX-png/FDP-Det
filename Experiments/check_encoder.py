"""Compare freshly generated FLIR prototypes to the archived class vectors on CPU."""

import argparse
import sys
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_text import generate
from fdpdet import CLASSES, ROOT
from fdpdet.assets import public_asset
from fdpdet.evidence import bundle_args, digest, read, require, rows, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundle_args(parser)
    parser.add_argument("--encoder", type=Path, help="Local mobileclip_blt.ts")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    encoder = public_asset("mobileclip_blt.ts", args.encoder)
    original = args.records / "Datasets/FLIR/text_bank.json"
    bank = read(original)
    manifest = next(r for r in rows(args.records / "Datasets/index.csv") if r["dataset"] == "FLIR")
    require(digest(original) == manifest["bank_sha256"], "Archived class bank changed.")
    prompts = ROOT / "configs/prompts.json"
    require(bank["names"] == list(CLASSES) and bank["class_prompts"] == read(prompts), "Prompts or class order differ.")
    reference = F.normalize(torch.tensor(bank["class_embeddings"], dtype=torch.float32), dim=-1)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "vectors.json"
        generate(encoder, path)
        vectors = torch.tensor(read(path)["embeddings"], dtype=torch.float32)
    require(reference.shape == vectors.shape == (10, 512), "Expected 10 x 512 features.")
    similarity = F.cosine_similarity(vectors, reference)
    error = float((vectors - reference).abs().max())
    require(error < 1e-5 and float(similarity.min()) > 0.9999, "Prototype comparison failed.")
    report = dict(encoder=bank["encoder"], device="cpu", torch=str(torch.__version__),
                  encoder_sha256=digest(encoder), prompts_sha256=digest(prompts), reference_sha256=digest(original),
                  names=bank["names"], cosine_to_original=similarity.tolist(), max_abs_error=error)
    save(args.output or args.records / "Experiments/encoder_check.json", report)
    print("PASS | max absolute difference", error)


if __name__ == "__main__":
    main()
