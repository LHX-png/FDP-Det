"""Match the modular implementation to 18 tensor fingerprints from the original detector."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from ultralytics.utils import DEFAULT_CFG

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdpdet.checkpoints import index, load_export
from fdpdet.evidence import bundle_args, digest, read, require, save


def frame(path):
    with Image.open(path) as image:
        pixels = np.array(image.convert("RGB"), copy=True)
    data = torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 255
    h, w = data.shape[-2:]
    ratio = min(640 / h, 640 / w)
    h, w = round(h * ratio), round(w * ratio)
    data = F.interpolate(data, size=(h, w), mode="bilinear", align_corners=False)
    left, top = (640 - w) // 2, (640 - h) // 2
    return F.pad(data, (left, 640 - w - left, top, 640 - h - top), value=114 / 255)


def tensors(net, image):
    observed = {}

    def record(name, value):
        value = value.detach().cpu().contiguous()
        require(torch.isfinite(value).all(), f"Nonfinite values in {name}")
        observed[name] = dict(shape=list(value.shape), sha256=hashlib.sha256(value.numpy().tobytes()).hexdigest())

    def sample(*shape):
        return torch.rand(*shape, generator=torch.Generator().manual_seed(42))

    net.eval()
    with torch.inference_mode():
        for label, x in (("synthetic", sample(1, 3, 640, 640)), ("flir_val", frame(image))):
            hooks = [net.model[i].register_forward_hook(
                lambda m, inputs, y, name=f"{label}_layer{i}": record(name, y)
            ) for i in (7, 16)]
            try:
                decoded, raw = net(x)
                record(label + "_decoded", decoded)
                for i, values in enumerate(raw):
                    record(f"{label}_raw_{i}", values)
            finally:
                for hook in hooks:
                    hook.remove()

    net.train()
    for name, parameter in net.named_parameters():
        parameter.requires_grad_(".dfl." not in name)
    net.args = DEFAULT_CFG
    net.criterion = None
    net.zero_grad(set_to_none=True)
    loss, components = net.loss({
        "img": sample(2, 3, 160, 160),
        "cls": torch.tensor([[0.], [2.]]),
        "batch_idx": torch.tensor([0, 1]),
        "bboxes": torch.tensor([[.35, .45, .2, .25], [.55, .55, .25, .25]]),
    })
    record("detection_loss", loss)
    record("loss_components", components)
    loss.sum().backward()
    for name in ("model.7.gain", "model.16.residual_gain", "model.25.score_gain", "model.25.text_projection.weight"):
        grad = dict(net.named_parameters())[name].grad
        require(grad is not None and grad.abs().max() > 0, f"Missing gradient for {name}")
        record("gradient_" + name, grad)
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundle_args(parser, weights=True)
    parser.add_argument("--data-root", type=Path, default=Path("local-data/flir"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ref = read(args.records / "Model/original_tensors.json")
    row = index(args.records)["subset_fdp"]
    require(ref["weights_sha256"] == row["original_best_sha256"], "Unexpected original checkpoint.")
    image = args.data_root / "images/val" / Path(ref["validation_frame"]).name
    require(digest(image) == ref["validation_frame_sha256"], "Unexpected input image.")
    model = load_export("subset_fdp", args.records, args.weights_dir)
    output = tensors(model, image)
    expected = ref["tensors"]
    diff = sorted(k for k in set(output) | set(expected) if output.get(k) != expected.get(k))
    require(len(output) == 18 and not diff, f"Nonmatching FP32 tensors: {diff}")
    result = dict(reference="Original detector tensor fingerprints", device="cpu", dtype="float32",
                  export_sha256=row["export_sha256"], validation_frame=image.name, tensor_comparisons=len(output),
                  exact_matches=True, tensors=output)
    save(args.output or args.records / "Model/verification.json", result)
    print("PASS | 12 intermediate and prediction tensors, two loss tensors and four gradients")


if __name__ == "__main__":
    main()
