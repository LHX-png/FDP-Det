"""Check the archived HFSE against explicit 2 x 2 block equations on CPU."""
import argparse
import hashlib
import json
import runpy
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
MODULE = HERE / "modules" / "hfse.py"
SIZES = [(40, 40), (39, 40), (40, 41), (39, 41), (42, 42), (41, 43)]
ATOL = 3e-6


def analysis(x):
    """Within each channel, order filters by row/column as LL, HL, LH, HH."""
    h, w = x.shape[-2:]
    z = x.new_zeros((*x.shape[:2], h + h % 2, w + w % 2))
    z[..., :h, :w] = x
    a, b = z[..., ::2, ::2], z[..., ::2, 1::2]
    c, d = z[..., 1::2, ::2], z[..., 1::2, 1::2]
    return 0.5 * torch.stack((a+b+c+d, a+b-c-d, a-b+c-d, a-b-c+d), dim=2)


def synthesis(v, h, w):
    """Interleave four subpixels and remove padding at this level."""
    a, b, c, d = v.unbind(2)
    z = a.new_empty((*a.shape[:2], a.shape[-2]*2, a.shape[-1]*2))
    z[..., ::2, ::2] = 0.5 * (a+b+c+d)
    z[..., ::2, 1::2] = 0.5 * (a+b-c-d)
    z[..., 1::2, ::2] = 0.5 * (a-b+c-d)
    z[..., 1::2, 1::2] = 0.5 * (a-b-c+d)
    return z[..., :h, :w]


def compare(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=ATOL)
    return (actual - expected).abs().max().item()


def check(m, x):
    # Record the actual packed subbands just before each learned depthwise layer.
    packed = []
    def record(layer, inputs):
        packed.append(inputs[0].clone())
    handles = [layer.register_forward_pre_hook(record) for layer in m.convs]
    try:
        actual = m(x)
    finally:
        for handle in handles:
            handle.remove()
    if len(packed) != 2 or actual.shape != x.shape:
        raise ValueError("Unexpected level count or output dimensions")
    levels, filtered = [], []
    z = x
    for level in range(2):
        h, w = z.shape[-2:]
        v = analysis(z)
        packing_error = compare(packed[level], v.flatten(1, 2))
        # Check the unmodified analysis/synthesis pair without learned filters.
        padded = F.pad(z, (0, w % 2, 0, h % 2))
        raw = F.conv2d(padded, m.haar_filter, stride=2, groups=z.shape[1])
        restored = F.conv_transpose2d(raw, m.haar_filter, stride=2, groups=z.shape[1])
        levels.append(dict(input_hw=[h, w], padding_right_bottom=[w % 2, h % 2],
                           subband_hw=list(v.shape[-2:]), packed_max_abs=packing_error,
                           haar_round_trip_max_abs=compare(restored[..., :h, :w], z)))
        y = m.convs[level](v.flatten(1, 2)) * m.scales[level]
        filtered.append((y.reshape_as(v), h, w))
        z = v[:, :, 0]
    # Synthesize the deep level first. Only its output is added to the next LL.
    q = 0
    for v, h, w in reversed(filtered):
        modified = v.clone()
        modified[:, :, 0] += q
        q = synthesis(modified, h, w)
    expected = x + m.gain * (m.base(x)*m.base_scale + q)
    return dict(input_hw=list(x.shape[-2:]), output_hw=list(actual.shape[-2:]),
                levels=levels, hfse_forward_max_abs=compare(actual, expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "hfse_checks.json", help="JSON report path")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = runpy.run_path(str(MODULE))["HFSE"](128).float().cpu().eval()
    with torch.inference_mode():
        rows = [check(model, torch.randn(1, 128, h, w)) for h, w in SIZES]
    report = dict(status="passed", torch_version=str(torch.__version__), device="cpu",
                  dtype="float32", threads=1, seed=42, batch=1, channels=128, atol=ATOL,
                  rtol=0, module_sha256=hashlib.sha256(MODULE.read_bytes()).hexdigest(),
                  weights="Seeded HFSE initialization, no detector checkpoint",
                  haar_round_trip_max_abs=max(l["haar_round_trip_max_abs"] for r in rows for l in r["levels"]),
                  packed_max_abs=max(l["packed_max_abs"] for r in rows for l in r["levels"]),
                  hfse_forward_max_abs=max(r["hfse_forward_max_abs"] for r in rows), cases=rows)
    result = json.dumps(report, indent=2) + "\n"
    args.output.write_text(result, encoding="utf-8", newline="\n")
    print("PASS", len(rows), "sizes | max Haar error", report["haar_round_trip_max_abs"],
          "| max HFSE error", report["hfse_forward_max_abs"])


if __name__ == "__main__":
    main()
