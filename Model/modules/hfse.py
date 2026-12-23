import math
import torch
from torch import nn
from torch.nn import functional as F


class HFSE(nn.Module):
    """Filter Haar subbands at two resolutions and feed the reconstruction back to P4."""

    def __init__(self, channels=128, levels=2, kernel=5):
        super().__init__()
        self.levels = levels
        lo = torch.tensor([1.0, 1.0]) / math.sqrt(2)
        hi = torch.tensor([1.0, -1.0]) / math.sqrt(2)
        filters = torch.stack([torch.outer(u, v) for u, v in ((lo, lo), (hi, lo), (lo, hi), (hi, hi))])
        self.register_buffer("haar_filter", filters[:, None].repeat(channels, 1, 1, 1))
        self.base = nn.Conv2d(channels, channels, kernel, padding=kernel // 2, groups=channels)
        self.base_scale = nn.Parameter(torch.ones(1, channels, 1, 1))
        bands = 4 * channels
        self.convs = nn.ModuleList(
            nn.Conv2d(bands, bands, kernel, padding=kernel // 2, groups=bands, bias=False)
            for _ in range(levels)
        )
        self.scales = nn.ParameterList(
            nn.Parameter(torch.full((1, bands, 1, 1), 0.1)) for _ in range(levels)
        )
        self.gain = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        batch, channels = x.shape[:2]
        current = x
        pyramid = []
        for conv, scale in zip(self.convs, self.scales):
            h, w = current.shape[-2:]
            padded = F.pad(current, (0, w % 2, 0, h % 2))
            bands = F.conv2d(padded, self.haar_filter, stride=2, groups=channels)
            wave = bands.reshape(batch, channels, 4, *bands.shape[-2:])
            current = wave[:, :, 0]
            filtered = (conv(bands) * scale).reshape_as(wave)
            pyramid.append((filtered, h, w))

        restored = 0
        for filtered, h, w in reversed(pyramid):
            low = filtered[:, :, 0] + restored
            joined = torch.cat([low.unsqueeze(2), filtered[:, :, 1:]], dim=2).flatten(1, 2)
            restored = F.conv_transpose2d(joined, self.haar_filter, stride=2, groups=channels)
            restored = restored[..., :h, :w]
        return x + self.gain * (self.base(x) * self.base_scale + restored)
