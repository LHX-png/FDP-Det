import torch
from torch import nn
from torch.nn import functional as F


class DGT(nn.Module):
    """Use a shallow P3 feature to predict local reassembly weights for coarse P4."""

    def __init__(self, coarse_channels=128, shallow_channels=128, hidden=16, kernel=3):
        super().__init__()
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError("DGT requires a positive odd kernel.")
        self.kernel = kernel
        self.coarse_projection = nn.Conv2d(coarse_channels, hidden, 1)
        self.shallow_projection = nn.Conv2d(shallow_channels, hidden, 1)
        self.kernel_predictor = nn.Sequential(
            nn.Conv2d(2 * hidden, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, kernel * kernel, 1),
        )
        nn.init.zeros_(self.kernel_predictor[-1].weight)
        nn.init.zeros_(self.kernel_predictor[-1].bias)
        self.residual_gain = nn.Parameter(torch.tensor(0.0))

    def forward(self, inputs):
        coarse, shallow = inputs
        size = shallow.shape[-2:]
        nearest = F.interpolate(coarse, size=size, mode="nearest")
        context = torch.cat([
            F.interpolate(self.coarse_projection(coarse), size=size, mode="nearest"),
            self.shallow_projection(shallow),
        ], dim=1)
        weights = self.kernel_predictor(context).softmax(dim=1)
        batch, _, h, w = coarse.shape
        pieces = []
        # Limit the peak memory used by unfolded neighborhoods.
        for chunk in coarse.split(16, dim=1):
            channels = chunk.shape[1]
            patches = F.unfold(chunk, self.kernel, padding=self.kernel // 2)
            patches = patches.reshape(batch, channels * self.kernel**2, h, w)
            patches = F.interpolate(patches, size=size, mode="nearest")
            patches = patches.reshape(batch, channels, self.kernel**2, *size)
            pieces.append((patches * weights[:, None]).sum(dim=2))
        reassembled = torch.cat(pieces, dim=1)
        return nearest + 0.5 * self.residual_gain.tanh() * (reassembled - nearest)
