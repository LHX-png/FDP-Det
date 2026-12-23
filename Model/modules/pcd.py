from ultralytics.nn.modules.head import Detect
from ultralytics.utils.torch_utils import initialize_weights
import torch
from torch import nn
from torch.nn import functional as F


class PCD(Detect):
    """Add a scaled visual–text similarity to the class logits at each detection scale."""

    def __init__(self, head, text, embed=64, temperature=0.1):
        if text.shape != (head.nc, 512) or not torch.isfinite(text).all() or temperature <= 0:
            raise ValueError("Invalid text features or temperature.")
        # Keep the visual head and its batch normalization settings intact.
        with torch.random.fork_rng(devices=[]):
            super().__init__(nc=head.nc, ch=(64, 128, 256))
            initialize_weights(self)
            self.load_state_dict(head.state_dict(), strict=True)
        self.stride = head.stride
        self.inplace = head.inplace
        self.temperature = temperature
        self.text_projection = nn.Linear(512, embed, bias=False)
        self.visual_projection = nn.ModuleList(
            nn.Conv2d(branch[-1].in_channels, embed, 1, bias=False) for branch in self.cv3
        )
        self.score_gain = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("class_text", text.detach().clone())

    def text_parameters(self):
        """Projection weights and gain that receive no weight decay."""
        yield self.score_gain
        yield self.text_projection.weight
        for layer in self.visual_projection:
            yield layer.weight

    def forward(self, x):
        prototypes = F.linear(self.class_text.float(), self.text_projection.weight.float())
        prototypes = F.normalize(prototypes, dim=1, eps=1e-6)
        for level, feature in enumerate(x):
            boxes = self.cv2[level](feature)
            hidden = feature
            for block in self.cv3[level][:-1]:
                hidden = block(hidden)
            logits = self.cv3[level][-1](hidden)
            with torch.autocast(device_type=feature.device.type, enabled=False):
                projected = F.conv2d(hidden.float(), self.visual_projection[level].weight.float())
                visual = F.normalize(projected, dim=1, eps=1e-6)
                scores = F.conv2d(visual, prototypes[:, :, None, None]) / self.temperature
                residual = self.score_gain.float() * scores
            x[level] = torch.cat([boxes, logits + residual.to(logits.dtype)], dim=1)
        if self.training:
            return x
        predictions = self._inference(x)
        return predictions if self.export else (predictions, x)
