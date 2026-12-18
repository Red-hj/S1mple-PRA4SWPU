"""Faithful three-pool U-Net translation; returns logits rather than probabilities."""

import torch
import torch.nn.functional as F
from torch import nn

from ops import BACKENDS, ReplaceableConv2d


def block(in_channels, out_channels, backend):
    return nn.Sequential(
        ReplaceableConv2d(in_channels, out_channels, 3, padding=1, backend=backend),
        nn.ReLU(),
        ReplaceableConv2d(out_channels, out_channels, 3, padding=1, backend=backend),
        nn.ReLU(),
    )


class AddDecoder(nn.Module):
    """M01: project at low resolution before adding the encoder skip."""

    def __init__(self, channels, backend):
        super().__init__()
        self.project = ReplaceableConv2d(2 * channels, channels, 1, backend=backend)
        self.refine = block(channels, channels, backend)

    def forward(self, low, skip):
        up = F.interpolate(self.project(low), scale_factor=2, mode="nearest")
        return self.refine(up + skip)


class UNet(nn.Module):
    def __init__(self, backend="torch", decoder="concat", init_seed=None):
        super().__init__()
        if backend not in BACKENDS:
            raise ValueError(f"Unknown backend: {backend}")
        if decoder not in ("concat", "m01"):
            raise ValueError(f"Unknown decoder: {decoder}")
        self.decoder = decoder
        self.enc1 = block(1, 16, backend)
        self.enc2 = block(16, 32, backend)
        self.enc3 = block(32, 64, backend)
        self.bridge = block(64, 128, backend)
        def stage(c):
            return AddDecoder(c, backend) if decoder == "m01" else block(3 * c, c, backend)

        self.dec3 = stage(64)
        self.dec2 = stage(32)
        self.dec1 = stage(16)
        self.head = ReplaceableConv2d(16, 1, 1, backend=backend)
        # Constructor RNG consumption differs. Give paired experiments the
        # same initial encoder without changing legacy Q02 initialization.
        rng = torch.Generator().manual_seed(init_seed) if init_seed is not None else None
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight, generator=rng)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 1 or any(s % 8 or s < 8 for s in x.shape[-2:]):
            raise ValueError("Expected NCHW with one channel and H/W divisible by 8")
        c1 = self.enc1(x)
        c2 = self.enc2(F.max_pool2d(c1, 2))
        c3 = self.enc3(F.max_pool2d(c2, 2))
        c4 = self.bridge(F.max_pool2d(c3, 2))
        if self.decoder == "m01":
            c5 = self.dec3(c4, c3)
            c6 = self.dec2(c5, c2)
            return self.head(self.dec1(c6, c1))
        c5 = self.dec3(torch.cat((F.interpolate(c4, scale_factor=2, mode="nearest"), c3), 1))
        c6 = self.dec2(torch.cat((F.interpolate(c5, scale_factor=2, mode="nearest"), c2), 1))
        c7 = self.dec1(torch.cat((F.interpolate(c6, scale_factor=2, mode="nearest"), c1), 1))
        return self.head(c7)
