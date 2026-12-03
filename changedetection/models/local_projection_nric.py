"""Shared local feature projection for the two NRIC-Net time points."""

import torch
from torch import nn
from torch.nn import functional as F


class ChannelLayerNorm(nn.Module):
    """Non-affine channel normalization, applied identically at both times."""

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        channels_last = features.permute(0, 2, 3, 1)
        normalized = F.layer_norm(channels_last, (features.shape[1],), eps=1e-5)
        return normalized.permute(0, 3, 1, 2).contiguous()


class SharedLocalProjection(nn.Module):
    """Shared C1/C2 fusion on the encoder's C1 spatial grid."""

    def __init__(self, encoder_dims, width: int):
        super().__init__()
        self.c1 = nn.Conv2d(encoder_dims[0], width, kernel_size=1, bias=False)
        self.c2 = nn.Conv2d(encoder_dims[1], width, kernel_size=1, bias=False)
        self.norm = ChannelLayerNorm()

    def forward(self, features) -> torch.Tensor:
        fine = self.c1(features[0])
        coarse = F.interpolate(
            self.c2(features[1]), size=fine.shape[-2:],
            mode="bilinear", align_corners=False,
        )
        return self.norm(fine + coarse)


__all__ = ["ChannelLayerNorm", "SharedLocalProjection"]
