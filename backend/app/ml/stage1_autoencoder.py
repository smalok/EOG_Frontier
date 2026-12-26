"""Stage 1 Adaptive 1D Convolutional AutoEncoder for EOG baseline & noise suppression.

Architectural scaffold (untrained): learns smooth low-noise oculomotor
representations while attenuating baseline wander and broadband interference.
Preserves exact input shape ``(B, 2, N)`` for arbitrary sequence length ``N``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class AdaptiveAutoEncoder(nn.Module):
    """Compact symmetric 1D convolutional AutoEncoder for 2-channel EOG."""

    def __init__(self, in_channels: int = 2, latent_channels: int = 32) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.Conv1d(16, latent_channels, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(latent_channels),
            nn.GELU(),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv1d(latent_channels, latent_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(latent_channels, latent_channels, kernel_size=3, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(
                latent_channels,
                16,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.ConvTranspose1d(
                16,
                in_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
        )
        # Learnable residual blend initialized conservatively for stable conditioning.
        self.residual_gate = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Denoise input tensor of shape ``(B, 2, N)`` returning same shape."""
        if x.ndim != 3 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected tensor with shape (B, {self.in_channels}, N), got {tuple(x.shape)}"
            )
        orig_len = x.shape[2]
        pad_needed = (4 - (orig_len % 4)) % 4
        x_padded = F.pad(x, (0, pad_needed), mode="replicate") if pad_needed > 0 else x

        z = self.encoder(x_padded)
        z = self.bottleneck(z)
        recon = self.decoder(z)

        recon = recon[:, :, :orig_len]
        gate = torch.sigmoid(self.residual_gate)
        out: torch.Tensor = gate * recon + (1.0 - gate) * x
        return out
