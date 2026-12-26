"""EEGNet + BiLSTM + Additive Attention binary classifier scaffold.

Implements a dedicated binary architecture per neurodegenerative condition
(PD, AD, MS, ALS vs. Healthy Control) to prevent negative cross-pathology
interference. All instances start untrained and require clinical validation
before any diagnostic claim is made.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

DISEASES: tuple[str, ...] = ("PD", "AD", "MS", "ALS")


@dataclass(frozen=True, slots=True)
class DiseaseThresholds:
    """Independent per-disease Gate 1 and Gate 2 probability thresholds."""

    initial: float
    high: float
    confirm: float


DEFAULT_THRESHOLDS: dict[str, DiseaseThresholds] = {
    "PD": DiseaseThresholds(initial=0.55, high=0.75, confirm=0.65),
    "AD": DiseaseThresholds(initial=0.55, high=0.75, confirm=0.65),
    "MS": DiseaseThresholds(initial=0.60, high=0.80, confirm=0.70),
    "ALS": DiseaseThresholds(initial=0.58, high=0.78, confirm=0.68),
}


class _AdditiveAttentionPooling(nn.Module):
    """Bahdanau-style additive attention pooling over temporal BiLSTM states."""

    def __init__(self, hidden_dim: int, attn_dim: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool ``(B, T, H)`` into ``(context (B, H), weights (B, T))``."""
        energy = torch.tanh(self.proj(seq))
        attn_logits = self.score(energy).squeeze(-1)
        weights = torch.softmax(attn_logits, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), seq).squeeze(1)
        return context, weights


class EEGNetBiLSTMAttention(nn.Module):
    """EEGNet spatial-spectral encoder + BiLSTM + additive attention head.

    Accepts tensors of shape ``(B, 2, N)`` or ``(B, 1, 2, N)`` where ``N >= 64``
    and outputs ``(logits (B, 1), attention_weights (B, T))`` with weights
    summing to 1.0 along ``T``.
    """

    def __init__(
        self,
        channels: int = 2,
        f1: int = 8,
        depth_multiplier: int = 2,
        f2: int = 16,
        temporal_kernel: int = 31,
        separable_kernel: int = 15,
        lstm_hidden: int = 32,
        dropout_rate: float = 0.25,
    ) -> None:
        super().__init__()
        self.channels = channels
        mid_channels = f1 * depth_multiplier

        # Block 1: Temporal filtering + depthwise spatial filtering across H-EOG/V-EOG.
        self.temporal_conv = nn.Conv2d(
            in_channels=1,
            out_channels=f1,
            kernel_size=(1, temporal_kernel),
            padding=(0, temporal_kernel // 2),
            bias=False,
        )
        self.bn_temporal = nn.BatchNorm2d(f1)
        self.spatial_conv = nn.Conv2d(
            in_channels=f1,
            out_channels=mid_channels,
            kernel_size=(channels, 1),
            groups=f1,
            bias=False,
        )
        self.bn_spatial = nn.BatchNorm2d(mid_channels)
        self.act1 = nn.ELU()
        self.pool1 = nn.AvgPool2d(kernel_size=(1, 4))
        self.drop1 = nn.Dropout(p=dropout_rate)

        # Block 2: Separable temporal convolution (depthwise + pointwise).
        self.sep_depthwise = nn.Conv2d(
            in_channels=mid_channels,
            out_channels=mid_channels,
            kernel_size=(1, separable_kernel),
            padding=(0, separable_kernel // 2),
            groups=mid_channels,
            bias=False,
        )
        self.sep_pointwise = nn.Conv2d(
            in_channels=mid_channels,
            out_channels=f2,
            kernel_size=(1, 1),
            bias=False,
        )
        self.bn_sep = nn.BatchNorm2d(f2)
        self.act2 = nn.ELU()
        self.pool2 = nn.AvgPool2d(kernel_size=(1, 4))
        self.drop2 = nn.Dropout(p=dropout_rate)

        # Temporal sequence modeling + additive attention saliency.
        self.bilstm = nn.LSTM(
            input_size=f2,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = _AdditiveAttentionPooling(hidden_dim=lstm_hidden * 2)
        self.classifier_head = nn.Linear(lstm_hidden * 2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning ``(logits, attention_weights)``."""
        if x.ndim == 3:
            if x.shape[1] != self.channels:
                raise ValueError(
                    f"Expected {self.channels} channels in (B, C, N), got {tuple(x.shape)}"
                )
            x_4d = x.unsqueeze(1)
        elif x.ndim == 4:
            if x.shape[1] != 1 or x.shape[2] != self.channels:
                raise ValueError(
                    f"Expected shape (B, 1, {self.channels}, N), got {tuple(x.shape)}"
                )
            x_4d = x
        else:
            raise ValueError(f"Expected 3D or 4D input tensor, got shape {tuple(x.shape)}")

        if x_4d.shape[3] < 64:
            raise ValueError(f"Input sequence length must be >= 64, got {x_4d.shape[3]}")

        feat = self.temporal_conv(x_4d)
        feat = self.bn_temporal(feat)
        feat = self.spatial_conv(feat)
        feat = self.bn_spatial(feat)
        feat = self.drop1(self.pool1(self.act1(feat)))

        feat = self.sep_depthwise(feat)
        feat = self.sep_pointwise(feat)
        feat = self.bn_sep(feat)
        feat = self.drop2(self.pool2(self.act2(feat)))

        # feat shape: (B, f2, 1, T) -> (B, T, f2)
        seq = feat.squeeze(2).transpose(1, 2)
        lstm_out, _ = self.bilstm(seq)
        context, attn_weights = self.attention(lstm_out)
        logits = self.classifier_head(context)
        return logits, attn_weights
