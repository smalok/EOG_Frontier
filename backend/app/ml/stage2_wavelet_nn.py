"""Stage 2 Wavelet-Based Neural Network for blink & high-frequency EMG isolation.

Implements a differentiable multi-resolution Haar discrete wavelet transform
(DWT/IDWT) analysis-synthesis filterbank in pure PyTorch with trainable neural
gating and soft-thresholding on detail subbands. Note: PyWavelets (``pywt``) can
be used alongside this module in offline feature-inspection scripts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .stage1_autoencoder import AdaptiveAutoEncoder

_INV_SQRT2: float = 0.7071067811865476
_EPS: float = 1e-8


def _haar_dwt_1d(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-level orthogonal Haar DWT along the last dimension (even length)."""
    even = x[:, :, 0::2]
    odd = x[:, :, 1::2]
    approx = (even + odd) * _INV_SQRT2
    detail = (even - odd) * _INV_SQRT2
    return approx, detail


def _haar_idwt_1d(approx: torch.Tensor, detail: torch.Tensor) -> torch.Tensor:
    """Inverse orthogonal Haar DWT reconstructing length ``2 * approx.shape[-1]``."""
    even = (approx + detail) * _INV_SQRT2
    odd = (approx - detail) * _INV_SQRT2
    out = torch.stack((even, odd), dim=-1)
    return out.reshape(approx.shape[0], approx.shape[1], approx.shape[2] * 2)


class _DetailThresholdGate(nn.Module):
    """Trainable soft-threshold and neural attention gate for one detail subband."""

    def __init__(self, channels: int = 2, hidden_channels: int = 16) -> None:
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Conv1d(channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_channels, channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        self.log_threshold = nn.Parameter(torch.full((1, channels, 1), -1.0))

    def forward(self, detail: torch.Tensor) -> torch.Tensor:
        """Apply learned soft-thresholding and gating to wavelet detail coefficients."""
        tau = F.softplus(self.log_threshold) * 0.25
        shrunk = torch.sign(detail) * F.relu(torch.abs(detail) - tau)
        gate = self.gate_net(torch.abs(detail))
        out: torch.Tensor = shrunk * gate
        return out


class WaveletArtifactNet(nn.Module):
    """Differentiable multi-resolution Haar DWT artifact removal network."""

    def __init__(self, in_channels: int = 2, levels: int = 3) -> None:
        super().__init__()
        if levels < 1:
            raise ValueError(f"Wavelet decomposition levels must be >= 1, got {levels}")
        self.in_channels = in_channels
        self.levels = levels
        self.detail_gates = nn.ModuleList(
            [_DetailThresholdGate(channels=in_channels) for _ in range(levels)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(denoised, removed_artifact)`` tensors matching ``(B, 2, N)``."""
        if x.ndim != 3 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected tensor with shape (B, {self.in_channels}, N), got {tuple(x.shape)}"
            )
        orig_len = x.shape[2]
        factor = 1 << self.levels
        pad_needed = (factor - (orig_len % factor)) % factor
        x_padded = F.pad(x, (0, pad_needed), mode="replicate") if pad_needed > 0 else x

        details: list[torch.Tensor] = []
        current = x_padded
        for level_idx in range(self.levels):
            approx, detail = _haar_dwt_1d(current)
            gated_detail = self.detail_gates[level_idx](detail)
            details.append(gated_detail)
            current = approx

        recon = current
        for level_idx in range(self.levels - 1, -1, -1):
            recon = _haar_idwt_1d(recon, details[level_idx])

        denoised = recon[:, :, :orig_len]
        removed_artifact = x - denoised
        return denoised, removed_artifact


@dataclass(frozen=True, slots=True)
class DenoisedResult:
    """Outputs from the sequential Stage 1 + Stage 2 denoising pipeline."""

    stage1_out: np.ndarray
    stage2_out: np.ndarray
    rectified_out: np.ndarray
    stage1_noise_ratio: float
    stage2_artifact_flag: bool
    artifact_ratio: float


class TwoStageDenoiser:
    """Runs Stage 1 AdaptiveAutoEncoder followed by Stage 2 WaveletArtifactNet."""

    def __init__(
        self,
        device: str | None = None,
        artifact_threshold: float = 0.65,
        seed: int = 42,
    ) -> None:
        if device is None or device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        self.artifact_threshold = float(artifact_threshold)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.stage1 = AdaptiveAutoEncoder(in_channels=2).to(self.device).eval()
            self.stage2 = WaveletArtifactNet(in_channels=2, levels=3).to(self.device).eval()
        self.is_pretrained: bool = False

    def load_state_dicts(
        self,
        stage1_state_dict: dict[str, torch.Tensor],
        stage2_state_dict: dict[str, torch.Tensor],
    ) -> None:
        """Load trained Stage 1 and Stage 2 weights strictly in eval mode."""
        self.stage1.load_state_dict(stage1_state_dict, strict=True)
        self.stage2.load_state_dict(stage2_state_dict, strict=True)
        self.stage1.to(self.device).eval()
        self.stage2.to(self.device).eval()
        self.is_pretrained = True

    def denoise_tensor(
        self, signal_2ch: np.ndarray
    ) -> tuple[DenoisedResult, torch.Tensor]:
        """Condition ``(2, N)`` EOG and return ``(DenoisedResult, s2_norm_on_device)``."""
        arr = np.asarray(signal_2ch, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != 2:
            raise ValueError(f"Expected signal with shape (2, N), got {arr.shape}")
        if arr.shape[1] < 8:
            raise ValueError(f"Signal too short for 3-level wavelet denoising: N={arr.shape[1]}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Signal contains NaN or Inf values")

        mean = arr.mean(axis=1, keepdims=True)
        std = arr.std(axis=1, keepdims=True)
        scale = np.where(std < _EPS, 1.0, std).astype(np.float32)
        normed = (arr - mean) / scale

        x_tensor = torch.from_numpy(normed).unsqueeze(0).to(self.device, non_blocking=True)
        with torch.inference_mode():
            s1_norm = self.stage1(x_tensor)
            s2_norm, artifact_norm = self.stage2(s1_norm)
            # Single stacked GPU->CPU copy avoids 3 separate CUDA stream syncs.
            packed = torch.cat((s1_norm, s2_norm, artifact_norm), dim=0).cpu().numpy()

        s1_np = packed[0] * scale + mean
        s2_np = packed[1] * scale + mean
        artifact_np = packed[2] * scale

        raw_energy = float(np.mean((arr - mean) ** 2)) + _EPS
        s1_diff_energy = float(np.mean((arr - s1_np) ** 2))
        s1_energy = float(np.mean((s1_np - s1_np.mean(axis=1, keepdims=True)) ** 2)) + _EPS
        s2_artifact_energy = float(np.mean(artifact_np**2))

        stage1_noise_ratio = float(np.clip(s1_diff_energy / raw_energy, 0.0, 2.0))
        artifact_ratio = float(np.clip(s2_artifact_energy / s1_energy, 0.0, 2.0))
        stage2_artifact_flag = artifact_ratio > self.artifact_threshold

        # Normalize s2 on-device for direct zero-roundtrip handoff to ParallelScreeningEnsemble.
        s2_mean = s2_norm.mean(dim=2, keepdim=True)
        s2_std = s2_norm.std(dim=2, keepdim=True, unbiased=False).clamp_min(_EPS)
        s2_ready = (s2_norm - s2_mean) / s2_std

        result = DenoisedResult(
            stage1_out=s1_np.astype(np.float64),
            stage2_out=s2_np.astype(np.float64),
            rectified_out=np.abs(s2_np).astype(np.float64),
            stage1_noise_ratio=round(stage1_noise_ratio, 6),
            stage2_artifact_flag=stage2_artifact_flag,
            artifact_ratio=round(artifact_ratio, 6),
        )
        return result, s2_ready

    def denoise(self, signal_2ch: np.ndarray) -> DenoisedResult:
        """Condition a ``(2, N)`` EOG epoch and return both stage outputs."""
        result, _ = self.denoise_tensor(signal_2ch)
        return result
