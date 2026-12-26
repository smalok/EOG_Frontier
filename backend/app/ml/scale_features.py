"""Scale-preserving physiological features and physical validity gates for 2-ch EOG.

Strictly isolated inside ``backend/app/ml/`` (zero imports from ``training/`` or
``data/``) so offline training and live inference compute identical quantities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS: float = 1e-8

SCALE_FEATURE_NAMES: tuple[str, ...] = (
    "log1p_rms_h",
    "log1p_rms_v",
    "log1p_ptp_h",
    "log1p_ptp_v",
    "abs_corr_hv",
    "log_ratio_hv",
    "hf_ratio_h",
    "hf_ratio_v",
    "kurtosis_v_clipped",
)


def _excess_kurtosis(x: np.ndarray) -> float:
    xc = x - float(np.mean(x))
    var = float(np.mean(xc * xc))
    if var <= _EPS:
        return 0.0
    m4 = float(np.mean((xc * xc) ** 2))
    return float(np.clip((m4 / (var * var)) - 3.0, -3.0, 10.0))


def _hf_power_ratio(x: np.ndarray, sample_rate_sps: int) -> float:
    n = x.size
    if n < 8:
        return 0.0
    xc = x - float(np.mean(x))
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(xc * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / float(max(1, sample_rate_sps)))
    total_mask = (freqs >= 0.5) & (freqs <= 40.0)
    hf_mask = (freqs >= 15.0) & (freqs <= 40.0)
    total_p = float(np.sum(spec[total_mask]))
    if total_p <= _EPS:
        return 0.0
    return float(np.clip(float(np.sum(spec[hf_mask])) / total_p, 0.0, 1.0))


def extract_epoch_scale_features(
    signal_2ch: np.ndarray,
    *,
    sample_rate_sps: int = 250,
) -> np.ndarray:
    """Compute 9 scale-preserving physiological features from one ``(2, N)`` µV epoch."""
    arr = np.asarray(signal_2ch, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 2 or arr.shape[1] < 4:
        raise ValueError(f"Expected 2-channel epoch (2, N>=4), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Epoch contains NaN or Inf values")

    h = arr[0] - float(np.median(arr[0]))
    v = arr[1] - float(np.median(arr[1]))
    rms_h = float(np.sqrt(np.mean(h * h)))
    rms_v = float(np.sqrt(np.mean(v * v)))
    ptp_h = float(np.max(h) - np.min(h))
    ptp_v = float(np.max(v) - np.min(v))

    if rms_h > 1e-6 and rms_v > 1e-6:
        corr_hv = abs(float(np.corrcoef(h, v)[0, 1]))
        if not np.isfinite(corr_hv):
            corr_hv = 0.0
    else:
        corr_hv = 0.0

    ratio_hv = float(np.clip(np.log((rms_h + 1.0) / (rms_v + 1.0)), -4.0, 4.0))
    hf_h = _hf_power_ratio(h, sample_rate_sps)
    hf_v = _hf_power_ratio(v, sample_rate_sps)
    kurt_v = _excess_kurtosis(v)

    return np.asarray(
        [
            float(np.log1p(max(0.0, rms_h))),
            float(np.log1p(max(0.0, rms_v))),
            float(np.log1p(max(0.0, ptp_h))),
            float(np.log1p(max(0.0, ptp_v))),
            corr_hv,
            ratio_hv,
            hf_h,
            hf_v,
            kurt_v,
        ],
        dtype=np.float32,
    )


def extract_batch_scale_features(
    epochs_2ch: np.ndarray,
    *,
    sample_rate_sps: int = 250,
) -> np.ndarray:
    """Vectorized batch wrapper over ``(N, 2, L)`` returning ``(N, 9)`` float32."""
    arr = np.asarray(epochs_2ch, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1] != 2:
        raise ValueError(f"Expected (N, 2, L), got {arr.shape}")
    if arr.shape[0] == 0:
        return np.empty((0, len(SCALE_FEATURE_NAMES)), dtype=np.float32)
    return np.stack(
        [extract_epoch_scale_features(arr[i], sample_rate_sps=sample_rate_sps) for i in range(arr.shape[0])],
        axis=0,
    )


@dataclass(frozen=True, slots=True)
class EpochPhysicalValidity:
    """Unbiased physical validity check (rejects rail/flatline/NaN, NOT low-SNR fast waves)."""

    passed: bool
    is_saturated: bool
    is_flatline: bool
    reasons: list[str]


def assess_epoch_physical_validity(
    raw_2ch: np.ndarray,
    filtered_2ch: np.ndarray | None = None,
    *,
    lead_off_ok: bool = True,
    stage2_artifact_ratio: float = 0.0,
    max_raw_centered_uv: float = 50000.0,
    max_filtered_uv: float = 1500.0,
    min_std_uv: float = 0.5,
    max_artifact_ratio: float = 0.90,
) -> EpochPhysicalValidity:
    """Check physical electrode/ADC validity without slow-wave ``SNR >= 6 dB`` selection bias."""
    raw = np.asarray(raw_2ch, dtype=np.float64)
    reasons: list[str] = []
    if raw.ndim != 2 or raw.shape[0] != 2 or raw.shape[1] < 4:
        return EpochPhysicalValidity(False, False, True, ["Epoch shape invalid or too short."])
    if not np.all(np.isfinite(raw)):
        return EpochPhysicalValidity(False, True, False, ["Epoch contains non-finite values."])

    centered = raw - np.median(raw, axis=1, keepdims=True)
    raw_peak = float(np.max(np.abs(centered)))
    is_saturated = raw_peak > max_raw_centered_uv
    if is_saturated:
        reasons.append(f"Peak AC amplitude {raw_peak:.0f} uV exceeds {max_raw_centered_uv:.0f} uV limit.")

    ch_stds = np.std(raw, axis=1)
    ch_diffs = np.median(np.abs(np.diff(raw, axis=1)), axis=1)
    is_flatline = bool(np.min(ch_stds) < min_std_uv or np.min(ch_diffs) < 1e-3)
    if is_flatline:
        reasons.append(f"Flatline/disconnected channel detected (min std {float(np.min(ch_stds)):.2f} uV).")

    if filtered_2ch is not None:
        filt = np.asarray(filtered_2ch, dtype=np.float64)
        if not np.all(np.isfinite(filt)):
            is_saturated = True
            reasons.append("Filtered epoch contains non-finite values.")
        else:
            filt_peak = float(np.max(np.abs(filt)))
            if filt_peak > max_filtered_uv:
                is_saturated = True
                reasons.append(
                    f"Filtered peak {filt_peak:.0f} uV exceeds {max_filtered_uv:.0f} uV limit."
                )

    if not lead_off_ok:
        reasons.append("Active lead-off fault detected on EOG electrodes.")
    if stage2_artifact_ratio > max_artifact_ratio:
        reasons.append(
            f"Extreme Stage 2 artifact ratio ({stage2_artifact_ratio:.2f} > {max_artifact_ratio:.2f})."
        )

    passed = lead_off_ok and (not is_saturated) and (not is_flatline) and (
        stage2_artifact_ratio <= max_artifact_ratio
    )
    return EpochPhysicalValidity(
        passed=passed,
        is_saturated=is_saturated,
        is_flatline=is_flatline,
        reasons=reasons,
    )
