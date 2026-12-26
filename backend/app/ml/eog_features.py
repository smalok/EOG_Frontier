"""Pure NumPy/SciPy full-window EOG feature extraction (zero training/ imports)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.signal import find_peaks


@dataclass(frozen=True)
class EogWindowFeatures:
    """Physiological & signal-quality metrics computed over a full EOG session window."""

    h_eog_pp_uv: float
    v_eog_pp_uv: float
    h_eog_rms_uv: float
    v_eog_rms_uv: float
    blink_count: int
    blink_rate_per_min: float
    saccade_count: int
    saccade_mean_peak_velocity_uv_s: float
    saccade_mean_amplitude_uv: float
    mean_snr_db: float
    mean_baseline_drift_uv: float
    valid_epoch_pct: float
    sample_rate_sps: int
    filter_bandpass_hz: list[float]
    notch_hz: int | None
    total_samples: int
    duration_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _robust_sigma(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    return float(1.4826 * mad)


def extract_eog_features(
    *,
    h_eog_uv: np.ndarray,
    v_eog_uv: np.ndarray,
    sample_rate_sps: int,
    mean_snr_db: float,
    mean_baseline_drift_uv: float,
    valid_epoch_pct: float,
    filter_bandpass_hz: list[float] | None = None,
    notch_hz: int | None = 50,
) -> EogWindowFeatures:
    """Extract amplitude, blink, saccade, and quality metrics from concatenated denoised EOG."""
    h = np.asarray(h_eog_uv, dtype=np.float64).reshape(-1)
    v = np.asarray(v_eog_uv, dtype=np.float64).reshape(-1)
    n = int(min(h.size, v.size))
    h = h[:n]
    v = v[:n]
    sps = max(1, int(sample_rate_sps))
    duration_s = float(n) / float(sps)
    bp = list(filter_bandpass_hz) if filter_bandpass_hz else [0.5, 40.0]

    if n < 4 or not (np.all(np.isfinite(h)) and np.all(np.isfinite(v))):
        h = np.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
        v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    if n < 4:
        return EogWindowFeatures(
            h_eog_pp_uv=0.0,
            v_eog_pp_uv=0.0,
            h_eog_rms_uv=0.0,
            v_eog_rms_uv=0.0,
            blink_count=0,
            blink_rate_per_min=0.0,
            saccade_count=0,
            saccade_mean_peak_velocity_uv_s=0.0,
            saccade_mean_amplitude_uv=0.0,
            mean_snr_db=round(float(mean_snr_db), 3),
            mean_baseline_drift_uv=round(float(mean_baseline_drift_uv), 3),
            valid_epoch_pct=round(float(valid_epoch_pct), 2),
            sample_rate_sps=sps,
            filter_bandpass_hz=bp,
            notch_hz=notch_hz,
            total_samples=n,
            duration_seconds=round(duration_s, 3),
        )

    h_centered = h - float(np.median(h))
    v_centered = v - float(np.median(v))
    h_pp = float(np.max(h) - np.min(h))
    v_pp = float(np.max(v) - np.min(v))
    h_rms = float(np.sqrt(np.mean(h_centered**2)))
    v_rms = float(np.sqrt(np.mean(v_centered**2)))

    # Blink detection on rectified V-EOG (polarity-agnostic for electrode inversion).
    v_abs = np.abs(v_centered)
    v_sigma = _robust_sigma(v_centered)
    blink_height = max(80.0, 3.0 * v_sigma)
    blink_distance = max(1, int(round(0.35 * sps)))
    blink_min_w = max(1.0, 0.04 * sps)
    blink_max_w = max(blink_min_w + 1.0, 0.65 * sps)
    blink_peaks, _ = find_peaks(
        v_abs,
        height=blink_height,
        prominence=60.0,
        distance=blink_distance,
        width=(blink_min_w, blink_max_w),
    )
    blink_count = int(len(blink_peaks))
    blink_rate = (float(blink_count) / duration_s) * 60.0 if duration_s > 0.0 else 0.0

    # Saccade detection on smoothed horizontal velocity |d(H-EOG)/dt| (uV/s).
    kernel_len = max(3, int(round(0.02 * sps)) | 1)
    kernel = np.ones(kernel_len, dtype=np.float64) / float(kernel_len)
    h_smooth = np.convolve(h_centered, kernel, mode="same")
    vel = np.abs(np.gradient(h_smooth) * float(sps))
    vel_sigma = _robust_sigma(vel)
    vel_threshold = max(200.0, float(np.median(vel)) + 3.5 * vel_sigma)
    sacc_distance = max(1, int(round(0.15 * sps)))
    sacc_peaks, _ = find_peaks(
        vel,
        height=vel_threshold,
        prominence=120.0,
        distance=sacc_distance,
    )
    sacc_count = int(len(sacc_peaks))
    if sacc_count > 0:
        mean_peak_vel = float(np.mean(vel[sacc_peaks]))
        half_win = max(2, int(round(0.08 * sps)))
        amps = [
            float(abs(h_smooth[min(n - 1, p + half_win)] - h_smooth[max(0, p - half_win)]))
            for p in sacc_peaks
        ]
        mean_amp = float(np.mean(amps))
    else:
        mean_peak_vel = 0.0
        mean_amp = 0.0

    return EogWindowFeatures(
        h_eog_pp_uv=round(h_pp, 2),
        v_eog_pp_uv=round(v_pp, 2),
        h_eog_rms_uv=round(h_rms, 2),
        v_eog_rms_uv=round(v_rms, 2),
        blink_count=blink_count,
        blink_rate_per_min=round(blink_rate, 2),
        saccade_count=sacc_count,
        saccade_mean_peak_velocity_uv_s=round(mean_peak_vel, 2),
        saccade_mean_amplitude_uv=round(mean_amp, 2),
        mean_snr_db=round(float(mean_snr_db), 3),
        mean_baseline_drift_uv=round(float(mean_baseline_drift_uv), 3),
        valid_epoch_pct=round(float(valid_epoch_pct), 2),
        sample_rate_sps=sps,
        filter_bandpass_hz=bp,
        notch_hz=notch_hz,
        total_samples=n,
        duration_seconds=round(duration_s, 3),
    )
