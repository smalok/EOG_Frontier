"""Auxiliary EMG muscle fatigue analysis metrics (strictly separate from EOG screening).

Computes full-wave rectification, MAV, RMS, zero crossings, Welch PSD,
Mean Frequency (MNF), Median Frequency (MDF), Peak PSD frequency, and a
normalized fatigue index in ``[0, 1]`` where higher values reflect downward
spectral compression.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import welch

from .ads1299_protocol import DEFAULT_SAMPLE_RATE_SPS

_EPS: float = 1e-12


@dataclass(frozen=True, slots=True)
class EmgFatigueMetrics:
    """Time- and frequency-domain EMG fatigue summary metrics."""

    rectified_samples: list[float]
    mav: float
    rms: float
    zero_crossings: int
    mnf_hz: float
    mdf_hz: float
    peak_psd_hz: float
    fatigue_index: float
    sample_rate_sps: int


def compute_emg_fatigue_metrics(
    raw_emg: np.ndarray,
    sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
) -> EmgFatigueMetrics:
    """Compute time/spectral EMG fatigue indicators safely for any 1D array."""
    if sample_rate_sps <= 0:
        raise ValueError(f"sample_rate_sps must be positive, got {sample_rate_sps}")

    sig = np.asarray(raw_emg, dtype=np.float64).reshape(-1)
    if sig.size == 0:
        raise ValueError("raw_emg array must not be empty")
    if not np.all(np.isfinite(sig)):
        raise ValueError("raw_emg contains NaN or Inf values")

    centered = sig - float(np.mean(sig))
    rectified = np.abs(sig)
    mav = float(np.mean(rectified))
    rms = float(np.sqrt(np.mean(sig**2)))

    signs = np.sign(centered)
    nonzero_signs = signs[signs != 0]
    zero_crossings = (
        int(np.sum(nonzero_signs[:-1] * nonzero_signs[1:] < 0))
        if nonzero_signs.size >= 2
        else 0
    )

    if sig.size < 4 or float(np.var(centered)) <= _EPS:
        return EmgFatigueMetrics(
            rectified_samples=[round(float(v), 6) for v in rectified],
            mav=round(mav, 6),
            rms=round(rms, 6),
            zero_crossings=zero_crossings,
            mnf_hz=0.0,
            mdf_hz=0.0,
            peak_psd_hz=0.0,
            fatigue_index=0.0,
            sample_rate_sps=sample_rate_sps,
        )

    nperseg = min(256, sig.size)
    freqs, psd = welch(centered, fs=float(sample_rate_sps), nperseg=nperseg)
    total_psd = float(np.sum(psd))

    if total_psd <= _EPS:
        mnf_hz = 0.0
        mdf_hz = 0.0
        peak_psd_hz = 0.0
    else:
        mnf_hz = float(np.sum(freqs * psd) / total_psd)
        cdf = np.cumsum(psd) / total_psd
        mdf_idx = int(np.searchsorted(cdf, 0.5))
        mdf_idx = min(mdf_idx, freqs.size - 1)
        mdf_hz = float(freqs[mdf_idx])
        peak_psd_hz = float(freqs[int(np.argmax(psd))])

    nyquist = max(0.5 * float(sample_rate_sps), _EPS)
    fatigue_index = float(np.clip(1.0 - (mdf_hz / nyquist), 0.0, 1.0))

    return EmgFatigueMetrics(
        rectified_samples=[round(float(v), 6) for v in rectified],
        mav=round(mav, 6),
        rms=round(rms, 6),
        zero_crossings=zero_crossings,
        mnf_hz=round(mnf_hz, 4),
        mdf_hz=round(mdf_hz, 4),
        peak_psd_hz=round(peak_psd_hz, 4),
        fatigue_index=round(fatigue_index, 6),
        sample_rate_sps=sample_rate_sps,
    )
