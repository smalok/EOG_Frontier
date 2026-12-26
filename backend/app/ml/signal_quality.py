"""Signal quality auditing for 2-channel H-EOG/V-EOG screening epochs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, filtfilt

from .ads1299_protocol import DEFAULT_SAMPLE_RATE_SPS

_EPS: float = 1e-12


def _validate_2ch_signal(signal_2ch: np.ndarray) -> np.ndarray:
    """Validate shape (2, N) and finiteness, returning float64 array."""
    arr = np.asarray(signal_2ch, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError(f"Expected 2-channel signal with shape (2, N), got {arr.shape}")
    if arr.shape[1] < 4:
        raise ValueError(f"Signal epoch too short for quality audit: N={arr.shape[1]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Signal contains NaN or Inf values")
    return arr


@dataclass(frozen=True, slots=True)
class SignalQualityReport:
    """Quantitative signal quality gate report for one 2-channel EOG epoch."""

    snr_db: float
    baseline_drift_uv: float
    impedance_ok: bool
    lead_off_ok: bool
    stage2_artifact_flag: bool
    passed: bool
    reasons: list[str]


class SignalQualityAuditor:
    """Audits SNR, linear baseline wander, lead-off state, and artifact flags."""

    def __init__(self, min_snr_db: float = 6.0, max_drift_uv: float = 500.0) -> None:
        self.min_snr_db = float(min_snr_db)
        self.max_drift_uv = float(max_drift_uv)

    def _estimate_snr_db(self, arr: np.ndarray, sample_rate_sps: int) -> float:
        """Estimate in-band EOG SNR (0.5-15 Hz signal vs residual high-freq noise)."""
        nyquist = 0.5 * float(sample_rate_sps)
        low_cut = min(0.5 / nyquist, 0.45)
        high_cut = min(15.0 / nyquist, 0.90)
        n_samples = arr.shape[1]

        if high_cut <= low_cut or n_samples < 18:
            centered = arr - np.mean(arr, axis=1, keepdims=True)
            total_power = float(np.mean(centered**2))
            if total_power <= _EPS:
                return -100.0
            diff_noise_power = float(np.mean(np.diff(centered, axis=1) ** 2)) / 2.0
            sig_power = max(total_power - diff_noise_power, _EPS)
            noise_power = max(diff_noise_power, _EPS)
            return float(np.clip(10.0 * np.log10(sig_power / noise_power), -100.0, 100.0))

        sos_b, sos_a = butter(2, [low_cut, high_cut], btype="bandpass")
        padlen = min(3 * (max(len(sos_a), len(sos_b)) - 1), n_samples - 1)
        sig_band = filtfilt(sos_b, sos_a, arr, axis=1, padlen=padlen)
        centered = arr - np.mean(arr, axis=1, keepdims=True)
        noise_resid = centered - sig_band

        sig_power = float(np.mean(sig_band**2))
        noise_power = float(np.mean(noise_resid**2))
        if sig_power <= _EPS:
            return -100.0
        if noise_power <= _EPS:
            return 60.0
        return float(np.clip(10.0 * np.log10(sig_power / noise_power), -100.0, 100.0))

    def _estimate_baseline_drift_uv(self, arr: np.ndarray) -> float:
        """Compute maximum peak-to-peak linear trend drift across H-EOG & V-EOG."""
        n_samples = arr.shape[1]
        t = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
        t_centered = t - 0.5
        denom = float(np.dot(t_centered, t_centered))
        if denom <= _EPS:
            return 0.0
        max_drift = 0.0
        for ch_idx in range(2):
            y = arr[ch_idx] - np.mean(arr[ch_idx])
            slope = float(np.dot(t_centered, y) / denom)
            max_drift = max(max_drift, abs(slope))
        return float(max_drift)

    def audit(
        self,
        signal_2ch: np.ndarray,
        sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
        lead_off_ok: bool = True,
        stage2_artifact_flag: bool = False,
    ) -> SignalQualityReport:
        """Run all signal quality checks and return a structured report."""
        if sample_rate_sps <= 0:
            raise ValueError(f"sample_rate_sps must be positive, got {sample_rate_sps}")
        arr = _validate_2ch_signal(signal_2ch)

        snr_db = self._estimate_snr_db(arr, sample_rate_sps=sample_rate_sps)
        baseline_drift_uv = self._estimate_baseline_drift_uv(arr)
        reasons: list[str] = []

        if not lead_off_ok:
            reasons.append("Lead-off fault detected on active EOG electrode(s)")
        if snr_db < self.min_snr_db:
            reasons.append(f"SNR {snr_db:.2f} dB below minimum threshold {self.min_snr_db:.2f} dB")
        if baseline_drift_uv > self.max_drift_uv:
            reasons.append(
                f"Baseline drift {baseline_drift_uv:.1f} uV exceeds limit {self.max_drift_uv:.1f} uV"
            )
        if stage2_artifact_flag:
            reasons.append("Stage 2 wavelet denoiser flagged severe blink/EMG artifact")

        impedance_ok = lead_off_ok and (baseline_drift_uv <= self.max_drift_uv)
        passed = (
            lead_off_ok
            and (snr_db >= self.min_snr_db)
            and (baseline_drift_uv <= self.max_drift_uv)
            and (not stage2_artifact_flag)
        )

        return SignalQualityReport(
            snr_db=round(snr_db, 4),
            baseline_drift_uv=round(baseline_drift_uv, 4),
            impedance_ok=impedance_ok,
            lead_off_ok=lead_off_ok,
            stage2_artifact_flag=stage2_artifact_flag,
            passed=passed,
            reasons=reasons,
        )
