"""Biophysically grounded MS oculomotor biomarker synthesis (offline training only).

Synthesizes Multiple Sclerosis (MS) candidate positive epochs from real healthy
public 2-channel EOG/PSG recordings based on published oculomotor biomarkers
(PMC12891262 / arXiv:2506.08517v1):

1. Internuclear ophthalmoplegia (INO): asymmetric causal slowing & attenuation
   of horizontal adducting saccadic deflections on H-EOG (CH1).
2. Nystagmus oscillations: 2-6 Hz pendular sinusoidal or asymmetric sawtooth
   oscillations on H-EOG with a milder vertical coupling on V-EOG (CH2).
3. Disconjugate gaze / skew: inter-channel timing lag (4-20 ms at 250 SPS) and
   amplitude ratio asymmetry between H-EOG and V-EOG.

Matched mild parametric augmentation and identical 0.5-40 Hz bandpass + 50 Hz
notch conditioning are applied to BOTH healthy and synthetic MS epochs to
prevent trivial added-noise or aliasing shortcuts.

Strictly offline: NEVER import from ``backend/app/ml/``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sawtooth, sosfiltfilt

_EPS: float = 1e-8


def apply_offline_conditioning(
    sig_2ch: np.ndarray,
    *,
    sps: int = 250,
    lowcut_hz: float = 0.5,
    highcut_hz: float = 40.0,
    notch_hz: float | None = 50.0,
) -> np.ndarray:
    """Apply offline 4th-order Butterworth bandpass + notch matching preprocessing."""
    arr = np.asarray(sig_2ch, dtype=np.float64)
    nyquist = 0.5 * float(sps)
    eff_low = max(lowcut_hz, 0.01)
    eff_high = min(highcut_hz, nyquist * 0.98)
    sos = butter(4, [eff_low, eff_high], btype="bandpass", fs=float(sps), output="sos")
    out = np.asarray(sosfiltfilt(sos, arr, axis=-1), dtype=np.float64)
    if notch_hz is not None and 0.0 < notch_hz < nyquist - 1.0:
        b_n, a_n = iirnotch(w0=notch_hz, Q=30.0, fs=float(sps))
        out = np.asarray(filtfilt(b_n, a_n, out, axis=-1), dtype=np.float64)
    return out


def _apply_ino_slowing(
    h_sig: np.ndarray,
    *,
    adduct_side: int,
    attenuation: float,
    slow_alpha: float,
) -> np.ndarray:
    """Asymmetrically slow and attenuate adducting horizontal velocity phases."""
    n = h_sig.shape[0]
    vel = np.diff(h_sig, prepend=h_sig[0])
    out = np.empty_like(h_sig)
    out[0] = h_sig[0]
    side = 1.0 if adduct_side >= 0 else -1.0

    for idx in range(1, n):
        dv = vel[idx]
        if side * dv > 0.0:
            # Adducting direction: slowed rise and attenuated amplitude gain.
            step = dv * attenuation
            out[idx] = slow_alpha * out[idx - 1] + (1.0 - slow_alpha) * (out[idx - 1] + step)
        else:
            # Abducting direction preserves near-normal velocity.
            out[idx] = out[idx - 1] + dv * 0.98

    # Remove residual DC drift introduced by asymmetric integration while keeping slope shape.
    out = out - np.mean(out) + np.mean(h_sig)
    return out


def _shift_with_edge_pad(sig: np.ndarray, lag_samples: int) -> np.ndarray:
    """Shift 1D signal by ``lag_samples`` using edge replication (no circular wrap jump)."""
    n = sig.shape[0]
    if lag_samples == 0 or n <= 1:
        return sig.copy()
    if lag_samples > 0:
        lag = min(lag_samples, n - 1)
        return np.concatenate((np.full(lag, sig[0]), sig[:-lag]))
    lag = min(-lag_samples, n - 1)
    return np.concatenate((sig[lag:], np.full(lag, sig[-1])))


def _add_matched_jitter(
    sig_2ch: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply subtle identical parametric jitter to BOTH healthy and MS epochs."""
    gain = rng.uniform(0.90, 1.10, size=(2, 1))
    out = sig_2ch * gain
    std = np.maximum(np.std(out, axis=-1, keepdims=True), _EPS)
    noise_level = float(rng.uniform(0.04, 0.10))
    out = out + rng.normal(0.0, 1.0, size=out.shape) * (std * noise_level)
    shift = int(rng.integers(-4, 5))
    if shift != 0:
        out = np.roll(out, shift=shift, axis=-1)
    return out


def augment_healthy_epoch(
    healthy_2ch: np.ndarray,
    *,
    rng: np.random.Generator,
    sps: int = 250,
    notch_hz: float | None = 50.0,
    apply_filter: bool = True,
) -> np.ndarray:
    """Return a jitter-matched, consistently conditioned healthy control epoch."""
    arr = np.asarray(healthy_2ch, dtype=np.float64)
    out = _add_matched_jitter(arr, rng)
    if apply_filter:
        out = apply_offline_conditioning(out, sps=sps, notch_hz=notch_hz)
    return out.astype(np.float32)


def synthesize_ms_epoch(
    healthy_2ch: np.ndarray,
    *,
    rng: np.random.Generator,
    sps: int = 250,
    adduct_side: int | None = None,
    notch_hz: float | None = 50.0,
    apply_filter: bool = True,
) -> np.ndarray:
    """Synthesize a biophysically grounded MS candidate epoch from a healthy epoch.

    Returns ``float32`` array of shape ``(2, N)`` in microvolts (µV).
    """
    arr = np.asarray(healthy_2ch, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError(f"Expected healthy_2ch shape (2, N), got {arr.shape}")
    n_samples = arr.shape[1]
    t = np.arange(n_samples, dtype=np.float64) / float(sps)

    h = arr[0].copy()
    v = arr[1].copy()
    h_std = max(float(np.std(h)), 1.0)
    v_std = max(float(np.std(v)), 1.0)

    # 1. INO: asymmetric slowing & attenuation of adducting horizontal saccades.
    side = int(rng.choice([-1, 1])) if adduct_side is None else adduct_side
    ino_atten = float(rng.uniform(0.35, 0.65))
    ino_alpha = float(rng.uniform(0.35, 0.70))
    h = _apply_ino_slowing(h, adduct_side=side, attenuation=ino_atten, slow_alpha=ino_alpha)

    # 2. Nystagmus: 2-6 Hz pendular or asymmetric jerk (sawtooth) oscillations.
    freq_hz = float(rng.uniform(2.0, 6.0))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    osc_type = str(rng.choice(["pendular", "sawtooth"]))
    if osc_type == "pendular":
        osc = np.sin(2.0 * math.pi * freq_hz * t + phase)
    else:
        width = 0.15 if side >= 0 else 0.85
        osc = sawtooth(2.0 * math.pi * freq_hz * t + phase, width=width)

    # Smooth burst envelope covering 45-100% of the epoch.
    env_frac = float(rng.uniform(0.45, 1.0))
    env_len = max(16, int(round(env_frac * n_samples)))
    env_start = int(rng.integers(0, max(1, n_samples - env_len + 1)))
    envelope = np.zeros(n_samples, dtype=np.float64)
    taper = np.hanning(env_len)
    envelope[env_start : env_start + env_len] = np.clip(taper * 1.4, 0.0, 1.0)

    nyst_amp_h = float(rng.uniform(0.25, 0.85)) * h_std
    nyst_coupling_v = float(rng.uniform(0.10, 0.35))
    h = h + envelope * nyst_amp_h * osc
    v = v + envelope * (nyst_amp_h * nyst_coupling_v * (v_std / h_std)) * osc

    # 3. Disconjugate gaze / skew: inter-channel lag (4-20 ms) + amplitude asymmetry.
    lag = int(rng.integers(1, 6)) * int(rng.choice([-1, 1]))
    v = _shift_with_edge_pad(v, lag_samples=lag)
    skew_ratio = float(rng.uniform(0.72, 1.28))
    h = h * skew_ratio
    v = v * (1.0 / math.sqrt(skew_ratio))

    combined = np.stack((h, v), axis=0)
    combined = _add_matched_jitter(combined, rng)
    if apply_filter:
        combined = apply_offline_conditioning(combined, sps=sps, notch_hz=notch_hz)
    return combined.astype(np.float32)
