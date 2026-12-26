"""Causal real-time pre-filtering for 2-channel H-EOG / V-EOG epochs.

Matches offline training conditioning parameters at 250 SPS (4th-order
Butterworth 0.5-40.0 Hz bandpass + 50/60 Hz IIR notch, Q=30.0) using strictly
causal forward-only filtering (``scipy.signal.sosfilt``) with zero lookahead
leakage and DC-steady-state initial conditions derived solely from sample ``t=0``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos

from .ads1299_protocol import DEFAULT_SAMPLE_RATE_SPS

DEFAULT_LOWCUT_HZ: float = 0.5
DEFAULT_HIGHCUT_HZ: float = 40.0
DEFAULT_NOTCH_HZ: int = 50
DEFAULT_NOTCH_Q: float = 30.0
SUPPORTED_NOTCH_FREQS_HZ: frozenset[int] = frozenset({50, 60})


@dataclass(frozen=True, slots=True)
class PrefilterConfig:
    """Immutable metadata describing active causal EOG pre-filter settings."""

    enabled: bool
    sample_rate_sps: int
    lowcut_hz: float
    highcut_hz: float
    notch_hz: int | None
    notch_q: float
    causal: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "sample_rate_sps": self.sample_rate_sps,
            "bandpass_hz": [self.lowcut_hz, self.highcut_hz],
            "notch_hz": self.notch_hz,
            "notch_q": self.notch_q,
            "causal": self.causal,
        }


class CausalEogPrefilter:
    """Strictly causal SOS Butterworth bandpass + configurable 50/60 Hz notch."""

    def __init__(
        self,
        sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
        *,
        lowcut_hz: float = DEFAULT_LOWCUT_HZ,
        highcut_hz: float = DEFAULT_HIGHCUT_HZ,
        notch_hz: int | None = DEFAULT_NOTCH_HZ,
        notch_q: float = DEFAULT_NOTCH_Q,
        enabled: bool = True,
    ) -> None:
        if sample_rate_sps <= 0:
            raise ValueError(f"sample_rate_sps must be positive, got {sample_rate_sps}")
        nyquist = 0.5 * float(sample_rate_sps)
        eff_low = max(float(lowcut_hz), 0.01)
        eff_high = min(float(highcut_hz), nyquist * 0.98)
        if eff_low >= eff_high:
            raise ValueError(
                f"Invalid bandpass [{eff_low}, {eff_high}] for sample_rate_sps={sample_rate_sps}"
            )
        if notch_hz is not None and notch_hz not in SUPPORTED_NOTCH_FREQS_HZ:
            raise ValueError(
                f"Unsupported notch_hz={notch_hz}; expected 50, 60, or None."
            )
        if notch_q <= 0.0:
            raise ValueError(f"notch_q must be positive, got {notch_q}")

        self.sample_rate_sps = int(sample_rate_sps)
        self.lowcut_hz = eff_low
        self.highcut_hz = eff_high
        self.notch_hz = notch_hz
        self.notch_q = float(notch_q)
        self.enabled = bool(enabled)

        self._bp_sos: np.ndarray = np.asarray(
            butter(4, [eff_low, eff_high], btype="bandpass", fs=sample_rate_sps, output="sos"),
            dtype=np.float64,
        )
        self._bp_zi_unit: np.ndarray = np.asarray(sosfilt_zi(self._bp_sos), dtype=np.float64)

        self._notch_sos: np.ndarray | None = None
        self._notch_zi_unit: np.ndarray | None = None
        if notch_hz is not None and 0.0 < float(notch_hz) < nyquist - 1.0:
            b_n, a_n = iirnotch(w0=float(notch_hz), Q=self.notch_q, fs=float(sample_rate_sps))
            self._notch_sos = np.asarray(tf2sos(b_n, a_n), dtype=np.float64)
            self._notch_zi_unit = np.asarray(sosfilt_zi(self._notch_sos), dtype=np.float64)

    @property
    def config(self) -> PrefilterConfig:
        """Return immutable filter configuration metadata."""
        return PrefilterConfig(
            enabled=self.enabled,
            sample_rate_sps=self.sample_rate_sps,
            lowcut_hz=self.lowcut_hz,
            highcut_hz=self.highcut_hz,
            notch_hz=self.notch_hz,
            notch_q=self.notch_q,
            causal=True,
        )

    def _causal_sos_apply(
        self,
        sos: np.ndarray,
        zi_unit: np.ndarray,
        arr: np.ndarray,
        zi_state: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run causal ``sosfilt`` along axis 1 initialized solely from ``arr[:, 0]``."""
        # Initialize strictly from t=0 (zero lookahead): shape (n_sections, n_channels, 2).
        zi = np.einsum("ij,c->icj", zi_unit, arr[:, 0]) if zi_state is None else zi_state
        filtered, zf = sosfilt(sos, arr, axis=1, zi=zi)
        return np.asarray(filtered, dtype=np.float64), np.asarray(zf, dtype=np.float64)

    def apply(self, signal_2ch: np.ndarray) -> np.ndarray:
        """Filter a ``(2, N)`` epoch causally before ``TwoStageDenoiser``."""
        arr = np.asarray(signal_2ch, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != 2:
            raise ValueError(f"Expected 2-channel signal shape (2, N), got {arr.shape}")
        if arr.shape[1] == 0:
            return arr.copy()
        if not np.all(np.isfinite(arr)):
            raise ValueError("Signal contains NaN or Inf values")
        if not self.enabled:
            return arr.copy()

        out, _ = self._causal_sos_apply(self._bp_sos, self._bp_zi_unit, arr)
        if self._notch_sos is not None and self._notch_zi_unit is not None:
            out, _ = self._causal_sos_apply(self._notch_sos, self._notch_zi_unit, out)

        if not np.all(np.isfinite(out)):
            raise RuntimeError("Causal pre-filter produced non-finite values")
        return out

    def apply_offline(self, signal_2ch: np.ndarray) -> np.ndarray:
        """Remove per-channel median DC and warm up causally on a period-aligned prefix.

        Designed for Stage 2 full-window offline analysis (live-captured or uploaded
        recordings) where electrode DC offsets and large 50/60 Hz mains waves would
        otherwise excite a multi-second startup transient from sample ``t=0``. When a
        notch frequency is enabled, tiles an exact integer number of notch cycles
        (``Fraction(fs, notch_hz).numerator`` samples: 5 @ 50 Hz / 25 @ 60 Hz for 250 SPS)
        so arbitrary mains phase and harmonics stay continuous across ``t=0`` without
        inducing reflection ringing. Applies a 2-stage notch for deep mains rejection
        (e.g. >50 dB on 50.08 Hz).
        """
        arr = np.asarray(signal_2ch, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != 2:
            raise ValueError(f"Expected 2-channel signal shape (2, N), got {arr.shape}")
        if arr.shape[1] == 0:
            return arr.copy()
        if not np.all(np.isfinite(arr)):
            raise ValueError("Signal contains NaN or Inf values")
        if not self.enabled:
            return arr.copy()

        dc_med = np.median(arr, axis=1, keepdims=True)
        centered = arr - dc_med
        n = centered.shape[1]
        pad_n = min(n - 1, self.sample_rate_sps * 3)
        if pad_n > 0:
            if self.notch_hz is not None:
                period_samples = Fraction(self.sample_rate_sps, int(self.notch_hz)).numerator
                if 0 < period_samples <= n:
                    reps = (pad_n + period_samples - 1) // period_samples
                    prefix = np.tile(centered[:, :period_samples], (1, reps))[:, -pad_n:]
                else:
                    prefix = centered[:, pad_n:0:-1]
            else:
                prefix = centered[:, pad_n:0:-1]
            ext = np.concatenate((prefix, centered), axis=1)
        else:
            ext = centered

        zero_bp = np.zeros((self._bp_sos.shape[0], 2, 2), dtype=np.float64)
        out, _ = self._causal_sos_apply(self._bp_sos, self._bp_zi_unit, ext, zi_state=zero_bp)
        if self._notch_sos is not None and self._notch_zi_unit is not None:
            zero_n = np.zeros((self._notch_sos.shape[0], 2, 2), dtype=np.float64)
            out, _ = self._causal_sos_apply(
                self._notch_sos, self._notch_zi_unit, out, zi_state=zero_n
            )
            out, _ = self._causal_sos_apply(
                self._notch_sos, self._notch_zi_unit, out, zi_state=zero_n
            )

        trimmed = out[:, pad_n:]
        if not np.all(np.isfinite(trimmed)):
            raise RuntimeError("Offline pre-filter produced non-finite values")
        return trimmed

    def apply_streaming(
        self,
        signal_2ch: np.ndarray,
        *,
        zi_bp: np.ndarray | None = None,
        zi_notch: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Stateful causal streaming variant preserving IIR state across chunks."""
        arr = np.asarray(signal_2ch, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != 2:
            raise ValueError(f"Expected 2-channel signal shape (2, N), got {arr.shape}")
        if arr.shape[1] == 0:
            return arr.copy(), zi_bp, zi_notch
        if not np.all(np.isfinite(arr)):
            raise ValueError("Signal contains NaN or Inf values")
        if not self.enabled:
            return arr.copy(), zi_bp, zi_notch

        out, next_bp = self._causal_sos_apply(self._bp_sos, self._bp_zi_unit, arr, zi_state=zi_bp)
        next_notch: np.ndarray | None = zi_notch
        if self._notch_sos is not None and self._notch_zi_unit is not None:
            out, next_notch = self._causal_sos_apply(
                self._notch_sos, self._notch_zi_unit, out, zi_state=zi_notch
            )
        if not np.all(np.isfinite(out)):
            raise RuntimeError("Causal streaming pre-filter produced non-finite values")
        return out, next_bp, next_notch
