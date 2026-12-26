"""Safe parser, unit normalizer, and 250 SPS resampler for uploaded 2-channel EOG files."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import re
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample, resample_poly

TARGET_SAMPLE_RATE_SPS: int = 250
MIN_SAMPLES: int = 64
MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024
MAX_RESAMPLED_SAMPLES: int = TARGET_SAMPLE_RATE_SPS * 60 * 30  # 30 minutes max

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".npz", ".csv", ".txt", ".npy", ".edf")

_UNIT_SCALE: dict[str, float] = {
    "uv": 1.0,
    "µv": 1.0,
    "μv": 1.0,
    "mv": 1000.0,
    "v": 1_000_000.0,
}

_TIME_COL_HINTS = ("sample_index", "index", "sample", "idx", "timestamp", "time", "ms", "sec", "t")
_HEOG_COL_HINTS = ("h_eog", "heog", "eog_h", "horizontal", "ch1", "ch_1", "in1", "loc")
_VEOG_COL_HINTS = ("v_eog", "veog", "eog_v", "vertical", "ch2", "ch_2", "in2", "roc")


@dataclass(frozen=True)
class ParsedEogUpload:
    """Normalized 2-channel ``(2, N)`` float64 microvolt array locked to 250 SPS."""

    h_eog_uv: list[float]
    v_eog_uv: list[float]
    sample_rate_sps: int
    source_sample_rate_sps: float
    source_format: str
    unit_applied: str
    original_filename: str
    metadata: dict[str, Any]


def _normalize_unit(unit: str) -> tuple[str, float]:
    key = (unit or "uv").strip().lower()
    if key not in _UNIT_SCALE:
        raise ValueError(f"Unsupported unit '{unit}'. Choose one of: uV, mV, V.")
    canonical = "uv" if key in ("uv", "µv", "μv") else key
    return canonical, _UNIT_SCALE[key]


def _to_2_by_n(arr: np.ndarray, *, source_name: str) -> np.ndarray:
    if arr.ndim != 2:
        raise ValueError(f"{source_name} must be a 2-D array of 2 channels, got shape {arr.shape}.")
    if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"{source_name} must contain numeric values, got dtype {arr.dtype}.")
    out = np.asarray(arr, dtype=np.float64)
    if out.shape[0] == 2:
        return out
    if out.shape[1] == 2:
        return out.T
    raise ValueError(
        f"Expected exactly 2 EOG channels ((2, N) or (N, 2)), got shape {out.shape}."
    )


def _extract_scalar_float(val: Any) -> float | None:
    try:
        arr = np.asarray(val)
        if arr.size == 1:
            num = float(arr.reshape(-1)[0])
            if np.isfinite(num) and num > 0.0:
                return num
    except (TypeError, ValueError):
        return None
    return None


def _resample_to_250(sig_2ch: np.ndarray, src_sps: float) -> np.ndarray:
    if src_sps <= 0.0 or not np.isfinite(src_sps):
        raise ValueError(f"Sample rate must be positive and finite, got {src_sps}.")
    if abs(src_sps - float(TARGET_SAMPLE_RATE_SPS)) <= 0.1:
        return sig_2ch
    if src_sps < 20.0 or src_sps > 10000.0:
        raise ValueError(
            f"Source sample rate {src_sps} Hz is outside supported range (20–10000 Hz)."
        )

    expected_n = int(round(sig_2ch.shape[1] * float(TARGET_SAMPLE_RATE_SPS) / src_sps))
    if expected_n > MAX_RESAMPLED_SAMPLES:
        raise ValueError("Uploaded recording exceeds maximum supported duration (30 minutes).")

    int_src = int(round(src_sps))
    if abs(src_sps - float(int_src)) <= 0.05:
        frac = Fraction(TARGET_SAMPLE_RATE_SPS, int_src).limit_denominator(200)
        resampled = resample_poly(sig_2ch, frac.numerator, frac.denominator, axis=1)
        return np.asarray(resampled, dtype=np.float64)

    resampled = resample(sig_2ch, max(1, expected_n), axis=1)
    return np.asarray(resampled, dtype=np.float64)


def _is_float_token(tok: str) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _match_hint(name: str, hints: tuple[str, ...]) -> bool:
    low = name.strip().lower()
    return any(h in low for h in hints)


def _select_csv_signal_columns(
    header: list[str] | None, rows: list[list[float]]
) -> tuple[int, int]:
    ncols = len(rows[0])
    if header is not None and len(header) == ncols:
        h_idx = next((i for i, col in enumerate(header) if _match_hint(col, _HEOG_COL_HINTS)), None)
        v_idx = next((i for i, col in enumerate(header) if _match_hint(col, _VEOG_COL_HINTS)), None)
        if h_idx is not None and v_idx is not None and h_idx != v_idx:
            return h_idx, v_idx
        non_time = [
            i for i, col in enumerate(header) if not _match_hint(col, _TIME_COL_HINTS)
        ]
        if len(non_time) == 2:
            return non_time[0], non_time[1]
        if ncols == 2:
            return 0, 1
        raise ValueError(
            f"Could not uniquely identify 2 EOG columns from header {header}. "
            "Include exactly 2 signal columns (e.g. h_eog_uv, v_eog_uv)."
        )

    if ncols == 2:
        return 0, 1
    if ncols == 3:
        col0 = np.asarray([r[0] for r in rows[: min(20, len(rows))]], dtype=np.float64)
        if len(col0) >= 2 and bool(np.all(np.diff(col0) > 0)):
            return 1, 2
        raise ValueError(
            "3-column headerless CSV is ambiguous; add a header or provide 2 signal columns."
        )
    if ncols == 4:
        col0 = np.asarray([r[0] for r in rows[: min(20, len(rows))]], dtype=np.float64)
        col1 = np.asarray([r[1] for r in rows[: min(20, len(rows))]], dtype=np.float64)
        if len(col0) >= 2 and bool(np.all(np.diff(col0) >= 0)) and bool(np.all(np.diff(col1) > 0)):
            return 2, 3
        raise ValueError(
            "4-column headerless CSV must start with monotonic index and timestamp columns."
        )
    raise ValueError(f"Expected 2 EOG signal columns in CSV/TXT, found {ncols}.")


def _parse_csv_txt(
    content: bytes,
    *,
    sample_rate_override: float | None,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV/TXT file is not valid UTF-8 text.") from exc

    meta: dict[str, Any] = {}
    data_lines: list[str] = []
    for raw_ln in text.splitlines():
        stripped = raw_ln.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            m = re.search(r"sample_rate_sps\s*=\s*([0-9]+(?:\.[0-9]+)?)", stripped, re.I)
            if m:
                meta["sample_rate_sps"] = float(m.group(1))
            continue
        data_lines.append(stripped)

    if not data_lines:
        raise ValueError("CSV/TXT file contains no data rows.")

    first = data_lines[0]
    delimiter: str | None
    if "," in first:
        delimiter = ","
    elif "\t" in first:
        delimiter = "\t"
    elif ";" in first:
        delimiter = ";"
    else:
        delimiter = None

    def _split(line: str) -> list[str]:
        if delimiter is not None:
            return [tok.strip() for tok in next(csv.reader([line], delimiter=delimiter))]
        return line.split()

    first_tokens = _split(first)
    header: list[str] | None = None
    start_idx = 0
    if not first_tokens or not all(_is_float_token(tok) for tok in first_tokens):
        header = first_tokens
        start_idx = 1

    rows: list[list[float]] = []
    expected_cols: int | None = len(header) if header is not None else None
    for line_no, line in enumerate(data_lines[start_idx:], start=start_idx + 1):
        tokens = _split(line)
        if not tokens:
            continue
        if expected_cols is None:
            expected_cols = len(tokens)
        elif len(tokens) != expected_cols:
            raise ValueError(
                f"Inconsistent column count at row {line_no}: expected {expected_cols}, got {len(tokens)}."
            )
        try:
            vals = [float(tok) for tok in tokens]
        except ValueError as exc:
            raise ValueError(f"Non-numeric value at CSV/TXT row {line_no}.") from exc
        rows.append(vals)

    if not rows:
        raise ValueError("CSV/TXT file has no numeric sample rows.")

    h_idx, v_idx = _select_csv_signal_columns(header, rows)
    h_arr = np.asarray([r[h_idx] for r in rows], dtype=np.float64)
    v_arr = np.asarray([r[v_idx] for r in rows], dtype=np.float64)
    sig_2ch = np.vstack((h_arr, v_arr))
    src_sps = (
        float(sample_rate_override)
        if sample_rate_override is not None
        else float(meta.get("sample_rate_sps", TARGET_SAMPLE_RATE_SPS))
    )
    if header is not None:
        meta["columns"] = [header[h_idx], header[v_idx]]
    return sig_2ch, src_sps, meta


def _parse_npz(
    content: bytes,
    *,
    sample_rate_override: float | None,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    try:
        archive = np.load(io.BytesIO(content), allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted NPZ archive: {exc}") from exc

    with archive:
        keys = list(archive.files)
        if not keys:
            raise ValueError("NPZ archive is empty.")
        meta: dict[str, Any] = {}
        if "metadata_json" in archive:
            try:
                raw_meta = archive["metadata_json"]
                text = str(raw_meta.item() if raw_meta.ndim == 0 else raw_meta.reshape(-1)[0])
                parsed_meta = json.loads(text)
                if isinstance(parsed_meta, dict):
                    meta.update(parsed_meta)
            except Exception:
                pass

        chosen_key: str | None = None
        for candidate in ("signal", "X", "data", "eog"):
            if candidate in archive and archive[candidate].ndim == 2:
                chosen_key = candidate
                break
        if chosen_key is None:
            for k in keys:
                if archive[k].ndim == 2:
                    chosen_key = k
                    break
        if chosen_key is None:
            raise ValueError(f"NPZ archive contains no 2-D EOG signal array (keys={keys}).")

        sig_2ch = _to_2_by_n(archive[chosen_key], source_name=f"NPZ[{chosen_key}]")
        meta_sps = _extract_scalar_float(archive["sample_rate_sps"]) if "sample_rate_sps" in archive else None
        if meta_sps is None and "sample_rate_sps" in meta:
            meta_sps = _extract_scalar_float(meta["sample_rate_sps"])
        src_sps = (
            float(sample_rate_override)
            if sample_rate_override is not None
            else (meta_sps if meta_sps is not None else float(TARGET_SAMPLE_RATE_SPS))
        )
        meta["array_key"] = chosen_key
        return sig_2ch, src_sps, meta


def _parse_npy(
    content: bytes,
    *,
    sample_rate_override: float | None,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    try:
        arr = np.load(io.BytesIO(content), allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted NPY file: {exc}") from exc
    sig_2ch = _to_2_by_n(arr, source_name="NPY array")
    src_sps = float(sample_rate_override) if sample_rate_override is not None else float(TARGET_SAMPLE_RATE_SPS)
    return sig_2ch, src_sps, {}


def _parse_edf(
    content: bytes,
    *,
    sample_rate_override: float | None,
    unit_key: str,
) -> tuple[np.ndarray, float, dict[str, Any], bool]:
    tmp_path: str | None = None
    try:
        import mne  # Lazy import so backend startup stays lean.

        with tempfile.NamedTemporaryFile(suffix=".edf", delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        raw = mne.io.read_raw_edf(tmp_path, preload=True, verbose="ERROR")
        ch_names = list(raw.ch_names)
        if len(ch_names) == 2:
            picks = [0, 1]
        else:
            h_idx = next((i for i, ch in enumerate(ch_names) if _match_hint(ch, _HEOG_COL_HINTS)), None)
            v_idx = next((i for i, ch in enumerate(ch_names) if _match_hint(ch, _VEOG_COL_HINTS)), None)
            if h_idx is None or v_idx is None or h_idx == v_idx:
                raise ValueError(
                    f"EDF file must contain exactly 2 channels or identifiable H-EOG/V-EOG channels (found {ch_names})."
                )
            picks = [h_idx, v_idx]
        data_volts = np.asarray(raw.get_data(picks=picks), dtype=np.float64)
        # mne returns SI Volts; convert directly to µV unless caller explicitly gave non-default scaling.
        sig_uv = data_volts * 1_000_000.0
        sfreq = float(raw.info["sfreq"])
        src_sps = float(sample_rate_override) if sample_rate_override is not None else sfreq
        meta = {
            "channels": [ch_names[picks[0]], ch_names[picks[1]]],
            "edf_sfreq": sfreq,
            "edf_auto_volts_to_uv": True,
            "requested_unit": unit_key,
        }
        return sig_uv, src_sps, meta, True
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not parse EDF file: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


def parse_uploaded_eog_file(
    content: bytes,
    filename: str,
    *,
    sample_rate_override: float | None = None,
    unit: str = "uv",
) -> ParsedEogUpload:
    """Validate, scale to µV, and resample an uploaded 2-channel EOG recording to 250 SPS."""
    if not content:
        raise ValueError("Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"Uploaded file exceeds maximum size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB)."
        )

    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext or '(none)'}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}."
        )

    unit_key, scale = _normalize_unit(unit)
    already_uv = False

    if ext == ".npz":
        sig_2ch, src_sps, meta = _parse_npz(content, sample_rate_override=sample_rate_override)
    elif ext == ".npy":
        sig_2ch, src_sps, meta = _parse_npy(content, sample_rate_override=sample_rate_override)
    elif ext in (".csv", ".txt"):
        sig_2ch, src_sps, meta = _parse_csv_txt(content, sample_rate_override=sample_rate_override)
    else:
        sig_2ch, src_sps, meta, already_uv = _parse_edf(
            content, sample_rate_override=sample_rate_override, unit_key=unit_key
        )

    if sig_2ch.shape[1] == 0:
        raise ValueError("Uploaded file contains 0 samples.")
    if not np.all(np.isfinite(sig_2ch)):
        raise ValueError("Uploaded signal contains NaN or Inf values.")

    if not already_uv:
        sig_2ch = sig_2ch * scale

    resampled = _resample_to_250(sig_2ch, src_sps)
    if resampled.shape[1] < MIN_SAMPLES:
        raise ValueError(
            f"Recording is too short after resampling to 250 SPS ({resampled.shape[1]} samples; minimum {MIN_SAMPLES})."
        )
    if resampled.shape[1] > MAX_RESAMPLED_SAMPLES:
        raise ValueError("Uploaded recording exceeds maximum supported duration (30 minutes).")
    if not np.all(np.isfinite(resampled)):
        raise ValueError("Resampled signal produced non-finite values.")

    return ParsedEogUpload(
        h_eog_uv=[round(float(v), 4) for v in resampled[0]],
        v_eog_uv=[round(float(v), 4) for v in resampled[1]],
        sample_rate_sps=TARGET_SAMPLE_RATE_SPS,
        source_sample_rate_sps=round(float(src_sps), 3),
        source_format=ext.lstrip("."),
        unit_applied="uv (auto from EDF Volts)" if already_uv else unit_key,
        original_filename=Path(filename).name,
        metadata=meta,
    )
