"""Offline EEG/PSG-to-2ch-EOG preprocessing pipeline for EOG Frontier.

Converts raw public datasets in ``data/raw/`` into compact ``.npz`` archives
in ``data/processed/`` containing ``[H-EOG, V-EOG]`` epochs in microvolts (µV)
at 250 SPS with NO global z-scoring (per-fold normalization is performed inside
the training loop to avoid subject/fold leakage).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

from .dataset_adapters import DATASET_REGISTRY, resample_to_target_sps

PREPROCESS_CHOICES: tuple[str, ...] = (
    "ds006036",
    "ds007526_rest",
    "ds004348_wake",
    "ds007338",
    "eeget_als",
    "all_compact",
)

COMPACT_PREPROCESS_ORDER: tuple[str, ...] = (
    "ds007338",
    "ds004348_wake",
    "ds006036",
    "ds007526_rest",
    "eeget_als",
)

# Priority-ordered dedicated EOG channel name pairs (normalized keys).
_EXPLICIT_HV_EOG_PAIRS: tuple[tuple[str, str], ...] = (
    ("heog", "veog"),
    ("eogh", "eogv"),
    ("eoghor", "eogver"),
)
_BIPOLAR_LR_EOG_PAIRS: tuple[tuple[str, str], ...] = (
    ("eogl", "eogr"),
    ("loc", "roc"),
    ("leog", "reog"),
    ("eogleft", "eogright"),
    ("eog1", "eog2"),
)
_FRONTOPOLAR_NAMES: tuple[tuple[str, str], ...] = (
    ("fp1", "fp2"),
    ("afp1", "afp2"),
    ("af3", "af4"),
)
_HORIZONTAL_EEG_PROXY_PAIRS: tuple[tuple[str, str], ...] = (
    ("f7", "f8"),
    ("af7", "af8"),
    ("f3", "f4"),
    ("fp1", "fp2"),
)
_REF_CANDIDATES: tuple[str, ...] = ("cz", "pz", "cpz", "fz")
_CHAN_PREFIX_RE = re.compile(r"^(eeg|eog|emg|ecg|exg)\s+")
_CHAN_SUFFIX_RE = re.compile(r"-(ref|le|re|avg|a1|a2|m1|m2|cz)$")
_ALS_TOKEN_RE = re.compile(r"(?<![a-z0-9])(als|patient|mnd)(?![a-z0-9])")
_HC_TOKEN_RE = re.compile(r"(?<![a-z0-9])(hc|healthy|control|ctrl|normal|cn)(?![a-z0-9])")
_SUB_ID_RE = re.compile(r"(sub-[a-z0-9]+|[a-z]+[_-]?\d+)", re.IGNORECASE)


def _norm_chan(name: str) -> str:
    """Normalize EEG/EOG channel names for robust case-insensitive lookup."""
    s = name.strip().lower()
    s = _CHAN_PREFIX_RE.sub("", s)
    s = _CHAN_SUFFIX_RE.sub("", s)
    s = s.replace("-", "").replace("_", "").replace(" ", "").replace(".", "")
    return s


def _build_channel_map(ch_names: Sequence[str]) -> dict[str, int]:
    """Map normalized channel name -> first matching index."""
    mapping: dict[str, int] = {}
    for idx, name in enumerate(ch_names):
        key = _norm_chan(name)
        if key and key not in mapping:
            mapping[key] = idx
        raw_key = name.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
        if raw_key and raw_key not in mapping:
            mapping[raw_key] = idx
    return mapping


def _get_reference_signal_uv(
    raw: mne.io.BaseRaw,
    ch_map: dict[str, int],
    data_uv: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Return a neutral reference signal in µV (Cz -> Pz -> CAR)."""
    for cand in _REF_CANDIDATES:
        if cand in ch_map:
            idx = ch_map[cand]
            return data_uv[idx], raw.ch_names[idx]

    eeg_picks = mne.pick_types(
        raw.info, eeg=True, meg=False, stim=False, eog=False, exclude="bads"
    )
    if len(eeg_picks) > 0:
        return np.mean(data_uv[eeg_picks], axis=0), "CAR"
    return np.mean(data_uv, axis=0), "CAR_all"


def extract_2ch_from_mne_raw(
    raw: mne.io.BaseRaw,
    *,
    unit_scale: float = 1e6,
) -> tuple[np.ndarray, float, str, str, str]:
    """Extract ``[H-EOG, V-EOG]`` in microvolts (µV) from an MNE ``Raw`` object.

    Returns ``(sig_2ch_uv, sfreq, channel_mode, h_eog_def, v_eog_def)``.
    ``unit_scale`` defaults to ``1e6`` (MNE standard Volts -> µV). Pass ``1e3`` for
    EDF files whose header mis-tags µV samples as ``mV`` (verified on EEGET-ALS).
    """
    sfreq = float(raw.info["sfreq"])
    data_uv = np.asarray(raw.get_data(), dtype=np.float64) * unit_scale
    ch_names = list(raw.ch_names)
    ch_map = _build_channel_map(ch_names)

    # Priority 1a: explicit H-EOG & V-EOG dedicated channels.
    for h_key, v_key in _EXPLICIT_HV_EOG_PAIRS:
        if h_key in ch_map and v_key in ch_map:
            hi, vi = ch_map[h_key], ch_map[v_key]
            sig = np.stack([data_uv[hi], data_uv[vi]], axis=0)
            return sig, sfreq, "dedicated_eog", ch_names[hi], ch_names[vi]

    # Priority 1b-4ch: EGI/BioSemi 4-electrode periocular ring (e.g. ds007526 EOG1..EOG4).
    # Unipolar EOG1 vs EOG2 has r=+0.88..+0.92; symmetric bipolar EOG1-EOG4 paired with
    # bilateral supra-orbital 0.5*(Fp1+Fp2)-REF restores orthogonal H-EOG / V-EOG (r≈-0.025).
    if all(k in ch_map for k in ("eog1", "eog2", "eog3", "eog4")):
        i1, i2, i3, i4 = ch_map["eog1"], ch_map["eog2"], ch_map["eog3"], ch_map["eog4"]
        h_sig = data_uv[i1] - data_uv[i4]
        h_def = f"{ch_names[i1]}-{ch_names[i4]}"
        ref_sig, ref_name = _get_reference_signal_uv(raw, ch_map, data_uv)
        fp_pair = next(
            ((a, b) for a, b in _FRONTOPOLAR_NAMES if a in ch_map and b in ch_map),
            None,
        )
        if fp_pair is not None:
            ai, bi = ch_map[fp_pair[0]], ch_map[fp_pair[1]]
            v_sig = 0.5 * (data_uv[ai] + data_uv[bi]) - ref_sig
            v_def = f"0.5*({ch_names[ai]}+{ch_names[bi]})-{ref_name}"
        else:
            v_sig = 0.5 * (data_uv[i2] + data_uv[i3]) - ref_sig
            v_def = f"0.5*({ch_names[i2]}+{ch_names[i3]})-{ref_name}"
        return np.stack([h_sig, v_sig], axis=0), sfreq, "bipolar_eog_proxy", h_def, v_def

    # Priority 1b: bipolar left/right EOG pairs (or EOG1/EOG2).
    for l_key, r_key in _BIPOLAR_LR_EOG_PAIRS:
        if l_key in ch_map and r_key in ch_map:
            li, ri = ch_map[l_key], ch_map[r_key]
            if (l_key, r_key) == ("eog1", "eog2"):
                sig = np.stack([data_uv[li], data_uv[ri]], axis=0)
                return sig, sfreq, "dedicated_eog", ch_names[li], ch_names[ri]

            h_sig = data_uv[li] - data_uv[ri]
            h_def = f"{ch_names[li]}-{ch_names[ri]}"
            if "veog" in ch_map or "eogv" in ch_map:
                vi = ch_map.get("veog", ch_map.get("eogv", li))
                v_sig = data_uv[vi]
                v_def = ch_names[vi]
            else:
                ref_sig, ref_name = _get_reference_signal_uv(raw, ch_map, data_uv)
                fp_pair = next(
                    ((a, b) for a, b in _FRONTOPOLAR_NAMES if a in ch_map and b in ch_map),
                    None,
                )
                if fp_pair is not None:
                    ai, bi = ch_map[fp_pair[0]], ch_map[fp_pair[1]]
                    v_sig = 0.5 * (data_uv[ai] + data_uv[bi]) - ref_sig
                    v_def = f"0.5*({ch_names[ai]}+{ch_names[bi]})-{ref_name}"
                else:
                    v_sig = 0.5 * (data_uv[li] + data_uv[ri]) - ref_sig
                    v_def = f"0.5*({ch_names[li]}+{ch_names[ri]})-{ref_name}"
            return np.stack([h_sig, v_sig], axis=0), sfreq, "dedicated_eog", h_def, v_def

    # Priority 1c: any two channels typed as EOG by MNE.
    eog_picks = mne.pick_types(raw.info, eog=True, exclude="bads")
    if len(eog_picks) >= 2:
        i0, i1 = int(eog_picks[0]), int(eog_picks[1])
        h_sig = data_uv[i0] - data_uv[i1]
        h_def = f"{ch_names[i0]}-{ch_names[i1]}"
        ref_sig, ref_name = _get_reference_signal_uv(raw, ch_map, data_uv)
        v_sig = 0.5 * (data_uv[i0] + data_uv[i1]) - ref_sig
        v_def = f"0.5*({ch_names[i0]}+{ch_names[i1]})-{ref_name}"
        return np.stack([h_sig, v_sig], axis=0), sfreq, "dedicated_eog", h_def, v_def

    # Priority 1d: EGI HydroCel 128-ch periocular ring (verified via CapTrak coords in ds007338).
    if all(k in ch_map for k in ("e128", "e125", "e14", "e21", "e126", "e127")):
        il, ir = ch_map["e128"], ch_map["e125"]
        iu1, iu2 = ch_map["e14"], ch_map["e21"]
        id1, id2 = ch_map["e126"], ch_map["e127"]
        h_sig = data_uv[il] - data_uv[ir]
        v_sig = 0.5 * (data_uv[iu1] + data_uv[iu2]) - 0.5 * (data_uv[id1] + data_uv[id2])
        return (
            np.stack([h_sig, v_sig], axis=0),
            sfreq,
            "frontal_eeg_proxy",
            f"{ch_names[il]}-{ch_names[ir]}",
            f"0.5*({ch_names[iu1]}+{ch_names[iu2]})-0.5*({ch_names[id1]}+{ch_names[id2]})",
        )

    # Priority 2: frontal scalp EEG proxy (never Fp1-Fp2 for V-EOG — preserves bilateral blinks).
    h_pair = next(
        ((a, b) for a, b in _HORIZONTAL_EEG_PROXY_PAIRS if a in ch_map and b in ch_map),
        None,
    )
    if h_pair is None:
        raise ValueError(
            f"No dedicated EOG or horizontal frontal EEG pair found in channels: {ch_names[:20]}"
        )
    hl_idx, hr_idx = ch_map[h_pair[0]], ch_map[h_pair[1]]
    h_sig = data_uv[hl_idx] - data_uv[hr_idx]
    h_def = f"{ch_names[hl_idx]}-{ch_names[hr_idx]}"

    ref_sig, ref_name = _get_reference_signal_uv(raw, ch_map, data_uv)
    fp_pair = next(
        ((a, b) for a, b in _FRONTOPOLAR_NAMES if a in ch_map and b in ch_map),
        None,
    )
    if fp_pair is not None:
        ai, bi = ch_map[fp_pair[0]], ch_map[fp_pair[1]]
        v_sig = 0.5 * (data_uv[ai] + data_uv[bi]) - ref_sig
        v_def = f"0.5*({ch_names[ai]}+{ch_names[bi]})-{ref_name}"
    elif "fp1" in ch_map:
        ai = ch_map["fp1"]
        v_sig = data_uv[ai] - ref_sig
        v_def = f"{ch_names[ai]}-{ref_name}"
    elif "fp2" in ch_map:
        bi = ch_map["fp2"]
        v_sig = data_uv[bi] - ref_sig
        v_def = f"{ch_names[bi]}-{ref_name}"
    else:
        v_sig = 0.5 * (data_uv[hl_idx] + data_uv[hr_idx]) - ref_sig
        v_def = f"0.5*({ch_names[hl_idx]}+{ch_names[hr_idx]})-{ref_name}"

    return np.stack([h_sig, v_sig], axis=0), sfreq, "frontal_eeg_proxy", h_def, v_def


def preprocess_2ch_signal(
    sig_2ch: np.ndarray,
    src_sps: float,
    target_sps: int = 250,
    epoch_len: int = 250,
    stride: int | None = None,
    lowcut_hz: float = 0.5,
    highcut_hz: float = 40.0,
    notch_hz: float | None = 50.0,
    clip_uv: float = 2000.0,
) -> np.ndarray:
    """Resample, bandpass/notch filter, epoch, and reject flat/saturated epochs.

    Input ``sig_2ch`` must have shape ``(2, T)`` in microvolts (µV).
    Returns ``float32`` array of shape ``(N_epochs, 2, epoch_len)`` with NO global z-scoring.
    """
    arr = np.asarray(sig_2ch, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError(f"Expected sig_2ch shape (2, T), got {arr.shape}")
    if arr.shape[1] == 0:
        return np.empty((0, 2, epoch_len), dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("sig_2ch contains NaN or Inf values")
    if src_sps <= 0 or target_sps <= 0 or epoch_len <= 0:
        raise ValueError("Sampling rates and epoch_len must be positive")

    src_sps_int = round(src_sps)
    if src_sps_int != target_sps:
        arr = resample_to_target_sps(arr, src_sps=src_sps_int, target_sps=target_sps)

    if arr.shape[1] < max(epoch_len, 30):
        return np.empty((0, 2, epoch_len), dtype=np.float32)

    raw_resampled = arr

    nyquist = 0.5 * target_sps
    eff_high = min(highcut_hz, nyquist * 0.98)
    eff_low = max(lowcut_hz, 0.01)
    if eff_low >= eff_high:
        raise ValueError(f"Invalid bandpass range: low={eff_low}, high={eff_high}, nyquist={nyquist}")

    sos = butter(4, [eff_low, eff_high], btype="bandpass", fs=target_sps, output="sos")
    try:
        arr = sosfiltfilt(sos, arr, axis=-1)
    except ValueError:
        return np.empty((0, 2, epoch_len), dtype=np.float32)

    if notch_hz is not None and 0.0 < notch_hz < nyquist - 1.0:
        b_notch, a_notch = iirnotch(w0=notch_hz, Q=30.0, fs=target_sps)
        try:
            arr = filtfilt(b_notch, a_notch, arr, axis=-1)
        except ValueError:
            return np.empty((0, 2, epoch_len), dtype=np.float32)

    step = epoch_len if stride is None else stride
    if step <= 0:
        raise ValueError(f"stride must be positive, got {step}")

    n_samples = arr.shape[1]
    if n_samples < epoch_len:
        return np.empty((0, 2, epoch_len), dtype=np.float32)

    kept: list[np.ndarray] = []
    for start in range(0, n_samples - epoch_len + 1, step):
        raw_epoch = raw_resampled[:, start : start + epoch_len]
        epoch = arr[:, start : start + epoch_len]
        if not np.all(np.isfinite(epoch)):
            continue
        # Check pre-filter flatlines (robust to boundary ringing) and DC-centered rail spikes.
        if np.min(np.std(raw_epoch, axis=-1)) < 1e-3:
            continue
        if np.min(np.median(np.abs(np.diff(raw_epoch, axis=-1)), axis=-1)) < 1e-3:
            continue
        raw_centered = raw_epoch - np.median(raw_epoch, axis=-1, keepdims=True)
        if np.max(np.abs(raw_centered)) > clip_uv:
            continue
        if np.min(np.std(epoch, axis=-1)) < 1e-3:
            continue
        if np.max(np.abs(epoch)) > clip_uv:
            continue
        kept.append(epoch)

    if not kept:
        return np.empty((0, 2, epoch_len), dtype=np.float32)
    return np.stack(kept, axis=0).astype(np.float32, copy=False)


def _select_evenly_spaced(epochs: np.ndarray, max_epochs: int) -> np.ndarray:
    """Deterministically select up to ``max_epochs`` evenly spaced epochs."""
    n = epochs.shape[0]
    if max_epochs <= 0 or n <= max_epochs:
        return epochs
    indices = np.linspace(0, n - 1, num=max_epochs, dtype=np.int64)
    return epochs[indices]


def _read_tsv_rows(path: Path) -> list[dict[str, str]]:
    """Read a TSV file, safely stripping UTF-8 BOM if present."""
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        rows: list[dict[str, str]] = []
        for row in reader:
            cleaned = {
                (k.lstrip("\ufeff").strip() if k is not None else ""): (v.strip() if v is not None else "")
                for k, v in row.items()
            }
            rows.append(cleaned)
        return rows


def _save_dataset_npz(
    out_path: Path,
    *,
    dataset_key: str,
    disease: str,
    source_accession: str,
    sample_rate_sps: int,
    epoch_len: int,
    channel_mode: str,
    h_eog_def: str,
    v_eog_def: str,
    epoch_chunks: list[np.ndarray],
    label_chunks: list[np.ndarray],
    subject_chunks: list[str],
    skipped_files: list[str],
) -> dict[str, object]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if epoch_chunks:
        x = np.concatenate(epoch_chunks, axis=0).astype(np.float32, copy=False)
        y = np.concatenate(label_chunks, axis=0).astype(np.int64, copy=False)
        subject_ids = np.asarray(subject_chunks, dtype=str)
    else:
        x = np.empty((0, 2, epoch_len), dtype=np.float32)
        y = np.empty((0,), dtype=np.int64)
        subject_ids = np.empty((0,), dtype="U1")

    pos_subjects = sorted({sid for sid, lbl in zip(subject_ids.tolist(), y.tolist(), strict=True) if lbl == 1})
    neg_subjects = sorted({sid for sid, lbl in zip(subject_ids.tolist(), y.tolist(), strict=True) if lbl == 0})

    metadata: dict[str, object] = {
        "dataset_key": dataset_key,
        "disease": disease,
        "sample_rate_sps": sample_rate_sps,
        "epoch_len": epoch_len,
        "channel_mode": channel_mode,
        "h_eog_def": h_eog_def,
        "v_eog_def": v_eog_def,
        "n_subjects_pos": len(pos_subjects),
        "n_subjects_neg": len(neg_subjects),
        "n_epochs": int(x.shape[0]),
        "skipped_files": skipped_files,
        "source_accession": source_accession,
    }
    np.savez_compressed(
        out_path,
        X=x,
        y=y,
        subject_ids=subject_ids,
        metadata_json=np.array(json.dumps(metadata)),
    )
    return {**metadata, "output_path": str(out_path)}


def _build_ds006036(
    *,
    raw_dir: Path,
    out_dir: Path,
    epoch_len: int,
    max_epochs_per_subject: int,
    notch_hz: float | None,
    max_subjects: int,
) -> dict[str, object]:
    ds_root = raw_dir / "ds006036"
    participants = _read_tsv_rows(ds_root / "participants.tsv")
    label_map: dict[str, int] = {}
    for row in participants:
        pid = row.get("participant_id", "")
        group = row.get("Group", row.get("group", "")).upper()
        if group == "A":
            label_map[pid] = 1
        elif group == "C":
            label_map[pid] = 0
        # Skip 'F' (FTD).

    epoch_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    subject_chunks: list[str] = []
    skipped: list[str] = []
    channel_mode = "unknown"
    h_def = "unknown"
    v_def = "unknown"
    processed = 0

    for pid in sorted(label_map):
        if max_subjects > 0 and processed >= max_subjects:
            break
        set_files = sorted((ds_root / pid / "eeg").glob("*_eeg.set"))
        if not set_files:
            skipped.append(f"{pid}: missing *_eeg.set")
            continue
        subj_epochs: list[np.ndarray] = []
        for set_path in set_files:
            try:
                raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
                sig, sfreq, mode, h_name, v_name = extract_2ch_from_mne_raw(raw)
                eps = preprocess_2ch_signal(
                    sig, src_sps=sfreq, target_sps=250, epoch_len=epoch_len, notch_hz=notch_hz
                )
                if eps.shape[0] > 0:
                    subj_epochs.append(eps)
                    channel_mode, h_def, v_def = mode, h_name, v_name
            except Exception as exc:
                skipped.append(f"{set_path.name}: {exc}")
        if not subj_epochs:
            continue
        combined = _select_evenly_spaced(np.concatenate(subj_epochs, axis=0), max_epochs_per_subject)
        epoch_chunks.append(combined)
        label_chunks.append(np.full((combined.shape[0],), label_map[pid], dtype=np.int64))
        subject_chunks.extend([pid] * int(combined.shape[0]))
        processed += 1

    spec = DATASET_REGISTRY["ds006036"]
    return _save_dataset_npz(
        out_dir / "ds006036_ad.npz",
        dataset_key="ds006036",
        disease="AD",
        source_accession=spec.accession,
        sample_rate_sps=250,
        epoch_len=epoch_len,
        channel_mode=channel_mode,
        h_eog_def=h_def,
        v_eog_def=v_def,
        epoch_chunks=epoch_chunks,
        label_chunks=label_chunks,
        subject_chunks=subject_chunks,
        skipped_files=skipped,
    )


def _build_ds007526_rest(
    *,
    raw_dir: Path,
    out_dir: Path,
    epoch_len: int,
    max_epochs_per_subject: int,
    notch_hz: float | None,
    max_subjects: int,
) -> dict[str, object]:
    ds_root = raw_dir / "ds007526"
    participants = _read_tsv_rows(ds_root / "participants.tsv")
    label_map: dict[str, int] = {}
    for row in participants:
        pid = row.get("participant_id", "")
        group = row.get("group", row.get("Group", "")).upper()
        if group == "PD":
            label_map[pid] = 1
        elif group == "HC":
            label_map[pid] = 0

    epoch_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    subject_chunks: list[str] = []
    skipped: list[str] = []
    channel_mode = "unknown"
    h_def = "unknown"
    v_def = "unknown"
    processed = 0

    for pid in sorted(label_map):
        if max_subjects > 0 and processed >= max_subjects:
            break
        set_files = sorted((ds_root / pid / "eeg").glob("*task-rest*_eeg.set"))
        if not set_files:
            skipped.append(f"{pid}: missing *task-rest*_eeg.set")
            continue
        subj_epochs: list[np.ndarray] = []
        for set_path in set_files:
            try:
                raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
                sig, sfreq, mode, h_name, v_name = extract_2ch_from_mne_raw(raw)
                eps = preprocess_2ch_signal(
                    sig, src_sps=sfreq, target_sps=250, epoch_len=epoch_len, notch_hz=notch_hz
                )
                if eps.shape[0] > 0:
                    subj_epochs.append(eps)
                    channel_mode, h_def, v_def = mode, h_name, v_name
            except Exception as exc:
                skipped.append(f"{set_path.name}: {exc}")
        if not subj_epochs:
            continue
        combined = _select_evenly_spaced(np.concatenate(subj_epochs, axis=0), max_epochs_per_subject)
        epoch_chunks.append(combined)
        label_chunks.append(np.full((combined.shape[0],), label_map[pid], dtype=np.int64))
        subject_chunks.extend([pid] * int(combined.shape[0]))
        processed += 1

    spec = DATASET_REGISTRY["ds007526"]
    return _save_dataset_npz(
        out_dir / "ds007526_pd.npz",
        dataset_key="ds007526_rest",
        disease="PD",
        source_accession=spec.accession,
        sample_rate_sps=250,
        epoch_len=epoch_len,
        channel_mode=channel_mode,
        h_eog_def=h_def,
        v_eog_def=v_def,
        epoch_chunks=epoch_chunks,
        label_chunks=label_chunks,
        subject_chunks=subject_chunks,
        skipped_files=skipped,
    )


def _infer_subject_id(path_str: str) -> str:
    match = _SUB_ID_RE.search(path_str)
    if match:
        return match.group(1)
    return Path(path_str).stem


def _build_ds004348_wake(
    *,
    raw_dir: Path,
    out_dir: Path,
    epoch_len: int,
    max_epochs_per_subject: int,
    notch_hz: float | None,
    max_subjects: int,
) -> dict[str, object]:
    ds_root = raw_dir / "ds004348"
    edf_files = sorted(ds_root.rglob("*_wake_psg.edf"))
    epoch_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    subject_chunks: list[str] = []
    skipped: list[str] = []
    channel_mode = "unknown"
    h_def = "unknown"
    v_def = "unknown"
    processed = 0

    for edf_path in edf_files:
        if max_subjects > 0 and processed >= max_subjects:
            break
        sid = _infer_subject_id(str(edf_path.relative_to(ds_root)))
        try:
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
            sig, sfreq, mode, h_name, v_name = extract_2ch_from_mne_raw(raw)
            eps = preprocess_2ch_signal(
                sig, src_sps=sfreq, target_sps=250, epoch_len=epoch_len, notch_hz=notch_hz
            )
            if eps.shape[0] == 0:
                skipped.append(f"{edf_path.name}: no valid epochs")
                continue
            selected = _select_evenly_spaced(eps, max_epochs_per_subject)
            epoch_chunks.append(selected)
            label_chunks.append(np.zeros((selected.shape[0],), dtype=np.int64))
            subject_chunks.extend([sid] * int(selected.shape[0]))
            channel_mode, h_def, v_def = mode, h_name, v_name
            processed += 1
        except Exception as exc:
            skipped.append(f"{edf_path.name}: {exc}")

    spec = DATASET_REGISTRY["ds004348"]
    return _save_dataset_npz(
        out_dir / "ds004348_pretrain.npz",
        dataset_key="ds004348_wake",
        disease="PRETRAIN",
        source_accession=spec.accession,
        sample_rate_sps=250,
        epoch_len=epoch_len,
        channel_mode=channel_mode,
        h_eog_def=h_def,
        v_eog_def=v_def,
        epoch_chunks=epoch_chunks,
        label_chunks=label_chunks,
        subject_chunks=subject_chunks,
        skipped_files=skipped,
    )


def _build_ds007338(
    *,
    raw_dir: Path,
    out_dir: Path,
    epoch_len: int,
    max_epochs_per_subject: int,
    notch_hz: float | None,
    max_subjects: int,
) -> dict[str, object]:
    ds_root = raw_dir / "ds007338"
    edf_files = sorted(ds_root.glob("sub-*/ses-*/eeg/*_eeg.edf"))
    if not edf_files:
        edf_files = sorted(ds_root.glob("sub-*/eeg/*_eeg.edf"))

    epoch_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    subject_chunks: list[str] = []
    skipped: list[str] = []
    channel_mode = "unknown"
    h_def = "unknown"
    v_def = "unknown"
    processed = 0

    for edf_path in edf_files:
        if max_subjects > 0 and processed >= max_subjects:
            break
        sid = _infer_subject_id(str(edf_path.relative_to(ds_root)))
        try:
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
            sig, sfreq, mode, h_name, v_name = extract_2ch_from_mne_raw(raw)
            eps = preprocess_2ch_signal(
                sig, src_sps=sfreq, target_sps=250, epoch_len=epoch_len, notch_hz=notch_hz
            )
            if eps.shape[0] == 0:
                skipped.append(f"{edf_path.name}: no valid epochs")
                continue
            selected = _select_evenly_spaced(eps, max_epochs_per_subject)
            epoch_chunks.append(selected)
            label_chunks.append(np.zeros((selected.shape[0],), dtype=np.int64))
            subject_chunks.extend([sid] * int(selected.shape[0]))
            channel_mode, h_def, v_def = mode, h_name, v_name
            processed += 1
        except Exception as exc:
            skipped.append(f"{edf_path.name}: {exc}")

    spec = DATASET_REGISTRY["ds007338"]
    return _save_dataset_npz(
        out_dir / "ds007338_pretrain.npz",
        dataset_key="ds007338",
        disease="PRETRAIN",
        source_accession=spec.accession,
        sample_rate_sps=250,
        epoch_len=epoch_len,
        channel_mode=channel_mode,
        h_eog_def=h_def,
        v_eog_def=v_def,
        epoch_chunks=epoch_chunks,
        label_chunks=label_chunks,
        subject_chunks=subject_chunks,
        skipped_files=skipped,
    )


def _infer_eeget_als_label(member_path: str, info_map: dict[str, int]) -> tuple[str, int | None]:
    """Infer ``(subject_id, label)`` for an EEGET-ALS zip member (1=ALS, 0=HC).

    Actual Figshare zip layout: ``EEGET-ALS Dataset/<ALS01..ALS06|id1..id170>/<timeX>/<scenarioY>/EEG.edf``.
    Grouping strictly by ``parts[1]`` prevents cross-session and cross-scenario subject leakage.
    """
    norm_path = member_path.replace("\\", "/")
    parts = [p for p in norm_path.split("/") if p]
    if len(parts) >= 4 and parts[0].lower().startswith("eeget-als"):
        sid = parts[1]
        sid_lower = sid.lower()
        if sid_lower.startswith("als"):
            return sid, 1
        if re.fullmatch(r"id\d+", sid_lower):
            return sid, 0

    lower = norm_path.lower()
    stem = Path(norm_path).stem
    parent = Path(norm_path).parent.name

    for key, lbl in info_map.items():
        if key and re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", lower):
            return key, lbl

    label: int | None = None
    if _ALS_TOKEN_RE.search(lower):
        label = 1
    elif _HC_TOKEN_RE.search(lower):
        label = 0

    subject_id = parent if parent and parent.lower() not in {"eeg", "data", "raw", "edf"} else stem
    return subject_id, label


def _load_eeget_info_labels(zf: zipfile.ZipFile) -> dict[str, int]:
    """Parse any companion ``info.json`` inside the EEGET-ALS zip if present."""
    label_map: dict[str, int] = {}
    for member in zf.namelist():
        if member.lower().endswith("info.json"):
            try:
                payload = json.loads(zf.read(member).decode("utf-8-sig"))
            except (UnicodeDecodeError, ValueError, KeyError):
                continue
            parent_dir = Path(member).parent.name.lower()
            blob = json.dumps(payload).lower()
            if isinstance(payload, dict):
                raw_label = str(
                    payload.get("group", payload.get("label", payload.get("diagnosis", "")))
                ).lower()
                if "als" in raw_label or "patient" in raw_label:
                    label_map[parent_dir] = 1
                elif "healthy" in raw_label or "control" in raw_label or "hc" in raw_label:
                    label_map[parent_dir] = 0
                elif "als" in blob and "healthy" not in blob:
                    label_map[parent_dir] = 1
    return label_map


def _build_eeget_als(
    *,
    raw_dir: Path,
    out_dir: Path,
    epoch_len: int,
    max_epochs_per_subject: int,
    eeget_hc_max_epochs: int | None,
    eeget_als_max_epochs: int | None,
    notch_hz: float | None,
    max_subjects: int,
) -> dict[str, object]:
    ds_root = raw_dir / "eeget_als"
    zip_candidates = sorted(ds_root.glob("*.zip"))
    if not zip_candidates:
        raise FileNotFoundError(f"No EEGET-ALS zip archive found under {ds_root}")
    zip_path = zip_candidates[0]

    hc_cap = 30 if eeget_hc_max_epochs is None else eeget_hc_max_epochs
    als_cap = 120 if eeget_als_max_epochs is None else eeget_als_max_epochs
    if max_epochs_per_subject > 0 and eeget_hc_max_epochs is None and eeget_als_max_epochs is None:
        hc_cap = min(max_epochs_per_subject, 30)
        als_cap = max(max_epochs_per_subject, 120)

    epoch_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    subject_chunks: list[str] = []
    skipped: list[str] = []
    channel_mode = "unknown"
    h_def = "unknown"
    v_def = "unknown"
    seen_subjects: set[str] = set()

    with zipfile.ZipFile(zip_path, "r") as zf:
        info_map = _load_eeget_info_labels(zf)
        edf_members = sorted(
            m for m in zf.namelist() if m.lower().endswith(".edf") and "__macosx" not in m.lower()
        )
        # Prefer members explicitly labeled EEG if present alongside other EDFs.
        eeg_only = [m for m in edf_members if "eeg" in m.lower()]
        members_to_read = eeg_only if eeg_only else edf_members

        # Group by true participant ID so we cap per-subject epochs across all time/scenario files.
        grouped_members: dict[str, tuple[int, list[str]]] = {}
        for member in members_to_read:
            sid, label = _infer_eeget_als_label(member, info_map)
            if label is None:
                skipped.append(f"{member}: could not infer ALS/HC label")
                continue
            if sid not in grouped_members:
                grouped_members[sid] = (label, [])
            grouped_members[sid][1].append(member)

        for sid in sorted(grouped_members):
            if max_subjects > 0 and len(seen_subjects) >= max_subjects:
                break
            label, subj_members = grouped_members[sid]
            cap = als_cap if label == 1 else hc_cap
            # Subsample evenly across each subject's sessions/scenarios (max 6 EDFs for HC, 12 for ALS).
            max_edfs = 12 if label == 1 else 4
            if len(subj_members) > max_edfs:
                pick = np.linspace(0, len(subj_members) - 1, num=max_edfs, dtype=int)
                subj_members = [subj_members[int(i)] for i in sorted(set(pick.tolist()))]

            subj_epochs: list[np.ndarray] = []
            for member in subj_members:
                try:
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        extracted = Path(tmp_dir) / Path(member).name
                        with zf.open(member, "r") as src, extracted.open("wb") as dst:
                            while True:
                                chunk = src.read(1024 * 1024)
                                if not chunk:
                                    break
                                dst.write(chunk)
                        raw = mne.io.read_raw_edf(extracted, preload=True, verbose=False)
                        # EEGET-ALS EDF headers declare 'mV' for µV-range values (Cz RMS ~24 µV at 1e3 scale).
                        sig, sfreq, mode, h_name, v_name = extract_2ch_from_mne_raw(
                            raw, unit_scale=1e3
                        )
                        eps = preprocess_2ch_signal(
                            sig, src_sps=sfreq, target_sps=250, epoch_len=epoch_len, notch_hz=notch_hz
                        )
                except Exception as exc:
                    skipped.append(f"{member}: {exc}")
                    continue
                if eps.shape[0] > 0:
                    subj_epochs.append(eps)
                    channel_mode, h_def, v_def = mode, h_name, v_name

            if not subj_epochs:
                skipped.append(f"{sid}: no valid epochs")
                continue
            combined = _select_evenly_spaced(np.concatenate(subj_epochs, axis=0), cap)
            epoch_chunks.append(combined)
            label_chunks.append(np.full((combined.shape[0],), label, dtype=np.int64))
            subject_chunks.extend([sid] * int(combined.shape[0]))
            seen_subjects.add(sid)

    spec = DATASET_REGISTRY["eeget_als"]
    return _save_dataset_npz(
        out_dir / "eeget_als.npz",
        dataset_key="eeget_als",
        disease="ALS",
        source_accession=spec.accession,
        sample_rate_sps=250,
        epoch_len=epoch_len,
        channel_mode=channel_mode,
        h_eog_def=h_def,
        v_eog_def=v_def,
        epoch_chunks=epoch_chunks,
        label_chunks=label_chunks,
        subject_chunks=subject_chunks,
        skipped_files=skipped,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess downloaded EEG/PSG datasets into 2-ch 250 SPS EOG .npz archives."
    )
    parser.add_argument("--dataset", choices=PREPROCESS_CHOICES, required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--epoch-len", type=int, default=250)
    parser.add_argument("--max-epochs-per-subject", type=int, default=60)
    parser.add_argument("--eeget-hc-max-epochs", type=int, default=None)
    parser.add_argument("--eeget-als-max-epochs", type=int, default=None)
    parser.add_argument("--notch-hz", type=float, default=50.0)
    parser.add_argument("--max-subjects", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    notch_hz = None if args.notch_hz is not None and args.notch_hz <= 0 else args.notch_hz

    targets = COMPACT_PREPROCESS_ORDER if args.dataset == "all_compact" else (args.dataset,)
    results: list[dict[str, object]] = []

    for ds in targets:
        if ds == "ds006036":
            res = _build_ds006036(
                raw_dir=args.raw_dir,
                out_dir=args.out_dir,
                epoch_len=args.epoch_len,
                max_epochs_per_subject=args.max_epochs_per_subject,
                notch_hz=notch_hz,
                max_subjects=args.max_subjects,
            )
        elif ds == "ds007526_rest":
            res = _build_ds007526_rest(
                raw_dir=args.raw_dir,
                out_dir=args.out_dir,
                epoch_len=args.epoch_len,
                max_epochs_per_subject=args.max_epochs_per_subject,
                notch_hz=notch_hz,
                max_subjects=args.max_subjects,
            )
        elif ds == "ds004348_wake":
            res = _build_ds004348_wake(
                raw_dir=args.raw_dir,
                out_dir=args.out_dir,
                epoch_len=args.epoch_len,
                max_epochs_per_subject=args.max_epochs_per_subject,
                notch_hz=notch_hz,
                max_subjects=args.max_subjects,
            )
        elif ds == "ds007338":
            res = _build_ds007338(
                raw_dir=args.raw_dir,
                out_dir=args.out_dir,
                epoch_len=args.epoch_len,
                max_epochs_per_subject=args.max_epochs_per_subject,
                notch_hz=notch_hz,
                max_subjects=args.max_subjects,
            )
        elif ds == "eeget_als":
            res = _build_eeget_als(
                raw_dir=args.raw_dir,
                out_dir=args.out_dir,
                epoch_len=args.epoch_len,
                max_epochs_per_subject=args.max_epochs_per_subject,
                eeget_hc_max_epochs=args.eeget_hc_max_epochs,
                eeget_als_max_epochs=args.eeget_als_max_epochs,
                notch_hz=notch_hz,
                max_subjects=args.max_subjects,
            )
        else:
            raise ValueError(f"Unsupported dataset: {ds}")
        results.append(res)

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
