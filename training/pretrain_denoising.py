"""Self-supervised Stage 1/2 EOG denoising pre-training CLI.

Trains ``AdaptiveAutoEncoder`` (Stage 1) and ``WaveletArtifactNet`` (Stage 2)
end-to-end on clean-to-corrupted 2-channel EOG epochs so the denoiser learns
to attenuate baseline wander, EMG bursts, broadband noise, and blink spikes
while preserving saccade slope edges.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    try:
        import app.ml  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.stage1_autoencoder import AdaptiveAutoEncoder  # noqa: E402
from app.ml.stage2_wavelet_nn import WaveletArtifactNet  # noqa: E402

_EPS: float = 1e-8
DEFAULT_SAMPLE_RATE_SPS: int = 250


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load an existing manifest.json or return an empty v1.0 scaffold."""
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("schema_version", "1.0")
            data.setdefault("branches", {})
            return data
    return {
        "schema_version": "1.0",
        "updated_at": datetime.now(UTC).isoformat(),
        "branches": {},
    }


def save_manifest_atomic(manifest_path: Path, data: dict[str, Any]) -> None:
    """Atomically write manifest.json via a sibling temp file and os.replace."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    data["schema_version"] = "1.0"
    data["updated_at"] = datetime.now(UTC).isoformat()
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, manifest_path)


def select_train_device(preferred: str = "auto") -> torch.device:
    """Resolve training device across CUDA and CPU."""
    pref = preferred.lower().strip()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device option: {preferred!r}")


def per_epoch_zscore(arr: np.ndarray) -> np.ndarray:
    """Z-score normalize ``(N, 2, L)`` array per epoch and per channel."""
    x = np.asarray(arr, dtype=np.float32)
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    scale = np.where(std < _EPS, 1.0, std).astype(np.float32)
    return np.asarray((x - mean) / scale, dtype=np.float32)


def _compute_snr_db(clean: torch.Tensor, estimate: torch.Tensor) -> float:
    """Mean per-epoch SNR in dB comparing ``estimate`` against ``clean``."""
    sig_power = (clean**2).mean(dim=(1, 2))
    err_power = ((estimate - clean) ** 2).mean(dim=(1, 2)).clamp_min(1e-12)
    snr = 10.0 * torch.log10(sig_power.clamp_min(1e-12) / err_power)
    return float(snr.mean().item())


def _bandpass_noise_batch(
    shape: tuple[int, int, int],
    low_hz: float,
    high_hz: float,
    sample_rate_sps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate FFT band-limited Gaussian noise with shape ``(B, C, L)``."""
    raw = rng.standard_normal(shape).astype(np.float32)
    n_samples = shape[2]
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(sample_rate_sps))
    mask = ((freqs >= low_hz) & (freqs <= high_hz)).astype(np.float32)
    spec = np.fft.rfft(raw, axis=-1) * mask
    filtered = np.fft.irfft(spec, n=n_samples, axis=-1).astype(np.float32)
    std = filtered.std(axis=-1, keepdims=True)
    return np.asarray(filtered / np.where(std < _EPS, 1.0, std), dtype=np.float32)


def inject_eog_artifacts(
    clean_norm: np.ndarray,
    rng: np.random.Generator,
    sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
) -> np.ndarray:
    """Corrupt normalized ``(N, 2, L)`` EOG epochs with composite artifacts.

    Injected components:
      - Low-frequency baseline wander (0.05-0.4 Hz sine + optional linear drift, 0.2-1.5 sigma)
      - High-frequency EMG burst (20-45 Hz localized to 20-50% of the epoch)
      - Broadband Gaussian sensor noise (0.15-0.6 sigma)
      - Occasional sharp blink/impulse spike on V-EOG (channel 1)
    """
    n_epochs, n_ch, epoch_len = clean_norm.shape
    t = np.arange(epoch_len, dtype=np.float32) / float(sample_rate_sps)
    t_lin = np.linspace(-1.0, 1.0, epoch_len, dtype=np.float32)

    noisy = clean_norm.copy().astype(np.float32)

    # 1. Low-frequency baseline wander + linear drift
    freqs = rng.uniform(0.05, 0.4, size=(n_epochs, n_ch, 1)).astype(np.float32)
    phases = rng.uniform(0.0, 2.0 * math.pi, size=(n_epochs, n_ch, 1)).astype(np.float32)
    drift_amp = rng.uniform(0.2, 1.5, size=(n_epochs, n_ch, 1)).astype(np.float32)
    sine_wander = np.sin(2.0 * math.pi * freqs * t[None, None, :] + phases)
    use_linear = rng.random((n_epochs, n_ch, 1)) < 0.5
    lin_slope = rng.uniform(-1.0, 1.0, size=(n_epochs, n_ch, 1)).astype(np.float32)
    wander = drift_amp * np.where(use_linear, 0.6 * sine_wander + 0.4 * lin_slope * t_lin, sine_wander)
    noisy += wander.astype(np.float32)

    # 2. High-frequency EMG burst localized to a random 20-50% window
    emg_unit = _bandpass_noise_batch(
        (n_epochs, n_ch, epoch_len),
        low_hz=20.0,
        high_hz=45.0,
        sample_rate_sps=sample_rate_sps,
        rng=rng,
    )
    emg_amp = rng.uniform(0.25, 0.9, size=(n_epochs, 1, 1)).astype(np.float32)
    emg_mask = np.zeros((n_epochs, 1, epoch_len), dtype=np.float32)
    for i in range(n_epochs):
        win_len = max(8, int(epoch_len * float(rng.uniform(0.20, 0.50))))
        start = int(rng.integers(0, max(1, epoch_len - win_len + 1)))
        taper = np.hanning(win_len).astype(np.float32)
        emg_mask[i, 0, start : start + win_len] = taper
    noisy += emg_unit * emg_amp * emg_mask

    # 3. Broadband Gaussian sensor noise
    bb_sigma = rng.uniform(0.15, 0.6, size=(n_epochs, n_ch, 1)).astype(np.float32)
    noisy += rng.standard_normal(clean_norm.shape).astype(np.float32) * bb_sigma

    # 4. Occasional sharp blink/impulse spike on V-EOG channel (index 1)
    if n_ch >= 2:
        has_blink = rng.random(n_epochs) < 0.35
        for i in np.flatnonzero(has_blink):
            center = int(rng.integers(epoch_len // 10, max(epoch_len // 10 + 1, 9 * epoch_len // 10)))
            width = float(rng.uniform(0.025, 0.065))
            amp = float(rng.uniform(1.5, 3.5)) * float(rng.choice((-1.0, 1.0)))
            spike = amp * np.exp(-0.5 * ((t - t[center]) / width) ** 2)
            noisy[i, 1, :] += spike.astype(np.float32)

    return noisy


def _generate_synthetic_clean_eog(
    n_subjects: int = 16,
    epochs_per_subject: int = 10,
    epoch_len: int = 250,
    sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Generate synthetic clean 2-channel EOG epochs for smoke testing."""
    rng = np.random.default_rng(seed)
    t = np.arange(epoch_len, dtype=np.float32) / float(sample_rate_sps)
    epochs: list[np.ndarray] = []
    subjects: list[str] = []

    for s_idx in range(n_subjects):
        sid = f"SYN-PRE-{s_idx:03d}"
        base_h_freq = float(rng.uniform(0.8, 2.2))
        base_v_freq = float(rng.uniform(0.5, 1.5))
        for _ in range(epochs_per_subject):
            phase_h = float(rng.uniform(0.0, 2.0 * math.pi))
            phase_v = float(rng.uniform(0.0, 2.0 * math.pi))
            h_eog = 90.0 * np.sin(2.0 * math.pi * base_h_freq * t + phase_h)
            # Add sharp saccade step transition (preserved by edge L1 loss)
            step_pos = float(rng.uniform(0.25, 0.75)) * t[-1]
            step_amp = float(rng.uniform(60.0, 140.0)) * float(rng.choice((-1.0, 1.0)))
            h_eog += step_amp * np.tanh((t - step_pos) / 0.02)

            v_eog = 55.0 * np.sin(2.0 * math.pi * base_v_freq * t + phase_v)
            epochs.append(np.vstack((h_eog, v_eog)).astype(np.float32))
            subjects.append(sid)

    x_arr = np.stack(epochs, axis=0)
    return x_arr, np.array(subjects, dtype=str), ["synthetic_smoke"]


def _load_pretrain_npz(paths: Sequence[str]) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """Load and concatenate one or more ``.npz`` files for denoising pre-training."""
    xs: list[np.ndarray] = []
    sids: list[str] = []
    dataset_keys: list[str] = []
    epoch_len_ref: int | None = None
    sps_ref: int = DEFAULT_SAMPLE_RATE_SPS

    for raw_path in paths:
        p = Path(raw_path)
        if not p.exists():
            raise FileNotFoundError(f"Pre-training dataset not found: {p}")
        with np.load(p, allow_pickle=False) as data:
            x = np.asarray(data["X"], dtype=np.float32)
            if x.ndim != 3 or x.shape[1] != 2:
                raise ValueError(f"{p}: expected X with shape (N, 2, L), got {x.shape}")
            if not np.all(np.isfinite(x)):
                raise ValueError(f"{p}: X contains NaN or Inf values")
            if epoch_len_ref is None:
                epoch_len_ref = int(x.shape[2])
            elif int(x.shape[2]) != epoch_len_ref:
                raise ValueError(
                    f"{p}: epoch_len mismatch ({x.shape[2]} != {epoch_len_ref})"
                )

            meta: dict[str, Any] = {}
            if "metadata_json" in data.files:
                meta = json.loads(str(data["metadata_json"].item()))
            ds_key = str(meta.get("dataset_key") or p.stem)
            if ds_key not in dataset_keys:
                dataset_keys.append(ds_key)
            if "sample_rate_sps" in meta:
                sps_ref = int(meta["sample_rate_sps"])

            if "subject_ids" in data.files:
                subj = [str(s) for s in data["subject_ids"].tolist()]
                if len(subj) != x.shape[0]:
                    raise ValueError(f"{p}: subject_ids length mismatch")
            else:
                subj = [f"{ds_key}-row-{i}" for i in range(x.shape[0])]

            xs.append(x)
            sids.extend(subj)

    return np.concatenate(xs, axis=0), np.array(sids, dtype=str), dataset_keys, sps_ref


def _split_train_val_indices(
    subject_ids: np.ndarray,
    seed: int,
    val_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """80/20 subject-wise split if >=2 subjects exist, else random 80/20 epochs."""
    rng = np.random.default_rng(seed)
    unique_subjs = sorted({str(s) for s in subject_ids.tolist()})
    if len(unique_subjs) >= 2:
        perm = rng.permutation(np.array(unique_subjs, dtype=object))
        n_val = max(1, int(round(len(unique_subjs) * val_fraction)))
        n_val = min(n_val, len(unique_subjs) - 1)
        val_set = {str(s) for s in perm[:n_val].tolist()}
        val_mask = np.array([str(s) in val_set for s in subject_ids.tolist()], dtype=bool)
        return np.flatnonzero(~val_mask), np.flatnonzero(val_mask)

    n_total = len(subject_ids)
    perm_idx = rng.permutation(n_total)
    n_val = max(1, int(round(n_total * val_fraction)))
    n_val = min(n_val, n_total - 1)
    return perm_idx[n_val:], perm_idx[:n_val]


def _denoiser_loss(
    s1: torch.Tensor,
    s2: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Edge-preserving joint Stage 1 + Stage 2 reconstruction loss."""
    mse_s2 = F.mse_loss(s2, target)
    mse_s1 = F.mse_loss(s1, target)
    edge_l1 = F.l1_loss(s2[:, :, 1:] - s2[:, :, :-1], target[:, :, 1:] - target[:, :, :-1])
    return mse_s2 + 0.3 * mse_s1 + 0.1 * edge_l1


def _clone_state_dict_cpu(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def pretrain_denoiser(
    x_raw: np.ndarray,
    subject_ids: np.ndarray,
    train_datasets: list[str],
    *,
    sample_rate_sps: int,
    validation_status: str,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device_pref: str,
    out_path: Path,
    manifest_dir: Path | None,
) -> dict[str, Any]:
    """Run self-supervised Stage 1/2 denoising pre-training and save checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = select_train_device(device_pref)

    x_clean_all = per_epoch_zscore(x_raw)
    train_idx, val_idx = _split_train_val_indices(subject_ids, seed=seed, val_fraction=0.2)
    x_train_clean = x_clean_all[train_idx]
    x_val_clean = x_clean_all[val_idx]

    val_rng = np.random.default_rng(seed + 777)
    x_val_noisy = inject_eog_artifacts(x_val_clean, rng=val_rng, sample_rate_sps=sample_rate_sps)
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val_noisy), torch.from_numpy(x_val_clean)),
        batch_size=max(1, batch_size),
        shuffle=False,
    )

    stage1 = AdaptiveAutoEncoder(in_channels=2).to(device)
    stage2 = WaveletArtifactNet(in_channels=2, levels=3).to(device)
    params = list(stage1.parameters()) + list(stage2.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    train_rng = np.random.default_rng(seed + 101)
    best_val_loss = float("inf")
    best_metrics: dict[str, float] = {}
    best_s1 = _clone_state_dict_cpu(stage1)
    best_s2 = _clone_state_dict_cpu(stage2)
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        stage1.train()
        stage2.train()
        x_train_noisy = inject_eog_artifacts(
            x_train_clean, rng=train_rng, sample_rate_sps=sample_rate_sps
        )
        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_train_noisy), torch.from_numpy(x_train_clean)),
            batch_size=max(1, batch_size),
            shuffle=True,
        )

        train_loss_sum = 0.0
        train_count = 0
        for noisy_b, clean_b in train_loader:
            noisy_t = noisy_b.to(device, non_blocking=True)
            clean_t = clean_b.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            s1_out = stage1(noisy_t)
            s2_out, _ = stage2(s1_out)
            loss = _denoiser_loss(s1_out, s2_out, clean_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            bsz = int(noisy_t.shape[0])
            train_loss_sum += float(loss.item()) * bsz
            train_count += bsz
        scheduler.step()
        train_loss = train_loss_sum / max(train_count, 1)

        stage1.eval()
        stage2.eval()
        val_loss_sum = 0.0
        noisy_snr_sum = 0.0
        denoised_snr_sum = 0.0
        val_count = 0
        with torch.inference_mode():
            for noisy_b, clean_b in val_loader:
                noisy_t = noisy_b.to(device, non_blocking=True)
                clean_t = clean_b.to(device, non_blocking=True)
                s1_out = stage1(noisy_t)
                s2_out, _ = stage2(s1_out)
                loss = _denoiser_loss(s1_out, s2_out, clean_t)
                bsz = int(noisy_t.shape[0])
                val_loss_sum += float(loss.item()) * bsz
                noisy_snr_sum += _compute_snr_db(clean_t, noisy_t) * bsz
                denoised_snr_sum += _compute_snr_db(clean_t, s2_out) * bsz
                val_count += bsz

        val_loss = val_loss_sum / max(val_count, 1)
        noisy_snr_db = noisy_snr_sum / max(val_count, 1)
        denoised_snr_db = denoised_snr_sum / max(val_count, 1)
        snr_gain_db = denoised_snr_db - noisy_snr_db

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_s1 = _clone_state_dict_cpu(stage1)
            best_s2 = _clone_state_dict_cpu(stage2)
            best_metrics = {
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "noisy_snr_db": round(noisy_snr_db, 4),
                "denoised_snr_db": round(denoised_snr_db, 4),
                "val_snr_gain_db": round(snr_gain_db, 4),
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    epoch_len = int(x_raw.shape[2])
    payload: dict[str, Any] = {
        "stage1_state_dict": best_s1,
        "stage2_state_dict": best_s2,
        "epoch_len": epoch_len,
        "sample_rate_sps": int(sample_rate_sps),
        "train_datasets": train_datasets,
        "validation_status": validation_status,
        "best_epoch": best_epoch,
        "metrics": best_metrics,
    }
    torch.save(payload, out_path)
    out_sha256 = sha256_file(out_path)

    manifest_updated = False
    if manifest_dir is not None:
        manifest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = manifest_dir / "denoiser_pretrained.pt"
        if out_path.resolve() != dest_file.resolve():
            shutil.copy2(out_path, dest_file)
        dest_sha = sha256_file(dest_file)
        manifest_path = manifest_dir / "manifest.json"
        manifest = load_manifest(manifest_path)
        manifest["denoiser"] = {
            "file": dest_file.name,
            "sha256": dest_sha,
            "train_datasets": train_datasets,
            "val_snr_gain_db": best_metrics["val_snr_gain_db"],
            "validation_status": validation_status,
        }
        save_manifest_atomic(manifest_path, manifest)
        manifest_updated = True

    return {
        "mode": "synthetic_smoke" if validation_status == "synthetic_smoke_only" else "pretrain",
        "device": str(device),
        "out_path": str(out_path),
        "sha256": out_sha256,
        "train_datasets": train_datasets,
        "validation_status": validation_status,
        "n_train_epochs": int(len(train_idx)),
        "n_val_epochs": int(len(val_idx)),
        "epoch_len": epoch_len,
        "sample_rate_sps": int(sample_rate_sps),
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "metrics": best_metrics,
        "manifest_updated": manifest_updated,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Self-supervised Stage 1/2 EOG denoiser pre-training CLI."
    )
    parser.add_argument(
        "--data-npz",
        nargs="+",
        default=None,
        help="One or more preprocessed .npz files (X, subject_ids, metadata_json).",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run a fast synthetic smoke pre-training pass (never clinical weights).",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--out-path", type=str, default="checkpoints/denoiser_pretrained.pt")
    parser.add_argument(
        "--manifest-dir",
        type=str,
        default=None,
        help="Optional artifact dir (e.g. artifacts/models) to copy weights & update manifest.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.data_npz and not args.synthetic_smoke:
        parser.error("Specify at least one --data-npz file or --synthetic-smoke.")

    if args.epochs < 1:
        parser.error("--epochs must be >= 1.")

    if args.synthetic_smoke:
        x_raw, subject_ids, train_datasets = _generate_synthetic_clean_eog(seed=args.seed)
        sps = DEFAULT_SAMPLE_RATE_SPS
        validation_status = "synthetic_smoke_only"
    else:
        x_raw, subject_ids, train_datasets, sps = _load_pretrain_npz(args.data_npz)
        validation_status = "public_proxy_pretrained"

    manifest_dir = Path(args.manifest_dir) if args.manifest_dir else None
    summary = pretrain_denoiser(
        x_raw=x_raw,
        subject_ids=subject_ids,
        train_datasets=train_datasets,
        sample_rate_sps=sps,
        validation_status=validation_status,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device_pref=args.device,
        out_path=Path(args.out_path),
        manifest_dir=manifest_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
