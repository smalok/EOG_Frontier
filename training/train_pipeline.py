"""Offline training CLI for EOG Frontier binary screening branches.

Supports:
  - ``--dry-run``: backwards-compatible splitter/metrics smoke check.
  - ``--synthetic-smoke``: fast end-to-end training, CV, calibration, and
    manifest export on synthetic waveforms (always stamped
    ``synthetic_smoke_only`` with ``is_untrained_scaffold=true``).
  - ``--data-npz``: subject-wise stratified K-fold training on preprocessed
    2-channel EOG ``.npz`` datasets with optional frozen Stage 1/2 denoiser,
    OOF Youden/PR-F1 threshold calibration, and atomic ``manifest.json`` update.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .cv_split import stratified_subject_kfold
from .dataset_adapters import DATASET_REGISTRY
from .metrics import (
    aggregate_subject_predictions,
    calibrate_thresholds,
    compute_binary_metrics,
    optimize_youden_j,
)
from .onnx_export import export_branch_onnx
from .pretrain_denoising import (
    DEFAULT_SAMPLE_RATE_SPS,
    load_manifest,
    per_epoch_zscore,
    save_manifest_atomic,
    select_train_device,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    try:
        import app.ml  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.classifier import DISEASES, EEGNetBiLSTMAttention  # noqa: E402
from app.ml.stage1_autoencoder import AdaptiveAutoEncoder  # noqa: E402
from app.ml.stage2_wavelet_nn import WaveletArtifactNet  # noqa: E402

VALID_DISEASES: tuple[str, ...] = DISEASES
_EPS: float = 1e-8


def _run_dry_run(disease: str, folds: int, seed: int) -> dict[str, object]:
    """Validate dataset mapping, subject-wise CV splitting, and metrics pipeline."""
    matching_datasets = [
        spec.key for spec in DATASET_REGISTRY.values() if spec.disease_scope == disease
    ]

    # Synthetic placeholder cohorts solely to exercise splitter & metric code paths.
    n_subjects_per_class = max(folds, 5)
    subject_ids: list[str] = []
    labels: list[int] = []
    rng = np.random.default_rng(seed)

    for idx in range(n_subjects_per_class):
        for epoch in range(3):
            _ = epoch
            subject_ids.append(f"HC-{idx:03d}")
            labels.append(0)
            subject_ids.append(f"{disease}-{idx:03d}")
            labels.append(1)

    splits = stratified_subject_kfold(subject_ids, labels, n_splits=folds, seed=seed)
    overlap_count = sum(len(s.train_subjects & s.val_subjects) for s in splits)

    y_true = np.array(labels, dtype=np.int64)
    y_prob = np.clip(rng.uniform(0.05, 0.95, size=len(labels)), 0.0, 1.0)
    youden = optimize_youden_j(y_true, y_prob)
    metrics = compute_binary_metrics(y_true, y_prob, threshold=youden.threshold)

    return {
        "mode": "dry_run",
        "disease": disease,
        "folds": folds,
        "dataset_keys": matching_datasets,
        "subject_overlap_total": overlap_count,
        "example_fold0_train_subjects": len(splits[0].train_subjects),
        "example_fold0_val_subjects": len(splits[0].val_subjects),
        "synthetic_smoke_metrics": {
            "note": "Synthetic random scores only — NOT clinical model performance.",
            "auroc": metrics.auroc,
            "auprc": metrics.auprc,
            "youden_threshold": youden.threshold,
        },
    }


def _generate_synthetic_cohort(
    disease: str,
    folds: int,
    seed: int,
    epoch_len: int = 250,
    epochs_per_subject: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], str, int]:
    """Generate a synthetic 2-channel EOG cohort solely for pipeline smoke tests."""
    rng = np.random.default_rng(seed)
    n_per_class = max(folds * 4, 12)
    t = np.arange(epoch_len, dtype=np.float32) / float(DEFAULT_SAMPLE_RATE_SPS)

    xs: list[np.ndarray] = []
    ys: list[int] = []
    sids: list[str] = []

    for label in (0, 1):
        prefix = disease if label == 1 else "HC"
        for s_idx in range(n_per_class):
            sid = f"SYN-{prefix}-{s_idx:03d}"
            base_freq = float(rng.uniform(1.0, 1.8) if label == 0 else rng.uniform(2.6, 3.8))
            v_amp = float(rng.uniform(45.0, 75.0) if label == 0 else rng.uniform(80.0, 120.0))
            for _ in range(epochs_per_subject):
                ph1 = float(rng.uniform(0.0, 2.0 * math.pi))
                ph2 = float(rng.uniform(0.0, 2.0 * math.pi))
                h = 85.0 * np.sin(2.0 * math.pi * base_freq * t + ph1)
                v = v_amp * np.sin(2.0 * math.pi * (base_freq * 0.7) * t + ph2)
                if label == 1:
                    center = float(rng.uniform(0.25, 0.75)) * t[-1]
                    h += 50.0 * np.exp(-0.5 * ((t - center) / 0.04) ** 2)
                noise = rng.normal(0.0, 20.0, size=(2, epoch_len)).astype(np.float32)
                xs.append(np.vstack((h, v)).astype(np.float32) + noise)
                ys.append(label)
                sids.append(sid)

    return (
        np.stack(xs, axis=0),
        np.array(ys, dtype=np.int64),
        np.array(sids, dtype=str),
        ["synthetic_smoke"],
        "2ch_eog_synthetic_smoke",
        DEFAULT_SAMPLE_RATE_SPS,
    )


def _load_classification_npz(
    paths: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], str, int]:
    """Load and concatenate preprocessed ``.npz`` files preserving subject IDs."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    sids: list[str] = []
    dataset_keys: list[str] = []
    channel_modes: list[str] = []
    epoch_len_ref: int | None = None
    sps_ref: int = DEFAULT_SAMPLE_RATE_SPS

    for raw_path in paths:
        p = Path(raw_path)
        if not p.exists():
            raise FileNotFoundError(f"Dataset file not found: {p}")
        with np.load(p, allow_pickle=False) as data:
            x = np.asarray(data["X"], dtype=np.float32)
            y = np.asarray(data["y"], dtype=np.int64).reshape(-1)
            subj = [str(s) for s in data["subject_ids"].tolist()]

            if x.ndim != 3 or x.shape[1] != 2:
                raise ValueError(f"{p}: expected X shape (N, 2, L), got {x.shape}")
            if x.shape[2] < 64:
                raise ValueError(f"{p}: epoch_len must be >= 64, got {x.shape[2]}")
            if not np.all(np.isfinite(x)):
                raise ValueError(f"{p}: X contains NaN or Inf values")
            if y.size != x.shape[0] or len(subj) != x.shape[0]:
                raise ValueError(f"{p}: mismatched sample counts across X, y, subject_ids")
            if not np.all(np.isin(y, (0, 1))):
                raise ValueError(f"{p}: y must contain only 0 and 1 values")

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
            ch_mode = str(meta.get("channel_mode") or "2ch_eog_proxy")
            if ch_mode not in channel_modes:
                channel_modes.append(ch_mode)
            if "sample_rate_sps" in meta:
                sps_ref = int(meta["sample_rate_sps"])

            xs.append(x)
            ys.append(y)
            sids.extend(subj)

    channel_mode = channel_modes[0] if len(channel_modes) == 1 else "+".join(channel_modes)
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(ys, axis=0),
        np.array(sids, dtype=str),
        dataset_keys,
        channel_mode,
        sps_ref,
    )


def _apply_frozen_denoiser(
    x_norm: np.ndarray,
    denoiser_path: Path,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Apply frozen Stage 1->2 denoiser matching backend inference normalization."""
    if not denoiser_path.exists():
        raise FileNotFoundError(f"Pretrained denoiser checkpoint not found: {denoiser_path}")
    ckpt = torch.load(denoiser_path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or "stage1_state_dict" not in ckpt or "stage2_state_dict" not in ckpt:
        raise ValueError(
            f"{denoiser_path}: expected keys 'stage1_state_dict' and 'stage2_state_dict'"
        )

    stage1 = AdaptiveAutoEncoder(in_channels=2).to(device).eval()
    stage2 = WaveletArtifactNet(in_channels=2, levels=3).to(device).eval()
    stage1.load_state_dict(ckpt["stage1_state_dict"], strict=True)
    stage2.load_state_dict(ckpt["stage2_state_dict"], strict=True)

    outputs: list[np.ndarray] = []
    step = max(1, batch_size)
    with torch.inference_mode():
        for start in range(0, x_norm.shape[0], step):
            batch_t = torch.from_numpy(x_norm[start : start + step]).to(device, non_blocking=True)
            s1_out = stage1(batch_t)
            s2_out, _ = stage2(s1_out)
            # Match TwoStageDenoiser.denoise_tensor on-device re-normalization.
            s2_mean = s2_out.mean(dim=2, keepdim=True)
            s2_std = s2_out.std(dim=2, keepdim=True, unbiased=False).clamp_min(_EPS)
            s2_ready = (s2_out - s2_mean) / s2_std
            outputs.append(s2_ready.cpu().numpy().astype(np.float32))

    return np.concatenate(outputs, axis=0)


def _augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Light train-only augmentation: polarity-preserving scale, shift, jitter."""
    bsz, _, length = x.shape
    scale = torch.empty((bsz, 1, 1), device=x.device, dtype=x.dtype).uniform_(0.9, 1.1)
    out = x * scale
    shifts = torch.randint(-4, 5, (bsz,), device=x.device).tolist()
    if any(s != 0 for s in shifts):
        idx = torch.arange(length, device=x.device).unsqueeze(0).expand(bsz, length)
        shift_t = torch.tensor(shifts, device=x.device).unsqueeze(1)
        gather_idx = ((idx - shift_t) % length).unsqueeze(1).expand_as(out)
        out = torch.gather(out, dim=2, index=gather_idx)
    out = out + torch.randn_like(out) * 0.05
    return out


def _evaluate_model(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, ...]],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return ``(mean_loss, y_true, y_prob)`` over ``loader``."""
    model.eval()
    loss_sum = 0.0
    total = 0
    probs: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    with torch.inference_mode():
        for xb, yb in loader:
            xt = xb.to(device, non_blocking=True)
            yt = yb.to(device, non_blocking=True)
            logits, _ = model(xt)
            logits_flat = logits.squeeze(-1)
            loss = criterion(logits_flat, yt)
            bsz = int(xt.shape[0])
            loss_sum += float(loss.item()) * bsz
            total += bsz
            probs.append(torch.sigmoid(logits_flat).cpu().numpy())
            targets.append(yt.cpu().numpy())

    return (
        loss_sum / max(total, 1),
        np.concatenate(targets, axis=0).astype(np.int64),
        np.concatenate(probs, axis=0).astype(np.float64),
    )


def _mean_std_metrics(items: list[dict[str, float]], prefix_oof: dict[str, float]) -> dict[str, float]:
    """Summarize fold metric dicts as mean/std alongside pooled OOF metrics."""
    out: dict[str, float] = {}
    for key in ("auroc", "auprc", "sensitivity", "specificity", "f1"):
        vals = np.array([item[key] for item in items], dtype=np.float64)
        out[f"{key}_mean"] = round(float(vals.mean()), 6)
        out[f"{key}_std"] = round(float(vals.std(ddof=0)), 6)
        out[f"oof_{key}"] = round(float(prefix_oof[key]), 6)
    return out


def _clone_state_dict_cpu(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def run_cv_training(
    disease: str,
    x_raw: np.ndarray,
    y_all: np.ndarray,
    subject_ids: np.ndarray,
    dataset_keys: list[str],
    channel_mode: str,
    sample_rate_sps: int,
    *,
    folds: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    seed: int,
    device_pref: str,
    output_dir: Path,
    model_version: str | None,
    validation_status: str,
    pretrained_denoiser: Path | None,
    max_epochs_train: int | None,
    export_onnx: bool = False,
) -> dict[str, Any]:
    """Run subject-wise stratified K-fold training, OOF calibration, and export."""
    device = select_train_device(device_pref)

    # Exact train/serve parity: per-epoch per-channel z-score, then optional frozen denoiser.
    x_norm = per_epoch_zscore(x_raw)
    if pretrained_denoiser is not None:
        x_feat = _apply_frozen_denoiser(
            x_norm, denoiser_path=pretrained_denoiser, device=device, batch_size=batch_size
        )
    else:
        x_feat = x_norm

    splits = stratified_subject_kfold(
        subject_ids.tolist(), y_all.tolist(), n_splits=folds, seed=seed
    )
    overlap_total = sum(len(s.train_subjects & s.val_subjects) for s in splits)
    if overlap_total != 0:
        raise RuntimeError(f"Subject leakage detected: overlap_total={overlap_total}")

    oof_prob = np.zeros(y_all.shape[0], dtype=np.float64)
    fold_states: list[dict[str, torch.Tensor]] = []
    fold_selection_scores: list[tuple[float, float, int]] = []
    fold_epoch_counts: list[dict[str, int]] = []

    for split in splits:
        fold_seed = seed + split.fold * 1009
        torch.manual_seed(fold_seed)
        np.random.seed(fold_seed)

        tr_idx = split.train_indices
        if max_epochs_train is not None and len(tr_idx) > max_epochs_train:
            rng_sub = np.random.default_rng(fold_seed)
            neg_tr = tr_idx[y_all[tr_idx] == 0]
            pos_tr = tr_idx[y_all[tr_idx] == 1]
            half = max(1, max_epochs_train // 2)
            n_neg_keep = min(len(neg_tr), half)
            n_pos_keep = min(len(pos_tr), max_epochs_train - n_neg_keep)
            sel_neg = rng_sub.choice(neg_tr, size=n_neg_keep, replace=False) if n_neg_keep > 0 else np.array([], dtype=np.int64)
            sel_pos = rng_sub.choice(pos_tr, size=n_pos_keep, replace=False) if n_pos_keep > 0 else np.array([], dtype=np.int64)
            tr_idx = np.concatenate((sel_neg, sel_pos))

        va_idx = split.val_indices
        y_tr = y_all[tr_idx]
        n_pos_tr = int(np.sum(y_tr == 1))
        n_neg_tr = int(np.sum(y_tr == 0))
        pos_weight = torch.tensor(
            [n_neg_tr / float(max(n_pos_tr, 1))], dtype=torch.float32, device=device
        )

        train_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(x_feat[tr_idx]),
                torch.from_numpy(y_tr.astype(np.float32)),
            ),
            batch_size=max(1, batch_size),
            shuffle=True,
        )
        val_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(x_feat[va_idx]),
                torch.from_numpy(y_all[va_idx].astype(np.float32)),
            ),
            batch_size=max(1, batch_size),
            shuffle=False,
        )

        model = EEGNetBiLSTMAttention(channels=2).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

        best_key = (-1.0, float("-inf"))
        best_state = _clone_state_dict_cpu(model)
        best_val_probs = np.full(va_idx.shape[0], 0.5, dtype=np.float64)
        best_epoch = 0
        no_improve = 0

        for epoch in range(1, epochs + 1):
            model.train()
            for xb, yb in train_loader:
                xt = _augment_batch(xb.to(device, non_blocking=True))
                yt = yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(xt)
                loss = criterion(logits.squeeze(-1), yt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()

            val_loss, val_y_true, val_y_prob = _evaluate_model(model, val_loader, criterion, device)
            val_m = compute_binary_metrics(val_y_true, val_y_prob, threshold=0.5)
            score_key = (float(val_m.auroc), -float(val_loss))
            if score_key > best_key:
                best_key = score_key
                best_epoch = epoch
                best_state = _clone_state_dict_cpu(model)
                best_val_probs = val_y_prob
                no_improve = 0
            else:
                no_improve += 1
                if patience > 0 and no_improve >= patience:
                    break

        oof_prob[va_idx] = best_val_probs
        fold_states.append(best_state)
        fold_selection_scores.append((best_key[0], best_key[1], split.fold))
        fold_epoch_counts.append(
            {
                "fold": split.fold,
                "best_epoch": best_epoch,
                "train_epochs": int(len(tr_idx)),
                "val_epochs": int(len(va_idx)),
                "train_subjects": len(split.train_subjects),
                "val_subjects": len(split.val_subjects),
            }
        )

    # Calibrate strictly on out-of-fold validation predictions.
    cal = calibrate_thresholds(y_all, oof_prob)
    thr_initial = cal["initial"]
    thr_manifest = {
        "initial": cal["initial"],
        "high": cal["high"],
        "confirm": cal["confirm"],
    }

    oof_epoch_m = compute_binary_metrics(y_all, oof_prob, threshold=thr_initial)
    y_subj_all, p_subj_all, _ = aggregate_subject_predictions(
        subject_ids.tolist(), y_all, oof_prob
    )
    oof_subj_m = compute_binary_metrics(y_subj_all, p_subj_all, threshold=thr_initial)

    fold_epoch_metrics: list[dict[str, float]] = []
    fold_subj_metrics: list[dict[str, float]] = []
    fold_metrics_out: list[dict[str, Any]] = []

    for split, counts in zip(splits, fold_epoch_counts, strict=True):
        va_idx = split.val_indices
        em = compute_binary_metrics(y_all[va_idx], oof_prob[va_idx], threshold=thr_initial)
        ys_f, ps_f, _ = aggregate_subject_predictions(
            subject_ids[va_idx].tolist(), y_all[va_idx], oof_prob[va_idx]
        )
        sm = compute_binary_metrics(ys_f, ps_f, threshold=thr_initial)

        em_dict = {
            "auroc": em.auroc,
            "auprc": em.auprc,
            "sensitivity": em.sensitivity,
            "specificity": em.specificity,
            "f1": em.f1,
        }
        sm_dict = {
            "auroc": sm.auroc,
            "auprc": sm.auprc,
            "sensitivity": sm.sensitivity,
            "specificity": sm.specificity,
            "f1": sm.f1,
        }
        fold_epoch_metrics.append(em_dict)
        fold_subj_metrics.append(sm_dict)
        fold_metrics_out.append({**counts, "epoch": em_dict, "subject": sm_dict})

    cv_metrics_epoch = _mean_std_metrics(
        fold_epoch_metrics,
        {
            "auroc": oof_epoch_m.auroc,
            "auprc": oof_epoch_m.auprc,
            "sensitivity": oof_epoch_m.sensitivity,
            "specificity": oof_epoch_m.specificity,
            "f1": oof_epoch_m.f1,
        },
    )
    cv_metrics_subject = _mean_std_metrics(
        fold_subj_metrics,
        {
            "auroc": oof_subj_m.auroc,
            "auprc": oof_subj_m.auprc,
            "sensitivity": oof_subj_m.sensitivity,
            "specificity": oof_subj_m.specificity,
            "f1": oof_subj_m.f1,
        },
    )

    # Export fold checkpoint with highest val AUROC (tie-break lower val loss).
    best_tuple = max(fold_selection_scores, key=lambda t: (t[0], t[1]))
    best_fold = int(best_tuple[2])
    best_state = fold_states[best_fold]

    is_smoke = validation_status == "synthetic_smoke_only"
    is_untrained_scaffold = is_smoke
    if model_version is not None:
        resolved_version = model_version
    elif is_smoke:
        resolved_version = f"{disease.lower()}-smoke-v0.0"
    elif validation_status == "clinical_hardware_validated":
        resolved_version = f"{disease.lower()}-hw-v1.0"
    else:
        resolved_version = f"{disease.lower()}-proxy-v1.0"

    if is_smoke:
        caveat = (
            "Synthetic smoke test weights ONLY — generated from artificial waveforms "
            "to verify pipeline integrity. NOT clinical or proxy performance."
        )
    elif validation_status == "public_proxy_cv_trained":
        caveat = (
            "Trained on public EEG/EOG proxy datasets (not hardware-matched ADS1299 "
            "2-channel Ag/AgCl EOG). Requires IRB-approved clinical validation before "
            "any diagnostic claim."
        )
    else:
        caveat = "Requires ongoing site monitoring and IEC 60601-1 safety governance."

    n_subjects_pos = int(np.sum(y_subj_all == 1))
    n_subjects_neg = int(np.sum(y_subj_all == 0))
    epoch_len = int(x_raw.shape[2])

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = f"{disease.lower()}_best.pt"
    ckpt_path = output_dir / ckpt_name
    torch.save(
        {
            "state_dict": best_state,
            "disease": disease,
            "model_version": resolved_version,
            "validation_status": validation_status,
            "is_untrained_scaffold": is_untrained_scaffold,
            "best_fold": best_fold,
            "epoch_len": epoch_len,
            "sample_rate_sps": int(sample_rate_sps),
            "thresholds": thr_manifest,
            "cv_metrics_epoch": cv_metrics_epoch,
            "cv_metrics_subject": cv_metrics_subject,
        },
        ckpt_path,
    )
    ckpt_sha256 = sha256_file(ckpt_path)

    onnx_meta: dict[str, Any] = {}
    if export_onnx:
        onnx_name = f"{disease.lower()}_best.onnx"
        onnx_path = output_dir / onnx_name
        onnx_sha256, onnx_max_diff = export_branch_onnx(
            best_state, onnx_path, epoch_len=epoch_len, seed=seed
        )
        onnx_meta = {
            "onnx_file": onnx_name,
            "onnx_sha256": onnx_sha256,
            "onnx_parity_max_diff": onnx_max_diff,
        }

    manifest_path = output_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    manifest["branches"][disease] = {
        "file": ckpt_name,
        "sha256": ckpt_sha256,
        **onnx_meta,
        "model_version": resolved_version,
        "validation_status": validation_status,
        "is_untrained_scaffold": is_untrained_scaffold,
        "dataset_keys": dataset_keys,
        "channel_mode": channel_mode,
        "sample_rate_sps": int(sample_rate_sps),
        "epoch_len": epoch_len,
        "n_subjects_pos": n_subjects_pos,
        "n_subjects_neg": n_subjects_neg,
        "n_epochs": int(y_all.size),
        "folds": int(folds),
        "best_fold": best_fold,
        "thresholds": thr_manifest,
        "cv_metrics_epoch": cv_metrics_epoch,
        "cv_metrics_subject": cv_metrics_subject,
        "fold_metrics": fold_metrics_out,
        "caveat": caveat,
    }
    save_manifest_atomic(manifest_path, manifest)

    return {
        "mode": "synthetic_smoke" if is_smoke else "cv_train",
        "disease": disease,
        "device": str(device),
        "model_version": resolved_version,
        "validation_status": validation_status,
        "is_untrained_scaffold": is_untrained_scaffold,
        "checkpoint_path": str(ckpt_path),
        "sha256": ckpt_sha256,
        **onnx_meta,
        "manifest_path": str(manifest_path),
        "subject_overlap_total": overlap_total,
        "folds": int(folds),
        "best_fold": best_fold,
        "dataset_keys": dataset_keys,
        "channel_mode": channel_mode,
        "sample_rate_sps": int(sample_rate_sps),
        "epoch_len": epoch_len,
        "n_subjects_pos": n_subjects_pos,
        "n_subjects_neg": n_subjects_neg,
        "n_epochs": int(y_all.size),
        "pretrained_denoiser": str(pretrained_denoiser) if pretrained_denoiser else None,
        "thresholds": thr_manifest,
        "threshold_calibration": cal,
        "cv_metrics_epoch": cv_metrics_epoch,
        "cv_metrics_subject": cv_metrics_subject,
        "caveat": caveat,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EOG Frontier offline training CLI (excluded from production)."
    )
    parser.add_argument("--disease", choices=VALID_DISEASES, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--data-npz",
        nargs="+",
        default=None,
        help="One or more preprocessed .npz files (X, y, subject_ids, metadata_json).",
    )
    parser.add_argument(
        "--pretrained-denoiser",
        type=str,
        default=None,
        help="Optional denoiser checkpoint (.pt) applied frozen before classifier input.",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-dir", type=str, default="artifacts/models")
    parser.add_argument("--model-version", type=str, default=None)
    parser.add_argument(
        "--validation-status",
        choices=("public_proxy_cv_trained", "clinical_hardware_validated"),
        default="public_proxy_cv_trained",
    )
    parser.add_argument(
        "--max-epochs-train",
        type=int,
        default=None,
        help="Optional cap on training samples per fold for quick debugging.",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Train on synthetic 2-channel EOG waveforms to smoke-test CV & export.",
    )
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="Also export verified standalone <disease>_best.onnx artifact into --output-dir.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        summary = _run_dry_run(disease=args.disease, folds=args.folds, seed=args.seed)
        print(json.dumps(summary, indent=2))
        return 0

    if not args.data_npz and not args.synthetic_smoke:
        if args.disease == "MS":
            print(
                "No public standalone raw 2-channel EOG Multiple Sclerosis (MS) dataset is "
                "available on OpenNeuro, PhysioNet, or Kaggle. Pre-train Stage 1/2 denoising "
                "on healthy EOG/ET data and fine-tune locally under IRB approval per "
                "training/MS_TRANSFER_PROTOCOL.md."
            )
            return 0
        matching = [
            spec.accession
            for spec in DATASET_REGISTRY.values()
            if spec.disease_scope == args.disease
        ]
        print(
            f"Training scaffold for {args.disease} requires local datasets under data/raw/ "
            f"(registered sources: {', '.join(matching)}). Pass --data-npz <file.npz>, "
            "--synthetic-smoke, or --dry-run."
        )
        return 0

    if args.synthetic_smoke:
        # Always stamp synthetic runs as smoke-only scaffolds regardless of CLI flags.
        x_raw, y_all, subject_ids, dataset_keys, channel_mode, sps = _generate_synthetic_cohort(
            disease=args.disease,
            folds=args.folds,
            seed=args.seed,
        )
        validation_status = "synthetic_smoke_only"
    else:
        x_raw, y_all, subject_ids, dataset_keys, channel_mode, sps = _load_classification_npz(
            args.data_npz
        )
        validation_status = args.validation_status

    denoiser_path = Path(args.pretrained_denoiser) if args.pretrained_denoiser else None
    result = run_cv_training(
        disease=args.disease,
        x_raw=x_raw,
        y_all=y_all,
        subject_ids=subject_ids,
        dataset_keys=dataset_keys,
        channel_mode=channel_mode,
        sample_rate_sps=sps,
        folds=args.folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        device_pref=args.device,
        output_dir=Path(args.output_dir),
        model_version=args.model_version,
        validation_status=validation_status,
        pretrained_denoiser=denoiser_path,
        max_epochs_train=args.max_epochs_train,
        export_onnx=args.export_onnx,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
