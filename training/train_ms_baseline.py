"""Train the honest MS synthetic biomarker baseline using real healthy EOG/PSG data.

Because no standalone public raw 2-channel EOG Multiple Sclerosis (MS) benchmark
exists, this script:
  1. Loads REAL healthy control epochs from already-preprocessed public datasets
     (``ds004348_pretrain.npz``, ``ds007338_pretrain.npz``, and ``y == 0`` healthy
     controls from ``ds007526_pd.npz``), namespaced by dataset so subject IDs
     cannot collide.
  2. Splits the unique base healthy ``subject_id``s into 5 folds FIRST so zero
     subjects (and zero synthetic pairs) ever cross between train and validation.
  3. Synthesizes biophysically grounded MS variants (INO slowing, 2-6 Hz
     pendular/sawtooth nystagmus, disconjugate skew/lag) strictly inside each
     fold's split, with matched jitter and identical 0.5-40 Hz + 50 Hz notch
     filtering applied to both healthy and synthetic MS epochs.
  4. Runs exact train/serve tensor parity (per-epoch z-score -> frozen Stage 1/2
     denoiser -> re-normalize) into ``EEGNetBiLSTMAttention(channels=2)``.
  5. Exports ``ms_best.pt`` and parity-verified ``ms_best.onnx`` into
     ``artifacts/models/`` and stamps ``validation_status:
     "synthetic_biomarker_baseline"`` explicitly in ``manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import KFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .metrics import (
    aggregate_subject_predictions,
    calibrate_thresholds,
    compute_binary_metrics,
)
from .ms_synthesis import augment_healthy_epoch, synthesize_ms_epoch
from .onnx_export import export_branch_onnx
from .pretrain_denoising import (
    DEFAULT_SAMPLE_RATE_SPS,
    load_manifest,
    per_epoch_zscore,
    save_manifest_atomic,
    select_train_device,
    sha256_file,
)
from .train_pipeline import (
    _apply_frozen_denoiser,
    _clone_state_dict_cpu,
    _evaluate_model,
    _mean_std_metrics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    try:
        import app.ml  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.classifier import EEGNetBiLSTMAttention  # noqa: E402

DEFAULT_HEALTHY_SOURCES: tuple[tuple[str, str, int], ...] = (
    ("ds004348_wake", "data/processed/ds004348_pretrain.npz", 80),
    ("ds007338", "data/processed/ds007338_pretrain.npz", 80),
    ("ds007526_rest_hc", "data/processed/ds007526_pd.npz", 60),
)

MS_VALIDATION_STATUS = "synthetic_biomarker_baseline"
MS_CAVEAT = (
    "SYNTHETIC BIOMARKER BASELINE — NOT clinically validated. Trained on real healthy "
    "public EOG/PSG baselines with biophysically synthesized INO slowing, nystagmus "
    "(2–6 Hz), and disconjugate skew/lag perturbations (PMC12891262 / arXiv:2506.08517v1). "
    "Requires IRB-approved human MS 2-channel EOG collection before any clinical use."
)


def _select_evenly(arr: np.ndarray, max_count: int) -> np.ndarray:
    if max_count <= 0 or arr.shape[0] <= max_count:
        return arr
    idx = np.linspace(0, arr.shape[0] - 1, num=max_count, dtype=int)
    return arr[idx]


def load_real_healthy_pool(
    sources: Sequence[tuple[str, Path, int]],
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    """Load strictly healthy (``y == 0``) epochs with namespaced subject IDs."""
    x_chunks: list[np.ndarray] = []
    sid_chunks: list[str] = []
    source_counts: dict[str, int] = {}

    for key, path, max_per_subj in sources:
        if not path.is_file():
            raise FileNotFoundError(f"Healthy source dataset not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            x = np.asarray(data["X"], dtype=np.float32)
            y = np.asarray(data["y"], dtype=np.int64).reshape(-1)
            raw_sids = [str(s) for s in data["subject_ids"].tolist()]

        hc_mask = y == 0
        x_hc = x[hc_mask]
        sids_hc = [sid for sid, keep in zip(raw_sids, hc_mask.tolist(), strict=True) if keep]

        by_subj: dict[str, list[int]] = {}
        for idx, sid in enumerate(sids_hc):
            by_subj.setdefault(sid, []).append(idx)

        kept_subjects = 0
        for sid in sorted(by_subj):
            idxs = np.array(by_subj[sid], dtype=np.int64)
            subj_x = _select_evenly(x_hc[idxs], max_per_subj)
            if subj_x.shape[0] == 0:
                continue
            ns_sid = f"{key}:{sid}"
            x_chunks.append(subj_x)
            sid_chunks.extend([ns_sid] * int(subj_x.shape[0]))
            kept_subjects += 1
        source_counts[key] = kept_subjects

    if not x_chunks:
        raise ValueError("No healthy control epochs found across configured sources.")

    x_all = np.concatenate(x_chunks, axis=0)
    sids_all = np.array(sid_chunks, dtype=str)
    unique_keys = list(source_counts.keys())
    return x_all, sids_all, unique_keys, source_counts


def _build_paired_split(
    x_healthy: np.ndarray,
    sids_healthy: np.ndarray,
    *,
    subject_adduct_map: dict[str, int],
    seed: int,
    sps: int,
    notch_hz: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build matched healthy (0) and synthetic MS (1) epochs inside one split."""
    rng = np.random.default_rng(seed)
    n = x_healthy.shape[0]
    x_hc_out = np.empty_like(x_healthy, dtype=np.float32)
    x_ms_out = np.empty_like(x_healthy, dtype=np.float32)

    for idx in range(n):
        sid = str(sids_healthy[idx])
        ep = x_healthy[idx]
        x_hc_out[idx] = augment_healthy_epoch(ep, rng=rng, sps=sps, notch_hz=notch_hz)
        x_ms_out[idx] = synthesize_ms_epoch(
            ep,
            rng=rng,
            sps=sps,
            adduct_side=subject_adduct_map[sid],
            notch_hz=notch_hz,
        )

    x_pair = np.concatenate((x_hc_out, x_ms_out), axis=0)
    y_pair = np.concatenate(
        (np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)),
        axis=0,
    )
    sid_pair = np.concatenate((sids_healthy, sids_healthy), axis=0)
    return x_pair, y_pair, sid_pair


def train_ms_baseline(
    *,
    sources: Sequence[tuple[str, Path, int]],
    pretrained_denoiser: Path | None,
    folds: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    seed: int,
    device_pref: str,
    output_dir: Path,
    model_version: str,
    notch_hz: float | None,
    export_onnx: bool,
) -> dict[str, Any]:
    """Run zero-leakage subject-wise K-fold CV for the MS synthetic biomarker baseline."""
    device = select_train_device(device_pref)
    x_hc_all, sids_hc_all, dataset_keys, source_subject_counts = load_real_healthy_pool(sources)
    unique_subjects = sorted(set(sids_hc_all.tolist()))
    if len(unique_subjects) < folds:
        raise ValueError(
            f"Need at least {folds} healthy subjects for {folds}-fold CV, got {len(unique_subjects)}"
        )

    rng_side = np.random.default_rng(seed)
    subject_adduct_map = {sid: int(rng_side.choice([-1, 1])) for sid in unique_subjects}

    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    subj_arr = np.array(unique_subjects, dtype=object)

    oof_y_list: list[np.ndarray] = []
    oof_p_list: list[np.ndarray] = []
    oof_sid_list: list[str] = []
    oof_fold_slices: list[tuple[int, int, int, int, int, int, int]] = []
    fold_states: list[dict[str, torch.Tensor]] = []
    fold_scores: list[tuple[float, float, int]] = []
    overlap_total = 0
    cursor = 0

    for fold_idx, (tr_sub_i, va_sub_i) in enumerate(kf.split(subj_arr)):
        tr_subs = frozenset(str(s) for s in subj_arr[tr_sub_i].tolist())
        va_subs = frozenset(str(s) for s in subj_arr[va_sub_i].tolist())
        overlap_total += len(tr_subs & va_subs)

        tr_mask = np.array([str(s) in tr_subs for s in sids_hc_all], dtype=bool)
        va_mask = np.array([str(s) in va_subs for s in sids_hc_all], dtype=bool)

        fold_seed = seed + fold_idx * 1009
        torch.manual_seed(fold_seed)
        np.random.seed(fold_seed)

        # Synthesize strictly within each split (independent RNGs) — zero pair/subject leakage.
        x_tr_raw, y_tr, _ = _build_paired_split(
            x_hc_all[tr_mask],
            sids_hc_all[tr_mask],
            subject_adduct_map=subject_adduct_map,
            seed=fold_seed,
            sps=DEFAULT_SAMPLE_RATE_SPS,
            notch_hz=notch_hz,
        )
        x_va_raw, y_va, sid_va = _build_paired_split(
            x_hc_all[va_mask],
            sids_hc_all[va_mask],
            subject_adduct_map=subject_adduct_map,
            seed=fold_seed + 50_000,
            sps=DEFAULT_SAMPLE_RATE_SPS,
            notch_hz=notch_hz,
        )

        # Exact train/serve parity: per-epoch z-score -> optional frozen denoiser.
        x_tr_feat = per_epoch_zscore(x_tr_raw)
        x_va_feat = per_epoch_zscore(x_va_raw)
        if pretrained_denoiser is not None:
            x_tr_feat = _apply_frozen_denoiser(
                x_tr_feat, denoiser_path=pretrained_denoiser, device=device, batch_size=batch_size
            )
            x_va_feat = _apply_frozen_denoiser(
                x_va_feat, denoiser_path=pretrained_denoiser, device=device, batch_size=batch_size
            )

        train_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(x_tr_feat),
                torch.from_numpy(y_tr.astype(np.float32)),
            ),
            batch_size=max(1, batch_size),
            shuffle=True,
        )
        val_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(x_va_feat),
                torch.from_numpy(y_va.astype(np.float32)),
            ),
            batch_size=max(1, batch_size),
            shuffle=False,
        )

        model = EEGNetBiLSTMAttention(channels=2).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

        best_key = (-1.0, float("-inf"))
        best_state = _clone_state_dict_cpu(model)
        best_val_probs = np.full(y_va.shape[0], 0.5, dtype=np.float64)
        best_epoch = 0
        no_improve = 0

        for epoch in range(1, epochs + 1):
            model.train()
            for xb, yb in train_loader:
                xt = xb.to(device, non_blocking=True)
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

        end = cursor + int(y_va.shape[0])
        oof_y_list.append(y_va)
        oof_p_list.append(best_val_probs)
        oof_sid_list.extend(sid_va.tolist())
        oof_fold_slices.append(
            (fold_idx, best_epoch, int(y_tr.size), int(y_va.size), len(tr_subs), len(va_subs), cursor)
        )
        fold_states.append(best_state)
        fold_scores.append((best_key[0], best_key[1], fold_idx))
        cursor = end

    if overlap_total != 0:
        raise RuntimeError(f"Subject leakage detected: overlap_total={overlap_total}")

    oof_y = np.concatenate(oof_y_list, axis=0)
    oof_p = np.concatenate(oof_p_list, axis=0)
    # Note: for subject-level aggregation across paired HC + synth-MS epochs of each val subject,
    # append ":hc" / ":ms" solely inside aggregation so each pair keeps its own true binary label!
    oof_pair_sids = [
        f"{sid}:{'ms' if lbl == 1 else 'hc'}"
        for sid, lbl in zip(oof_sid_list, oof_y.tolist(), strict=True)
    ]

    cal = calibrate_thresholds(oof_y, oof_p)
    thr_initial = cal["initial"]
    thr_manifest = {
        "initial": cal["initial"],
        "high": cal["high"],
        "confirm": cal["confirm"],
    }

    oof_epoch_m = compute_binary_metrics(oof_y, oof_p, threshold=thr_initial)
    y_subj_all, p_subj_all, _ = aggregate_subject_predictions(oof_pair_sids, oof_y, oof_p)
    oof_subj_m = compute_binary_metrics(y_subj_all, p_subj_all, threshold=thr_initial)

    fold_epoch_metrics: list[dict[str, float]] = []
    fold_subj_metrics: list[dict[str, float]] = []
    fold_metrics_out: list[dict[str, Any]] = []

    for fold_idx, best_ep, tr_ep, va_ep, tr_sub_n, va_sub_n, start in oof_fold_slices:
        sl = slice(start, start + va_ep)
        em = compute_binary_metrics(oof_y[sl], oof_p[sl], threshold=thr_initial)
        ys_f, ps_f, _ = aggregate_subject_predictions(oof_pair_sids[sl], oof_y[sl], oof_p[sl])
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
        fold_metrics_out.append(
            {
                "fold": fold_idx,
                "best_epoch": best_ep,
                "train_epochs": tr_ep,
                "val_epochs": va_ep,
                "train_subjects": tr_sub_n,
                "val_subjects": va_sub_n,
                "epoch": em_dict,
                "subject": sm_dict,
            }
        )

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

    best_fold = int(max(fold_scores, key=lambda t: (t[0], t[1]))[2])
    best_state = fold_states[best_fold]
    epoch_len = int(x_hc_all.shape[2])

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = "ms_best.pt"
    ckpt_path = output_dir / ckpt_name
    torch.save(
        {
            "state_dict": best_state,
            "disease": "MS",
            "model_version": model_version,
            "validation_status": MS_VALIDATION_STATUS,
            "is_untrained_scaffold": False,
            "best_fold": best_fold,
            "epoch_len": epoch_len,
            "sample_rate_sps": DEFAULT_SAMPLE_RATE_SPS,
            "thresholds": thr_manifest,
            "cv_metrics_epoch": cv_metrics_epoch,
            "cv_metrics_subject": cv_metrics_subject,
        },
        ckpt_path,
    )
    ckpt_sha256 = sha256_file(ckpt_path)

    onnx_meta: dict[str, Any] = {}
    if export_onnx:
        onnx_name = "ms_best.onnx"
        onnx_path = output_dir / onnx_name
        onnx_sha, onnx_diff = export_branch_onnx(
            best_state, onnx_path, epoch_len=epoch_len, seed=seed
        )
        onnx_meta = {
            "onnx_file": onnx_name,
            "onnx_sha256": onnx_sha,
            "onnx_parity_max_diff": onnx_diff,
        }

    synthesis_spec = {
        "biomarkers": [
            "INO_asymmetric_adducting_saccade_slowing",
            "nystagmus_2_6hz_pendular_or_sawtooth",
            "disconjugate_gaze_lag_4_20ms_and_skew",
        ],
        "references": ["PMC12891262", "arXiv:2506.08517v1"],
        "healthy_source_subjects": source_subject_counts,
        "n_real_healthy_subjects": len(unique_subjects),
        "n_real_healthy_epochs": int(x_hc_all.shape[0]),
        "matched_jitter_both_classes": True,
        "notch_hz": notch_hz,
    }

    manifest_path = output_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    manifest["branches"]["MS"] = {
        "file": ckpt_name,
        "sha256": ckpt_sha256,
        **onnx_meta,
        "model_version": model_version,
        "validation_status": MS_VALIDATION_STATUS,
        "is_untrained_scaffold": False,
        "dataset_keys": dataset_keys,
        "channel_mode": "dedicated_eog+frontal_eeg_proxy+synthetic_ms_biomarkers",
        "sample_rate_sps": DEFAULT_SAMPLE_RATE_SPS,
        "epoch_len": epoch_len,
        "n_subjects_pos": len(unique_subjects),
        "n_subjects_neg": len(unique_subjects),
        "n_epochs": int(oof_y.size),
        "folds": int(folds),
        "best_fold": best_fold,
        "thresholds": thr_manifest,
        "cv_metrics_epoch": cv_metrics_epoch,
        "cv_metrics_subject": cv_metrics_subject,
        "fold_metrics": fold_metrics_out,
        "synthesis_spec": synthesis_spec,
        "caveat": MS_CAVEAT,
    }
    save_manifest_atomic(manifest_path, manifest)

    return {
        "mode": "ms_synthetic_biomarker_baseline",
        "disease": "MS",
        "device": str(device),
        "model_version": model_version,
        "validation_status": MS_VALIDATION_STATUS,
        "is_untrained_scaffold": False,
        "checkpoint_path": str(ckpt_path),
        "sha256": ckpt_sha256,
        **onnx_meta,
        "manifest_path": str(manifest_path),
        "subject_overlap_total": overlap_total,
        "folds": int(folds),
        "best_fold": best_fold,
        "n_real_healthy_subjects": len(unique_subjects),
        "n_real_healthy_epochs": int(x_hc_all.shape[0]),
        "n_oof_epochs": int(oof_y.size),
        "thresholds": thr_manifest,
        "threshold_calibration": cal,
        "cv_metrics_epoch": cv_metrics_epoch,
        "cv_metrics_subject": cv_metrics_subject,
        "synthesis_spec": synthesis_spec,
        "caveat": MS_CAVEAT,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train MS synthetic biomarker baseline from real healthy public EOG/PSG data."
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--notch-hz", type=float, default=50.0)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--pretrained-denoiser",
        type=str,
        default="checkpoints/denoiser_pretrained.pt",
    )
    parser.add_argument("--output-dir", type=str, default="artifacts/models")
    parser.add_argument("--model-version", type=str, default="ms-synth-baseline-v1.0")
    parser.add_argument("--export-onnx", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    sources = [(key, Path(rel), cap) for key, rel, cap in DEFAULT_HEALTHY_SOURCES]
    denoiser = Path(args.pretrained_denoiser) if args.pretrained_denoiser else None
    notch_hz = None if args.notch_hz <= 0 else float(args.notch_hz)
    result = train_ms_baseline(
        sources=sources,
        pretrained_denoiser=denoiser,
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
        notch_hz=notch_hz,
        export_onnx=args.export_onnx,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
