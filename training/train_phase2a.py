"""Phase 2A offline training: cross-disease negatives, 5-fold bagged ONNX, OOF calibration.

Addresses every root cause from the Read-Only ML Audit:
  1. Uses the fixed bipolar ds007526 derivation (EOG1-EOG4, 0.5*(Fp1+Fp2)-CAR).
  2. Trains each binary branch (PD, AD, MS, ALS) against BOTH Healthy Controls
     AND other-disease negatives using subject-wise stratified 5-fold CV
     (0 subject overlap) with balanced source-aware sampling (zero pos_weight shift).
  3. Exports ALL 5 folds per branch fused into a single ``<disease>_ensemble.onnx``
     graph (mean logit + mean attention + per-fold logits for uncertainty) plus
     ``denoiser.onnx`` directly into ``artifacts/models/`` (removing stale unused
     ``pd_best.onnx`` / ``ms_best.onnx``).
  4. Fits Temperature vs. Platt scaling strictly on out-of-fold logits (via inner
     subject-grouped CV) and ablates a regularized hybrid physiological-scale
     fusion head strictly on OOF within-cohort AUROC, ECE, Brier, and cross-disease FPR.
  5. Stamps ``ALS`` explicitly as ``experimental_low_sample`` (n=6 ALS subjects)
     and keeps ``MS`` as ``synthetic_biomarker_baseline``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize
from torch import nn

from .metrics import (
    aggregate_subject_predictions,
    apply_logit_calibrator,
    apply_prior_adjustment,
    compute_balanced_ece_brier,
    compute_binary_metrics,
    compute_ece_brier,
    optimize_youden_j,
    select_best_oof_calibrator,
)
from .ms_synthesis import augment_healthy_epoch, synthesize_ms_epoch
from .pretrain_denoising import (
    DEFAULT_SAMPLE_RATE_SPS,
    load_manifest,
    per_epoch_zscore,
    save_manifest_atomic,
    select_train_device,
    sha256_file,
)
from .train_pipeline import _apply_frozen_denoiser, _augment_batch, _clone_state_dict_cpu

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    try:
        import app.ml  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.classifier import EEGNetBiLSTMAttention  # noqa: E402
from app.ml.scale_features import SCALE_FEATURE_NAMES, extract_batch_scale_features  # noqa: E402
from app.ml.stage1_autoencoder import AdaptiveAutoEncoder  # noqa: E402
from app.ml.stage2_wavelet_nn import WaveletArtifactNet  # noqa: E402

_EPS: float = 1e-8

# Per-dataset role tags for balanced negative sampling & cross-disease FPR reporting.
DATASET_SPECS: tuple[tuple[str, str, int], ...] = (
    ("ds007526_rest", "data/processed/ds007526_pd.npz", 60),
    ("ds006036", "data/processed/ds006036_ad.npz", 60),
    ("eeget_als", "data/processed/eeget_als.npz", 120),
    ("ds004348_wake", "data/processed/ds004348_pretrain.npz", 60),
    ("ds007338", "data/processed/ds007338_pretrain.npz", 60),
)

BRANCH_SOURCE_META: dict[str, dict[str, Any]] = {
    "PD": {
        "pos_cohort": "pd:ds007526_rest",
        "same_hc_cohort": "hc:ds007526_rest",
        "validation_status": "public_proxy_cv_trained",
        "model_version": "pd-bagged-v2.0",
        "caveat": (
            "5-fold bagged ensemble trained on bipolar ds007526 (EOG1-EOG4, 0.5*(Fp1+Fp2)-CAR) "
            "vs. matched HC and cross-disease negatives (AD, ALS, external HC). Public proxy "
            "data only — requires IRB-approved clinical validation."
        ),
    },
    "AD": {
        "pos_cohort": "ad:ds006036",
        "same_hc_cohort": "hc:ds006036",
        "validation_status": "public_proxy_cv_trained",
        "model_version": "ad-bagged-v2.0",
        "caveat": (
            "5-fold bagged ensemble trained on frontal EEG proxy ds006036 vs. matched CN and "
            "cross-disease negatives (PD, ALS, external HC). Public proxy data only — requires "
            "IRB-approved clinical validation."
        ),
    },
    "ALS": {
        "pos_cohort": "als:eeget_als",
        "same_hc_cohort": "hc:eeget_als",
        "validation_status": "experimental_low_sample",
        "model_version": "als-low-sample-v2.0",
        "caveat": (
            "EXPERIMENTAL LOW-SAMPLE MODEL (n=6 ALS subjects in EEGET-ALS vs. 385 negative "
            "subjects). Trained with cross-disease negatives and OOF calibration to suppress "
            "false alarms, but high statistical variance remains. Not validated for screening."
        ),
    },
    "MS": {
        "pos_cohort": "ms:synthetic",
        "same_hc_cohort": "hc:synth_base",
        "validation_status": "synthetic_biomarker_baseline",
        "model_version": "ms-synth-bagged-v2.0",
        "caveat": (
            "SYNTHETIC BIOMARKER BASELINE — NOT clinically validated. Trained on real healthy "
            "public EOG/PSG baselines with synthesized INO slowing, 2-6 Hz nystagmus, and "
            "disconjugate skew/lag vs. matched HC and real PD/AD/ALS negatives."
        ),
    },
}


class _BaggedBranchGraph(nn.Module):
    """Fuses K fold models into one ONNX graph returning (mean_logit, mean_attn, fold_logits)."""

    def __init__(self, models: Sequence[EEGNetBiLSTMAttention]) -> None:
        super().__init__()
        self.folds = nn.ModuleList(list(models))

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits_list: list[torch.Tensor] = []
        attns_list: list[torch.Tensor] = []
        for m in self.folds:
            lg, at = m(x)
            logits_list.append(lg)  # (B, 1)
            attns_list.append(at)  # (B, T)
        fold_logits = torch.cat(logits_list, dim=1)  # (B, K)
        mean_logit = fold_logits.mean(dim=1, keepdim=True)  # (B, 1)
        mean_attn = torch.stack(attns_list, dim=0).mean(dim=0)  # (B, T)
        return mean_logit, mean_attn, fold_logits


class _DenoiserGraph(nn.Module):
    """Wraps Stage 1 AdaptiveAutoEncoder + Stage 2 WaveletArtifactNet for ONNX export."""

    def __init__(self, stage1: AdaptiveAutoEncoder, stage2: WaveletArtifactNet) -> None:
        super().__init__()
        self.stage1 = stage1
        self.stage2 = stage2

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s1 = self.stage1(x)
        s2, art = self.stage2(s1)
        mean = s2.mean(dim=2, keepdim=True)
        std = s2.std(dim=2, keepdim=True, unbiased=False).clamp_min(_EPS)
        s2_ready = (s2 - mean) / std
        return s1, s2, art, s2_ready


@dataclass(frozen=True)
class PooledCorpus:
    x_raw: np.ndarray  # (N, 2, 250) µV filtered
    scale_feats: np.ndarray  # (N, 9) float32
    subject_ids: np.ndarray  # (N,) namespaced unique subject ID
    cohort_tags: np.ndarray  # (N,) e.g. pd:ds007526_rest, hc:ds007526_rest
    dataset_keys: list[str]
    channel_modes: dict[str, str]


def _select_evenly(arr: np.ndarray, max_count: int) -> np.ndarray:
    if max_count <= 0 or arr.shape[0] <= max_count:
        return arr
    idx = np.linspace(0, arr.shape[0] - 1, num=max_count, dtype=int)
    return arr[idx]


def load_pooled_corpus(repo_root: Path) -> PooledCorpus:
    """Load all processed datasets with namespaced IDs, cohorts, and scale features."""
    xs: list[np.ndarray] = []
    sids: list[str] = []
    cohorts: list[str] = []
    ch_modes: dict[str, str] = {}
    ds_keys: list[str] = []

    disease_prefix = {
        "ds007526_rest": "pd",
        "ds006036": "ad",
        "eeget_als": "als",
    }

    for ds_key, rel_path, cap_per_subj in DATASET_SPECS:
        p = repo_root / rel_path
        if not p.is_file():
            raise FileNotFoundError(f"Processed dataset missing: {p}")
        with np.load(p, allow_pickle=False) as d:
            x = np.asarray(d["X"], dtype=np.float32)
            y = np.asarray(d["y"], dtype=np.int64).reshape(-1)
            raw_sids = [str(s) for s in d["subject_ids"].tolist()]
            meta = json.loads(str(d["metadata_json"].item())) if "metadata_json" in d.files else {}

        ch_modes[ds_key] = str(meta.get("channel_mode", "unknown"))
        ds_keys.append(ds_key)

        by_subj: dict[tuple[str, int], list[int]] = {}
        for idx, (sid, lbl) in enumerate(zip(raw_sids, y.tolist(), strict=True)):
            by_subj.setdefault((sid, lbl), []).append(idx)

        for (sid, lbl), idxs in sorted(by_subj.items()):
            cap = cap_per_subj
            if ds_key == "eeget_als" and lbl == 0:
                cap = 24  # Keep 170 HC compact while retaining all 6 ALS subjects at 120 ep.
            sel = _select_evenly(x[np.asarray(idxs, dtype=np.int64)], cap)
            ns_sid = f"{ds_key}:{sid}"
            cohort = f"{disease_prefix[ds_key]}:{ds_key}" if lbl == 1 else f"hc:{ds_key}"
            xs.append(sel)
            sids.extend([ns_sid] * int(sel.shape[0]))
            cohorts.extend([cohort] * int(sel.shape[0]))

    x_all = np.concatenate(xs, axis=0).astype(np.float32, copy=False)
    scale_feats = extract_batch_scale_features(x_all, sample_rate_sps=DEFAULT_SAMPLE_RATE_SPS)
    return PooledCorpus(
        x_raw=x_all,
        scale_feats=scale_feats,
        subject_ids=np.asarray(sids, dtype=str),
        cohort_tags=np.asarray(cohorts, dtype=str),
        dataset_keys=ds_keys,
        channel_modes=ch_modes,
    )


def _stratified_cohort_kfold(
    subject_ids: np.ndarray,
    cohort_tags: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group strictly by subject_id and stratify across cohort tags (0 overlap)."""
    subj_cohort: dict[str, str] = {}
    for sid, ct in zip(subject_ids.tolist(), cohort_tags.tolist(), strict=True):
        subj_cohort[str(sid)] = str(ct)

    by_cohort: dict[str, list[str]] = {}
    for sid, ct in subj_cohort.items():
        by_cohort.setdefault(ct, []).append(sid)

    rng = np.random.default_rng(seed)
    fold_subjs: list[set[str]] = [set() for _ in range(n_splits)]
    for ct in sorted(by_cohort):
        members = sorted(by_cohort[ct])
        perm = rng.permutation(np.asarray(members, dtype=object)).tolist()
        for idx, sid in enumerate(perm):
            fold_subjs[idx % n_splits].add(str(sid))

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        val_set = fold_subjs[k]
        val_mask = np.array([str(s) in val_set for s in subject_ids.tolist()], dtype=bool)
        splits.append((np.flatnonzero(~val_mask), np.flatnonzero(val_mask)))
    return splits


def _build_balanced_sample_weights(
    y_tr: np.ndarray,
    cohort_tr: np.ndarray,
    sids_tr: np.ndarray,
    *,
    same_hc_cohort: str,
    other_disease_prefixes: tuple[str, ...],
) -> np.ndarray:
    """Assign balanced sampling weights: 50% pos / 50% neg (same-HC + other-disease + ext-HC)."""
    n = y_tr.size
    weights = np.zeros(n, dtype=np.float64)

    pos_mask = y_tr == 1
    same_hc_mask = (y_tr == 0) & (cohort_tr == same_hc_cohort)
    other_dis_mask = (y_tr == 0) & np.array(
        [str(c).startswith(other_disease_prefixes) for c in cohort_tr.tolist()], dtype=bool
    )
    ext_hc_mask = (y_tr == 0) & (~same_hc_mask) & (~other_dis_mask)

    def _assign_uniform_by_subject(mask: np.ndarray, mass: float) -> None:
        idx = np.flatnonzero(mask)
        if idx.size == 0 or mass <= 0.0:
            return
        subjs = sids_tr[idx]
        uniq, counts = np.unique(subjs, return_counts=True)
        count_map = {str(u): int(c) for u, c in zip(uniq.tolist(), counts.tolist(), strict=True)}
        per_subj_mass = mass / float(len(uniq))
        for i in idx:
            weights[i] = per_subj_mass / float(count_map[str(sids_tr[i])])

    _assign_uniform_by_subject(pos_mask, 0.50)

    # Split negative 0.50 mass across same-cohort HC (anti-device shortcut),
    # other diseases (anti-cross-fire), and external HC (generalization).
    buckets = [
        (same_hc_mask, 0.25),
        (other_dis_mask, 0.15),
        (ext_hc_mask, 0.10),
    ]
    present_mass = sum(m for bm, m in buckets if np.any(bm))
    for bm, m in buckets:
        if np.any(bm) and present_mass > 0.0:
            _assign_uniform_by_subject(bm, 0.50 * (m / present_mass))

    total = float(weights.sum())
    if total > 0.0:
        weights /= total
    return weights


def _export_denoiser_onnx(
    denoiser_pt: Path,
    out_onnx: Path,
    *,
    atol: float = 1e-4,
) -> tuple[str, float]:
    import onnxruntime as ort

    ckpt = torch.load(denoiser_pt, map_location="cpu", weights_only=True)
    s1 = AdaptiveAutoEncoder(in_channels=2).cpu().eval()
    s2 = WaveletArtifactNet(in_channels=2, levels=3).cpu().eval()
    s1.load_state_dict(ckpt["stage1_state_dict"], strict=True)
    s2.load_state_dict(ckpt["stage2_state_dict"], strict=True)
    graph = _DenoiserGraph(s1, s2).eval()

    rng = np.random.default_rng(7)
    x_np = rng.normal(0.0, 1.0, size=(1, 2, DEFAULT_SAMPLE_RATE_SPS)).astype(np.float32)
    x_t = torch.from_numpy(x_np)
    with torch.inference_mode():
        pt_outs = [t.cpu().numpy() for t in graph(x_t)]

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        graph,
        (x_t,),
        str(out_onnx),
        input_names=["raw_eog_norm"],
        output_names=["s1_norm", "s2_norm", "artifact_norm", "s2_ready"],
        opset_version=18,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"raw_eog_norm": x_np})
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs, strict=True))
    if not np.isfinite(max_diff) or max_diff > atol:
        raise RuntimeError(f"denoiser.onnx parity failed: max_diff={max_diff:.3e}")
    return sha256_file(out_onnx), round(max_diff, 9)


def _export_bagged_branch_onnx(
    fold_states: Sequence[dict[str, torch.Tensor]],
    out_onnx: Path,
    *,
    epoch_len: int = DEFAULT_SAMPLE_RATE_SPS,
    atol: float = 1e-4,
) -> tuple[str, float]:
    import onnxruntime as ort

    models: list[EEGNetBiLSTMAttention] = []
    for st in fold_states:
        m = EEGNetBiLSTMAttention(channels=2).cpu().eval()
        m.load_state_dict(st, strict=True)
        models.append(m)
    bagged = _BaggedBranchGraph(models).eval()

    rng = np.random.default_rng(19)
    x_np = rng.normal(0.0, 1.0, size=(1, 2, epoch_len)).astype(np.float32)
    x_t = torch.from_numpy(x_np)
    with torch.inference_mode():
        pt_outs = [t.cpu().numpy() for t in bagged(x_t)]

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        bagged,
        (x_t,),
        str(out_onnx),
        input_names=["eog_epoch"],
        output_names=["mean_logit", "attention_weights", "fold_logits"],
        opset_version=18,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"eog_epoch": x_np})
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs, strict=True))
    if not np.isfinite(max_diff) or max_diff > atol:
        raise RuntimeError(f"{out_onnx.name} parity failed: max_diff={max_diff:.3e}")
    return sha256_file(out_onnx), round(max_diff, 9)


def _eval_fold_logits(
    model: nn.Module,
    x_t: torch.Tensor,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    out: list[np.ndarray] = []
    n = int(x_t.shape[0])
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            lg, _ = model(x_t[start : start + batch_size])
            out.append(lg.squeeze(-1).cpu().numpy().astype(np.float64))
    return np.concatenate(out, axis=0)


def _fit_hybrid_fusion_oof(
    oof_logits: np.ndarray,
    scale_feats: np.ndarray,
    y_true: np.ndarray,
    subject_ids: np.ndarray,
    *,
    l2_reg: float = 0.05,
) -> tuple[dict[str, Any], np.ndarray]:
    """Fit L2-regularized logistic fusion [logit, 9 scale features] via 5-fold subject CV."""
    yt = y_true.astype(np.float64)
    uniq = sorted(set(subject_ids.tolist()))
    cv_logits = np.empty_like(oof_logits, dtype=np.float64)

    def _fit(z_tr: np.ndarray, f_tr: np.ndarray, y_tr: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        mu = f_tr.mean(axis=0)
        sd = np.where(f_tr.std(axis=0) < 1e-6, 1.0, f_tr.std(axis=0))
        x_mat = np.column_stack((z_tr, (f_tr - mu) / sd))

        def obj(params: np.ndarray) -> float:
            w = params[:-1]
            b = float(params[-1])
            lin = x_mat @ w + b
            nll = float(np.mean(np.maximum(lin, 0.0) - lin * y_tr + np.log1p(np.exp(-np.abs(lin)))))
            # Light penalty on w_logit, stronger L2 penalty on physiological scale features to prevent shortcuts.
            reg = 1e-3 * float(w[0] ** 2) + l2_reg * float(np.sum(w[1:] ** 2))
            return nll + reg

        init = np.zeros(x_mat.shape[1] + 1, dtype=np.float64)
        init[0] = 1.0
        res = minimize(obj, x0=init, method="L-BFGS-B")
        w_hat = res.x[:-1]
        b_hat = float(res.x[-1])
        return b_hat, w_hat, mu, sd

    for k in range(5):
        val_s = {s for i, s in enumerate(uniq) if i % 5 == k}
        vm = np.isin(subject_ids, list(val_s))
        tm = ~vm
        b_k, w_k, mu_k, sd_k = _fit(oof_logits[tm], scale_feats[tm], yt[tm])
        x_va = np.column_stack((oof_logits[vm], (scale_feats[vm] - mu_k) / sd_k))
        cv_logits[vm] = x_va @ w_k + b_k

    b_all, w_all, mu_all, sd_all = _fit(oof_logits, scale_feats, yt)
    spec = {
        "feature_names": list(SCALE_FEATURE_NAMES),
        "logit_weight": round(float(w_all[0]), 6),
        "feature_weights": [round(float(v), 6) for v in w_all[1:]],
        "feature_means": [round(float(v), 6) for v in mu_all],
        "feature_stds": [round(float(v), 6) for v in sd_all],
        "intercept": round(float(b_all), 6),
        "l2_reg": l2_reg,
    }
    return spec, cv_logits


def _select_calibrated_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    min_spec: float = 0.85,
) -> dict[str, Any]:
    """Select threshold over [0.05, 0.90] maximizing Youden J subject to specificity >= min_spec."""
    yt = y_true.astype(np.int64)
    yp = np.clip(y_prob.astype(np.float64), 0.0, 1.0)
    youden = optimize_youden_j(yt, yp)

    candidates = np.linspace(0.05, 0.90, 171)
    best_thr = float(np.clip(youden.threshold, 0.05, 0.90))
    best_j = -2.0
    n_pos = max(int(np.sum(yt == 1)), 1)
    n_neg = max(int(np.sum(yt == 0)), 1)
    for thr in candidates:
        pred = yp >= thr
        sens = float(np.sum((yt == 1) & pred)) / float(n_pos)
        spec = float(np.sum((yt == 0) & (~pred))) / float(n_neg)
        if spec >= min_spec:
            j = sens + spec - 1.0
            if j > best_j:
                best_j = j
                best_thr = float(thr)

    initial = round(float(np.clip(best_thr, 0.05, 0.90)), 6)
    confirm = round(float(np.clip(initial + 0.05, initial, 0.94)), 6)
    high = round(float(np.clip(max(confirm + 0.12, 0.78), confirm, 0.98)), 6)
    return {
        "initial": initial,
        "confirm": confirm,
        "high": high,
        "youden_threshold": youden.threshold,
        "min_spec_target": min_spec,
        "search_range": [0.05, 0.90],
    }


def _train_single_fold(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    sample_weights: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    cohort_va: np.ndarray,
    *,
    same_hc_cohort: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    seed: int,
    device: torch.device,
    augment: bool = True,
    num_draws: int = 2800,
) -> tuple[dict[str, torch.Tensor], np.ndarray, int]:
    """Train one fold using GPU-resident balanced sampling & anti-shortcut model selection."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_tr_t = torch.from_numpy(x_tr).to(device, non_blocking=True)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device, non_blocking=True)
    x_va_t = torch.from_numpy(x_va).to(device, non_blocking=True)
    w_t = torch.from_numpy(sample_weights.astype(np.float32)).to(device, non_blocking=True)
    bs = max(32, batch_size)

    model = EEGNetBiLSTMAttention(channels=2).to(device)
    criterion = nn.BCEWithLogitsLoss()  # Unweighted because sampler is 50/50 balanced!
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    within_mask = (y_va == 1) | (cohort_va == same_hc_cohort)
    best_key = (-1.0, float("-inf"))
    best_state = _clone_state_dict_cpu(model)
    best_logits = np.zeros(y_va.size, dtype=np.float64)
    best_epoch = 0
    no_improve = 0

    for ep in range(1, epochs + 1):
        model.train()
        idx_draw = torch.multinomial(w_t, num_samples=num_draws, replacement=True)
        for start in range(0, num_draws, bs):
            b_idx = idx_draw[start : start + bs]
            xt = x_tr_t[b_idx]
            if augment:
                xt = _augment_batch(xt)
            yt = y_tr_t[b_idx]
            optimizer.zero_grad(set_to_none=True)
            lg, _ = model(xt)
            loss = criterion(lg.squeeze(-1), yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        va_lg = _eval_fold_logits(model, x_va_t)
        va_prob = 1.0 / (1.0 + np.exp(-np.clip(va_lg, -40.0, 40.0)))
        pooled_m = compute_binary_metrics(y_va, va_prob, threshold=0.5)
        if np.any(within_mask) and np.any(y_va[within_mask] == 0) and np.any(y_va[within_mask] == 1):
            within_m = compute_binary_metrics(y_va[within_mask], va_prob[within_mask], threshold=0.5)
            # Prioritize within-cohort discrimination so model cannot cheat via device identity.
            sel_auroc = 0.70 * float(within_m.auroc) + 0.30 * float(pooled_m.auroc)
        else:
            sel_auroc = float(pooled_m.auroc)

        va_loss = float(np.mean(np.maximum(va_lg, 0.0) - va_lg * y_va + np.log1p(np.exp(-np.abs(va_lg)))))
        key = (sel_auroc, -va_loss)
        if key > best_key:
            best_key = key
            best_epoch = ep
            best_state = _clone_state_dict_cpu(model)
            best_logits = va_lg
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                break

    return best_state, best_logits, best_epoch


def _compute_cohort_fpr(
    cohort_tags: np.ndarray,
    subject_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, Any]]:
    """Compute subject-level firing rate (TPR for y=1 cohorts, FPR for y=0 cohorts)."""
    out: dict[str, dict[str, Any]] = {}
    for ct in sorted(set(cohort_tags.tolist())):
        mask = cohort_tags == ct
        subjs = sorted(set(subject_ids[mask].tolist()))
        fired = 0
        means: list[float] = []
        for s in subjs:
            sm = mask & (subject_ids == s)
            mp = float(np.mean(y_prob[sm]))
            means.append(mp)
            if mp >= threshold:
                fired += 1
        out[str(ct)] = {
            "is_positive_class": bool(np.mean(y_true[mask]) > 0.5),
            "n_subjects": len(subjs),
            "fired": fired,
            "rate": round(float(fired) / float(max(1, len(subjs))), 4),
            "mean_prob": round(float(np.mean(means)), 4),
        }
    return out


def train_and_export_phase2a(
    *,
    repo_root: Path,
    denoiser_pt: Path,
    output_dir: Path,
    folds: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    seed: int,
    device_pref: str,
) -> dict[str, Any]:
    device = select_train_device(device_pref)
    corpus = load_pooled_corpus(repo_root)
    print(
        f"[Phase2A] Loaded pooled corpus: X={corpus.x_raw.shape} "
        f"subjects={len(set(corpus.subject_ids.tolist()))} modes={corpus.channel_modes}"
    )

    # Precompute frozen denoiser features once for real cohorts (exact train/serve parity).
    x_norm_all = per_epoch_zscore(corpus.x_raw)
    x_den_all = _apply_frozen_denoiser(x_norm_all, denoiser_pt, device=device, batch_size=256)

    output_dir.mkdir(parents=True, exist_ok=True)
    # 1. Export denoiser.onnx directly to artifacts/models/.
    den_onnx_path = output_dir / "denoiser.onnx"
    den_onnx_sha, den_onnx_diff = _export_denoiser_onnx(denoiser_pt, den_onnx_path)
    den_ckpt = torch.load(denoiser_pt, map_location="cpu", weights_only=True)
    den_pt_dest = output_dir / "denoiser_pretrained.pt"
    if denoiser_pt.resolve() != den_pt_dest.resolve():
        den_pt_dest.write_bytes(denoiser_pt.read_bytes())

    manifest = load_manifest(output_dir / "manifest.json")
    manifest["denoiser"] = {
        "file": "denoiser_pretrained.pt",
        "sha256": sha256_file(den_pt_dest),
        "onnx_file": "denoiser.onnx",
        "onnx_sha256": den_onnx_sha,
        "onnx_parity_max_diff": den_onnx_diff,
        "train_datasets": den_ckpt.get("train_datasets", ["ds004348_wake", "ds007338"]),
        "val_snr_gain_db": den_ckpt.get("metrics", {}).get("val_snr_gain_db", 0.0),
        "validation_status": den_ckpt.get("validation_status", "public_proxy_pretrained"),
    }

    summary: dict[str, Any] = {}

    # 2. Train PD, AD, ALS with cross-disease negatives + 5-fold bagging + OOF calibration.
    real_branches = (
        ("PD", ("ad:", "als:")),
        ("AD", ("pd:", "als:")),
        ("ALS", ("pd:", "ad:")),
    )
    for branch_idx, (disease, other_prefixes) in enumerate(real_branches):
        meta = BRANCH_SOURCE_META[disease]
        pos_cohort = str(meta["pos_cohort"])
        same_hc = str(meta["same_hc_cohort"])

        y_all = (corpus.cohort_tags == pos_cohort).astype(np.int64)
        splits = _stratified_cohort_kfold(
            corpus.subject_ids,
            corpus.cohort_tags,
            n_splits=folds,
            seed=seed + branch_idx * 37,
        )
        overlap = sum(
            len(set(corpus.subject_ids[tr].tolist()) & set(corpus.subject_ids[va].tolist()))
            for tr, va in splits
        )
        if overlap != 0:
            raise RuntimeError(f"Subject leakage detected in {disease}: {overlap}")

        oof_logits = np.zeros(y_all.size, dtype=np.float64)
        fold_states: list[dict[str, torch.Tensor]] = []
        fold_epochs: list[int] = []

        for f_idx, (tr_idx, va_idx) in enumerate(splits):
            sw = _build_balanced_sample_weights(
                y_all[tr_idx],
                corpus.cohort_tags[tr_idx],
                corpus.subject_ids[tr_idx],
                same_hc_cohort=same_hc,
                other_disease_prefixes=other_prefixes,
            )
            st, va_lg, best_ep = _train_single_fold(
                x_den_all[tr_idx],
                y_all[tr_idx],
                sw,
                x_den_all[va_idx],
                y_all[va_idx],
                corpus.cohort_tags[va_idx],
                same_hc_cohort=same_hc,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                patience=patience,
                seed=seed + branch_idx * 500 + f_idx * 1009,
                device=device,
                augment=True,
                num_draws=2800,
            )
            fold_states.append(st)
            oof_logits[va_idx] = va_lg
            fold_epochs.append(best_ep)
            print(f"  [{disease}] fold {f_idx}/{folds} done (best_ep={best_ep})", flush=True)

        # Calibrate strictly on OOF logits (identity vs temperature vs Platt via subject CV).
        wf_cal_pooled, wf_oof_pooled = select_best_oof_calibrator(
            y_all, oof_logits, subject_ids=corpus.subject_ids.tolist()
        )
        wf_ece_pool, wf_brier_pool = compute_ece_brier(y_all, wf_oof_pooled)
        wf_cal = apply_prior_adjustment(wf_cal_pooled, prior_pos=float(y_all.mean()), target_prior=0.5)
        wf_oof_probs = apply_logit_calibrator(oof_logits, wf_cal)
        wf_ece, wf_brier = compute_balanced_ece_brier(y_all, wf_oof_probs)
        y_subj_all, p_subj_all, _ = aggregate_subject_predictions(
            corpus.subject_ids.tolist(), y_all, wf_oof_probs
        )
        wf_thr = _select_calibrated_thresholds(y_subj_all, p_subj_all, min_spec=0.85)

        within_mask = (corpus.cohort_tags == pos_cohort) | (corpus.cohort_tags == same_hc)
        y_subj_w, p_subj_w, _ = aggregate_subject_predictions(
            corpus.subject_ids[within_mask].tolist(), y_all[within_mask], wf_oof_probs[within_mask]
        )
        wf_pool_m = compute_binary_metrics(y_subj_all, p_subj_all, threshold=wf_thr["initial"])
        wf_within_m = compute_binary_metrics(y_subj_w, p_subj_w, threshold=wf_thr["initial"])
        wf_cohort_fpr = _compute_cohort_fpr(
            corpus.cohort_tags, corpus.subject_ids, y_all, wf_oof_probs, wf_thr["initial"]
        )
        wf_max_cross_fpr = max(
            (v["rate"] for k, v in wf_cohort_fpr.items() if not v["is_positive_class"] and k != same_hc),
            default=0.0,
        )

        # Ablation: regularized hybrid [logit + 9 physiological scale features].
        hy_spec, hy_cv_logits = _fit_hybrid_fusion_oof(
            oof_logits, corpus.scale_feats, y_all, corpus.subject_ids
        )
        hy_cal_pooled, hy_pooled_p = select_best_oof_calibrator(
            y_all, hy_cv_logits, subject_ids=corpus.subject_ids.tolist()
        )
        hy_ece_pool, hy_brier_pool = compute_ece_brier(y_all, hy_pooled_p)
        hy_cal = apply_prior_adjustment(hy_cal_pooled, prior_pos=float(y_all.mean()), target_prior=0.5)
        hy_probs = apply_logit_calibrator(hy_cv_logits, hy_cal)
        hy_ece, hy_brier = compute_balanced_ece_brier(y_all, hy_probs)
        _, p_subj_all_hy, _ = aggregate_subject_predictions(
            corpus.subject_ids.tolist(), y_all, hy_probs
        )
        hy_thr = _select_calibrated_thresholds(y_subj_all, p_subj_all_hy, min_spec=0.85)
        _, p_subj_w_hy, _ = aggregate_subject_predictions(
            corpus.subject_ids[within_mask].tolist(), y_all[within_mask], hy_probs[within_mask]
        )
        hy_within_m = compute_binary_metrics(y_subj_w, p_subj_w_hy, threshold=hy_thr["initial"])
        hy_cohort_fpr = _compute_cohort_fpr(
            corpus.cohort_tags, corpus.subject_ids, y_all, hy_probs, hy_thr["initial"]
        )
        hy_max_cross_fpr = max(
            (v["rate"] for k, v in hy_cohort_fpr.items() if not v["is_positive_class"] and k != same_hc),
            default=0.0,
        )

        # Adopt hybrid ONLY if it beats waveform on calibration without hurting within-AUROC or cross-FPR.
        use_hybrid = (
            (hy_brier + 0.5 * hy_ece) < (wf_brier + 0.5 * wf_ece) - 0.003
            and hy_within_m.auroc >= wf_within_m.auroc - 0.005
            and hy_max_cross_fpr <= wf_max_cross_fpr + 0.03
        )
        if use_hybrid:
            chosen_cal = hy_cal
            chosen_probs = hy_probs
            chosen_thr = hy_thr
            chosen_ece, chosen_brier = hy_ece, hy_brier
            chosen_ece_pool, chosen_brier_pool = hy_ece_pool, hy_brier_pool
            chosen_fusion: dict[str, Any] | None = hy_spec
            chosen_fpr = hy_cohort_fpr
        else:
            chosen_cal = wf_cal
            chosen_probs = wf_oof_probs
            chosen_thr = wf_thr
            chosen_ece, chosen_brier = wf_ece, wf_brier
            chosen_ece_pool, chosen_brier_pool = wf_ece_pool, wf_brier_pool
            chosen_fusion = None
            chosen_fpr = wf_cohort_fpr

        y_s_fin, p_s_fin, _ = aggregate_subject_predictions(
            corpus.subject_ids.tolist(), y_all, chosen_probs
        )
        y_sw_fin, p_sw_fin, _ = aggregate_subject_predictions(
            corpus.subject_ids[within_mask].tolist(), y_all[within_mask], chosen_probs[within_mask]
        )
        fin_pool_m = compute_binary_metrics(y_s_fin, p_s_fin, threshold=chosen_thr["initial"])
        fin_within_m = compute_binary_metrics(y_sw_fin, p_sw_fin, threshold=chosen_thr["initial"])
        fin_ep_m = compute_binary_metrics(y_all, chosen_probs, threshold=chosen_thr["initial"])

        # Save bagged .pt checkpoint (backward-compatible state_dict=fold0 + full fold_state_dicts).
        pt_name = f"{disease.lower()}_ensemble.pt"
        pt_path = output_dir / pt_name
        torch.save(
            {
                "fold_state_dicts": fold_states,
                "disease": disease,
                "model_version": meta["model_version"],
                "validation_status": meta["validation_status"],
                "is_untrained_scaffold": False,
                "sample_rate_sps": DEFAULT_SAMPLE_RATE_SPS,
                "epoch_len": DEFAULT_SAMPLE_RATE_SPS,
                "thresholds": chosen_thr,
                "calibrator": chosen_cal,
                "fusion_head": chosen_fusion,
                "fold_best_epochs": fold_epochs,
            },
            pt_path,
        )
        onnx_name = f"{disease.lower()}_ensemble.onnx"
        onnx_path = output_dir / onnx_name
        onnx_sha, onnx_diff = _export_bagged_branch_onnx(fold_states, onnx_path)

        entry = {
            "file": pt_name,
            "sha256": sha256_file(pt_path),
            "onnx_file": onnx_name,
            "onnx_sha256": onnx_sha,
            "onnx_parity_max_diff": onnx_diff,
            "ensemble_folds": folds,
            "fold_best_epochs": fold_epochs,
            "model_version": meta["model_version"],
            "validation_status": meta["validation_status"],
            "is_untrained_scaffold": False,
            "dataset_keys": corpus.dataset_keys,
            "channel_modes": corpus.channel_modes,
            "sample_rate_sps": DEFAULT_SAMPLE_RATE_SPS,
            "epoch_len": DEFAULT_SAMPLE_RATE_SPS,
            "n_subjects_pos": int(np.sum(y_s_fin == 1)),
            "n_subjects_neg": int(np.sum(y_s_fin == 0)),
            "n_epochs": int(y_all.size),
            "cross_disease_negatives": True,
            "thresholds": chosen_thr,
            "calibrator": chosen_cal,
            "fusion_head": chosen_fusion,
            "ablation_waveform_vs_hybrid": {
                "selected": "hybrid_scale_fusion" if use_hybrid else "waveform_only_calibrated",
                "waveform": {
                    "within_auroc": wf_within_m.auroc,
                    "pooled_auroc": wf_pool_m.auroc,
                    "ece": wf_ece,
                    "brier": wf_brier,
                    "max_cross_disease_fpr": round(wf_max_cross_fpr, 4),
                },
                "hybrid": {
                    "within_auroc": hy_within_m.auroc,
                    "ece": hy_ece,
                    "brier": hy_brier,
                    "max_cross_disease_fpr": round(hy_max_cross_fpr, 4),
                },
            },
            "calibration_metrics_oof": {
                "ece": chosen_ece,
                "brier": chosen_brier,
                "balanced_ece": chosen_ece,
                "balanced_brier": chosen_brier,
                "pooled_ece": chosen_ece_pool,
                "pooled_brier": chosen_brier_pool,
                "method": chosen_cal["method"],
            },
            "cv_metrics_epoch": {
                "oof_auroc": fin_ep_m.auroc,
                "oof_auprc": fin_ep_m.auprc,
                "oof_sensitivity": fin_ep_m.sensitivity,
                "oof_specificity": fin_ep_m.specificity,
                "oof_f1": fin_ep_m.f1,
            },
            "cv_metrics_subject": {
                "oof_auroc": fin_pool_m.auroc,
                "oof_auprc": fin_pool_m.auprc,
                "oof_sensitivity": fin_pool_m.sensitivity,
                "oof_specificity": fin_pool_m.specificity,
                "oof_f1": fin_pool_m.f1,
                "within_cohort_auroc": fin_within_m.auroc,
                "within_cohort_sensitivity": fin_within_m.sensitivity,
                "within_cohort_specificity": fin_within_m.specificity,
                "within_cohort_f1": fin_within_m.f1,
            },
            "oof_cohort_firing_rates": chosen_fpr,
            "caveat": meta["caveat"],
        }
        manifest["branches"][disease] = entry
        summary[disease] = {
            "within_auroc": fin_within_m.auroc,
            "pooled_auroc": fin_pool_m.auroc,
            "ece": chosen_ece,
            "brier": chosen_brier,
            "selected": entry["ablation_waveform_vs_hybrid"]["selected"],
            "calibrator": chosen_cal["method"],
            "thr_initial": chosen_thr["initial"],
            "max_cross_fpr": round(
                max((v["rate"] for k, v in chosen_fpr.items() if not v["is_positive_class"] and k != same_hc), default=0.0),
                4,
            ),
            "folds": fold_epochs,
        }
        print(f"[Phase2A] {disease} DONE: {json.dumps(summary[disease])}")

    # 3. Train MS synthetic biomarker baseline WITH real PD/AD/ALS negatives.
    meta_ms = BRANCH_SOURCE_META["MS"]
    hc_mask = np.array([str(c).startswith("hc:") for c in corpus.cohort_tags.tolist()], dtype=bool)
    # Use the 34 canonical healthy baseline subjects (ds004348, ds007338, ds007526 HC) for paired MS.
    ms_hc_sources = ("hc:ds004348_wake", "hc:ds007338", "hc:ds007526_rest")
    base_hc_mask = np.isin(corpus.cohort_tags, list(ms_hc_sources))
    other_real_mask = np.isin(
        corpus.cohort_tags,
        ["pd:ds007526_rest", "ad:ds006036", "als:eeget_als", "hc:ds006036", "hc:eeget_als"],
    )
    _ = hc_mask

    # Split healthy base subjects AND real negative subjects cleanly into 5 folds FIRST.
    ms_subj_ids = corpus.subject_ids[base_hc_mask | other_real_mask]
    ms_cohorts = corpus.cohort_tags[base_hc_mask | other_real_mask]
    ms_splits = _stratified_cohort_kfold(ms_subj_ids, ms_cohorts, n_splits=folds, seed=seed + 999)

    base_hc_subjs = sorted(set(corpus.subject_ids[base_hc_mask].tolist()))
    rng_side = np.random.default_rng(seed + 77)
    adduct_map = {s: int(rng_side.choice([-1, 1])) for s in base_hc_subjs}

    ms_fold_states: list[dict[str, torch.Tensor]] = []
    ms_fold_epochs: list[int] = []
    oof_ms_y: list[np.ndarray] = []
    oof_ms_lg: list[np.ndarray] = []
    oof_ms_sid: list[str] = []
    oof_ms_cohort: list[str] = []

    sub_x = corpus.x_raw[base_hc_mask | other_real_mask]
    sub_y_is_base = base_hc_mask[base_hc_mask | other_real_mask]

    for f_idx, (tr_i, va_i) in enumerate(ms_splits):
        f_seed = seed + 3000 + f_idx * 1009
        rng_tr = np.random.default_rng(f_seed)
        rng_va = np.random.default_rng(f_seed + 50_000)

        def _make_ms_split(idxs: np.ndarray, rng_loc: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            xs_l, ys_l, s_l, c_l = [], [], [], []
            for pos in idxs.tolist():
                ep = sub_x[pos]
                sid = str(ms_subj_ids[pos])
                ct = str(ms_cohorts[pos])
                if sub_y_is_base[pos]:
                    xs_l.append(augment_healthy_epoch(ep, rng=rng_loc, sps=250, notch_hz=50.0))
                    ys_l.append(0)
                    s_l.append(f"{sid}:hc")
                    c_l.append(ct)
                    xs_l.append(
                        synthesize_ms_epoch(
                            ep, rng=rng_loc, sps=250, adduct_side=adduct_map[sid], notch_hz=50.0
                        )
                    )
                    ys_l.append(1)
                    s_l.append(f"{sid}:ms")
                    c_l.append("ms:synthetic")
                else:
                    xs_l.append(ep)
                    ys_l.append(0)
                    s_l.append(sid)
                    c_l.append(ct)
            return (
                np.stack(xs_l, axis=0).astype(np.float32),
                np.asarray(ys_l, dtype=np.int64),
                np.asarray(s_l, dtype=str),
                np.asarray(c_l, dtype=str),
            )

        x_tr_r, y_tr, s_tr, c_tr = _make_ms_split(tr_i, rng_tr)
        x_va_r, y_va, s_va, c_va = _make_ms_split(va_i, rng_va)
        x_tr_f = _apply_frozen_denoiser(per_epoch_zscore(x_tr_r), denoiser_pt, device=device, batch_size=256)
        x_va_f = _apply_frozen_denoiser(per_epoch_zscore(x_va_r), denoiser_pt, device=device, batch_size=256)

        sw_ms = _build_balanced_sample_weights(
            y_tr,
            np.where(np.isin(c_tr, list(ms_hc_sources)), "hc:synth_base", c_tr),
            s_tr,
            same_hc_cohort="hc:synth_base",
            other_disease_prefixes=("pd:", "ad:", "als:"),
        )
        c_va_norm = np.where(np.isin(c_va, list(ms_hc_sources)), "hc:synth_base", c_va)
        st_m, lg_m, ep_m = _train_single_fold(
            x_tr_f,
            y_tr,
            sw_ms,
            x_va_f,
            y_va,
            c_va_norm,
            same_hc_cohort="hc:synth_base",
            epochs=min(epochs, 15),
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            seed=f_seed,
            device=device,
            augment=False,
            num_draws=2800,
        )
        ms_fold_states.append(st_m)
        ms_fold_epochs.append(ep_m)
        oof_ms_y.append(y_va)
        oof_ms_lg.append(lg_m)
        oof_ms_sid.extend(s_va.tolist())
        oof_ms_cohort.extend(c_va.tolist())

    ms_y_all = np.concatenate(oof_ms_y, axis=0)
    ms_lg_all = np.concatenate(oof_ms_lg, axis=0)
    ms_sid_all = np.asarray(oof_ms_sid, dtype=str)
    ms_ct_all = np.asarray(oof_ms_cohort, dtype=str)
    ms_cal_pooled, ms_pooled_p = select_best_oof_calibrator(ms_y_all, ms_lg_all, subject_ids=ms_sid_all.tolist())
    ms_ece_pool, ms_brier_pool = compute_ece_brier(ms_y_all, ms_pooled_p)
    ms_cal = apply_prior_adjustment(ms_cal_pooled, prior_pos=float(ms_y_all.mean()), target_prior=0.5)
    ms_probs = apply_logit_calibrator(ms_lg_all, ms_cal)
    ms_ece, ms_brier = compute_balanced_ece_brier(ms_y_all, ms_probs)
    ms_ys, ms_ps, _ = aggregate_subject_predictions(ms_sid_all.tolist(), ms_y_all, ms_probs)
    ms_thr = _select_calibrated_thresholds(ms_ys, ms_ps, min_spec=0.90)
    ms_subj_m = compute_binary_metrics(ms_ys, ms_ps, threshold=ms_thr["initial"])
    ms_ep_m = compute_binary_metrics(ms_y_all, ms_probs, threshold=ms_thr["initial"])
    ms_fpr = _compute_cohort_fpr(ms_ct_all, ms_sid_all, ms_y_all, ms_probs, ms_thr["initial"])

    ms_pt_path = output_dir / "ms_ensemble.pt"
    torch.save(
        {
            "fold_state_dicts": ms_fold_states,
            "disease": "MS",
            "model_version": meta_ms["model_version"],
            "validation_status": meta_ms["validation_status"],
            "is_untrained_scaffold": False,
            "sample_rate_sps": DEFAULT_SAMPLE_RATE_SPS,
            "epoch_len": DEFAULT_SAMPLE_RATE_SPS,
            "thresholds": ms_thr,
            "calibrator": ms_cal,
            "fusion_head": None,
            "fold_best_epochs": ms_fold_epochs,
        },
        ms_pt_path,
    )
    ms_onnx_path = output_dir / "ms_ensemble.onnx"
    ms_onnx_sha, ms_onnx_diff = _export_bagged_branch_onnx(ms_fold_states, ms_onnx_path)

    manifest["branches"]["MS"] = {
        "file": "ms_ensemble.pt",
        "sha256": sha256_file(ms_pt_path),
        "onnx_file": "ms_ensemble.onnx",
        "onnx_sha256": ms_onnx_sha,
        "onnx_parity_max_diff": ms_onnx_diff,
        "ensemble_folds": folds,
        "fold_best_epochs": ms_fold_epochs,
        "model_version": meta_ms["model_version"],
        "validation_status": meta_ms["validation_status"],
        "is_untrained_scaffold": False,
        "dataset_keys": corpus.dataset_keys,
        "channel_modes": corpus.channel_modes,
        "sample_rate_sps": DEFAULT_SAMPLE_RATE_SPS,
        "epoch_len": DEFAULT_SAMPLE_RATE_SPS,
        "n_subjects_pos": int(np.sum(ms_ys == 1)),
        "n_subjects_neg": int(np.sum(ms_ys == 0)),
        "n_epochs": int(ms_y_all.size),
        "cross_disease_negatives": True,
        "thresholds": ms_thr,
        "calibrator": ms_cal,
        "fusion_head": None,
        "calibration_metrics_oof": {
            "ece": ms_ece,
            "brier": ms_brier,
            "balanced_ece": ms_ece,
            "balanced_brier": ms_brier,
            "pooled_ece": ms_ece_pool,
            "pooled_brier": ms_brier_pool,
            "method": ms_cal["method"],
        },
        "cv_metrics_epoch": {
            "oof_auroc": ms_ep_m.auroc,
            "oof_auprc": ms_ep_m.auprc,
            "oof_sensitivity": ms_ep_m.sensitivity,
            "oof_specificity": ms_ep_m.specificity,
            "oof_f1": ms_ep_m.f1,
        },
        "cv_metrics_subject": {
            "oof_auroc": ms_subj_m.auroc,
            "oof_auprc": ms_subj_m.auprc,
            "oof_sensitivity": ms_subj_m.sensitivity,
            "oof_specificity": ms_subj_m.specificity,
            "oof_f1": ms_subj_m.f1,
        },
        "oof_cohort_firing_rates": ms_fpr,
        "caveat": meta_ms["caveat"],
    }
    summary["MS"] = {
        "pooled_auroc": ms_subj_m.auroc,
        "ece": ms_ece,
        "brier": ms_brier,
        "calibrator": ms_cal["method"],
        "thr_initial": ms_thr["initial"],
        "max_real_neg_fpr": round(
            max((v["rate"] for v in ms_fpr.values() if not v["is_positive_class"]), default=0.0), 4
        ),
        "folds": ms_fold_epochs,
    }
    print(f"[Phase2A] MS DONE: {json.dumps(summary['MS'])}")

    # Clean up stale Phase-1 single-fold artifacts so artifacts/models/ stays spotless.
    for stale in ("pd_best.onnx", "ms_best.onnx", "ad_best.pt", "pd_best.pt", "ms_best.pt", "als_best.pt"):
        sp = output_dir / stale
        if sp.is_file():
            sp.unlink()

    save_manifest_atomic(output_dir / "manifest.json", manifest)
    return summary


def recalibrate_phase2a_manifest(
    *,
    repo_root: Path,
    denoiser_pt: Path,
    output_dir: Path,
    folds: int = 5,
    seed: int = 42,
    device_pref: str = "auto",
) -> dict[str, Any]:
    """Re-calibrate priors & thresholds strictly from saved 5-fold weights (zero retraining)."""
    device = select_train_device(device_pref)
    corpus = load_pooled_corpus(repo_root)
    x_den_all = _apply_frozen_denoiser(
        per_epoch_zscore(corpus.x_raw), denoiser_pt, device=device, batch_size=256
    )
    x_den_t = torch.from_numpy(x_den_all).to(device)
    manifest_path = output_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    summary: dict[str, Any] = {}

    for branch_idx, disease in enumerate(("PD", "AD", "ALS")):
        meta = BRANCH_SOURCE_META[disease]
        pos_cohort = str(meta["pos_cohort"])
        same_hc = str(meta["same_hc_cohort"])
        pt_path = output_dir / f"{disease.lower()}_ensemble.pt"
        ck = torch.load(pt_path, map_location="cpu", weights_only=True)
        fold_states = ck["fold_state_dicts"]

        y_all = (corpus.cohort_tags == pos_cohort).astype(np.int64)
        splits = _stratified_cohort_kfold(
            corpus.subject_ids, corpus.cohort_tags, n_splits=folds, seed=seed + branch_idx * 37
        )
        oof_logits = np.zeros(y_all.size, dtype=np.float64)
        for f_idx, (_, va_idx) in enumerate(splits):
            model = EEGNetBiLSTMAttention(channels=2).to(device).eval()
            model.load_state_dict(fold_states[f_idx], strict=True)
            oof_logits[va_idx] = _eval_fold_logits(model, x_den_t[va_idx], batch_size=512)

        cal_pooled, probs_pooled = select_best_oof_calibrator(
            y_all, oof_logits, subject_ids=corpus.subject_ids.tolist()
        )
        ece_pool, brier_pool = compute_ece_brier(y_all, probs_pooled)
        cal_bal = apply_prior_adjustment(
            cal_pooled, prior_pos=float(y_all.mean()), target_prior=0.5
        )
        probs_bal = apply_logit_calibrator(oof_logits, cal_bal)
        ece_bal, brier_bal = compute_balanced_ece_brier(y_all, probs_bal)

        ys, ps, _ = aggregate_subject_predictions(corpus.subject_ids.tolist(), y_all, probs_bal)
        thr = _select_calibrated_thresholds(ys, ps, min_spec=0.85)
        within_mask = (corpus.cohort_tags == pos_cohort) | (corpus.cohort_tags == same_hc)
        ys_w, ps_w, _ = aggregate_subject_predictions(
            corpus.subject_ids[within_mask].tolist(),
            y_all[within_mask],
            probs_bal[within_mask],
        )
        pool_m = compute_binary_metrics(ys, ps, threshold=thr["initial"])
        within_m = compute_binary_metrics(ys_w, ps_w, threshold=thr["initial"])
        ep_m = compute_binary_metrics(y_all, probs_bal, threshold=thr["initial"])
        fpr = _compute_cohort_fpr(
            corpus.cohort_tags, corpus.subject_ids, y_all, probs_bal, thr["initial"]
        )

        ck["thresholds"] = thr
        ck["calibrator"] = cal_bal
        torch.save(ck, pt_path)

        entry = dict(manifest["branches"][disease])
        entry["sha256"] = sha256_file(pt_path)
        entry["thresholds"] = thr
        entry["calibrator"] = cal_bal
        entry["calibration_metrics_oof"] = {
            "ece": ece_bal,
            "brier": brier_bal,
            "balanced_ece": ece_bal,
            "balanced_brier": brier_bal,
            "pooled_ece": ece_pool,
            "pooled_brier": brier_pool,
            "method": cal_bal["method"],
        }
        entry["cv_metrics_epoch"] = {
            "oof_auroc": ep_m.auroc,
            "oof_auprc": ep_m.auprc,
            "oof_sensitivity": ep_m.sensitivity,
            "oof_specificity": ep_m.specificity,
            "oof_f1": ep_m.f1,
        }
        entry["cv_metrics_subject"] = {
            "oof_auroc": pool_m.auroc,
            "oof_auprc": pool_m.auprc,
            "oof_sensitivity": pool_m.sensitivity,
            "oof_specificity": pool_m.specificity,
            "oof_f1": pool_m.f1,
            "within_cohort_auroc": within_m.auroc,
            "within_cohort_sensitivity": within_m.sensitivity,
            "within_cohort_specificity": within_m.specificity,
            "within_cohort_f1": within_m.f1,
        }
        entry["oof_cohort_firing_rates"] = fpr
        manifest["branches"][disease] = entry
        summary[disease] = {
            "thr_initial": thr["initial"],
            "subj_sens": pool_m.sensitivity,
            "subj_spec": pool_m.specificity,
            "within_auroc": within_m.auroc,
            "pooled_auroc": pool_m.auroc,
            "balanced_ece": ece_bal,
            "pooled_ece": ece_pool,
            "max_cross_fpr": round(
                max(
                    (v["rate"] for k, v in fpr.items() if not v["is_positive_class"] and k != same_hc),
                    default=0.0,
                ),
                4,
            ),
        }

    # MS synthetic baseline: reconstruct exact validation splits with zero retraining.
    ms_hc_sources = ("hc:ds004348_wake", "hc:ds007338", "hc:ds007526_rest")
    base_hc_mask = np.isin(corpus.cohort_tags, list(ms_hc_sources))
    other_real_mask = np.isin(
        corpus.cohort_tags,
        ["pd:ds007526_rest", "ad:ds006036", "als:eeget_als", "hc:ds006036", "hc:eeget_als"],
    )
    ms_subj_ids = corpus.subject_ids[base_hc_mask | other_real_mask]
    ms_cohorts = corpus.cohort_tags[base_hc_mask | other_real_mask]
    ms_splits = _stratified_cohort_kfold(ms_subj_ids, ms_cohorts, n_splits=folds, seed=seed + 999)
    base_hc_subjs = sorted(set(corpus.subject_ids[base_hc_mask].tolist()))
    rng_side = np.random.default_rng(seed + 77)
    adduct_map = {s: int(rng_side.choice([-1, 1])) for s in base_hc_subjs}
    sub_x = corpus.x_raw[base_hc_mask | other_real_mask]
    sub_y_is_base = base_hc_mask[base_hc_mask | other_real_mask]

    ms_pt_path = output_dir / "ms_ensemble.pt"
    ms_ck = torch.load(ms_pt_path, map_location="cpu", weights_only=True)
    oof_ms_y: list[np.ndarray] = []
    oof_ms_lg: list[np.ndarray] = []
    oof_ms_sid: list[str] = []
    oof_ms_ct: list[str] = []

    for f_idx, (_, va_i) in enumerate(ms_splits):
        f_seed = seed + 3000 + f_idx * 1009
        rng_va = np.random.default_rng(f_seed + 50_000)
        xs_l, ys_l, s_l, c_l = [], [], [], []
        for pos in va_i.tolist():
            ep = sub_x[pos]
            sid = str(ms_subj_ids[pos])
            ct = str(ms_cohorts[pos])
            if sub_y_is_base[pos]:
                xs_l.append(augment_healthy_epoch(ep, rng=rng_va, sps=250, notch_hz=50.0))
                ys_l.append(0)
                s_l.append(f"{sid}:hc")
                c_l.append(ct)
                xs_l.append(
                    synthesize_ms_epoch(
                        ep, rng=rng_va, sps=250, adduct_side=adduct_map[sid], notch_hz=50.0
                    )
                )
                ys_l.append(1)
                s_l.append(f"{sid}:ms")
                c_l.append("ms:synthetic")
            else:
                xs_l.append(ep)
                ys_l.append(0)
                s_l.append(sid)
                c_l.append(ct)
        x_va_f = _apply_frozen_denoiser(
            per_epoch_zscore(np.stack(xs_l, axis=0).astype(np.float32)),
            denoiser_pt,
            device=device,
            batch_size=256,
        )
        m_ms = EEGNetBiLSTMAttention(channels=2).to(device).eval()
        m_ms.load_state_dict(ms_ck["fold_state_dicts"][f_idx], strict=True)
        lg_ms = _eval_fold_logits(m_ms, torch.from_numpy(x_va_f).to(device), batch_size=512)
        oof_ms_y.append(np.asarray(ys_l, dtype=np.int64))
        oof_ms_lg.append(lg_ms)
        oof_ms_sid.extend(s_l)
        oof_ms_ct.extend(c_l)

    ms_y_all = np.concatenate(oof_ms_y, axis=0)
    ms_lg_all = np.concatenate(oof_ms_lg, axis=0)
    ms_sid_all = np.asarray(oof_ms_sid, dtype=str)
    ms_ct_all = np.asarray(oof_ms_ct, dtype=str)
    ms_cal_pooled, ms_pooled_p = select_best_oof_calibrator(
        ms_y_all, ms_lg_all, subject_ids=ms_sid_all.tolist()
    )
    ms_ece_pool, ms_brier_pool = compute_ece_brier(ms_y_all, ms_pooled_p)
    ms_cal_bal = apply_prior_adjustment(
        ms_cal_pooled, prior_pos=float(ms_y_all.mean()), target_prior=0.5
    )
    ms_probs_bal = apply_logit_calibrator(ms_lg_all, ms_cal_bal)
    ms_ece_bal, ms_brier_bal = compute_balanced_ece_brier(ms_y_all, ms_probs_bal)
    ms_ys, ms_ps, _ = aggregate_subject_predictions(ms_sid_all.tolist(), ms_y_all, ms_probs_bal)
    ms_thr = _select_calibrated_thresholds(ms_ys, ms_ps, min_spec=0.90)
    ms_subj_m = compute_binary_metrics(ms_ys, ms_ps, threshold=ms_thr["initial"])
    ms_ep_m = compute_binary_metrics(ms_y_all, ms_probs_bal, threshold=ms_thr["initial"])
    ms_fpr = _compute_cohort_fpr(ms_ct_all, ms_sid_all, ms_y_all, ms_probs_bal, ms_thr["initial"])

    ms_ck["thresholds"] = ms_thr
    ms_ck["calibrator"] = ms_cal_bal
    torch.save(ms_ck, ms_pt_path)

    ms_entry = dict(manifest["branches"]["MS"])
    ms_entry["sha256"] = sha256_file(ms_pt_path)
    ms_entry["thresholds"] = ms_thr
    ms_entry["calibrator"] = ms_cal_bal
    ms_entry["calibration_metrics_oof"] = {
        "ece": ms_ece_bal,
        "brier": ms_brier_bal,
        "balanced_ece": ms_ece_bal,
        "balanced_brier": ms_brier_bal,
        "pooled_ece": ms_ece_pool,
        "pooled_brier": ms_brier_pool,
        "method": ms_cal_bal["method"],
    }
    ms_entry["cv_metrics_epoch"] = {
        "oof_auroc": ms_ep_m.auroc,
        "oof_auprc": ms_ep_m.auprc,
        "oof_sensitivity": ms_ep_m.sensitivity,
        "oof_specificity": ms_ep_m.specificity,
        "oof_f1": ms_ep_m.f1,
    }
    ms_entry["cv_metrics_subject"] = {
        "oof_auroc": ms_subj_m.auroc,
        "oof_auprc": ms_subj_m.auprc,
        "oof_sensitivity": ms_subj_m.sensitivity,
        "oof_specificity": ms_subj_m.specificity,
        "oof_f1": ms_subj_m.f1,
    }
    ms_entry["oof_cohort_firing_rates"] = ms_fpr
    manifest["branches"]["MS"] = ms_entry
    summary["MS"] = {
        "thr_initial": ms_thr["initial"],
        "subj_sens": ms_subj_m.sensitivity,
        "subj_spec": ms_subj_m.specificity,
        "pooled_auroc": ms_subj_m.auroc,
        "balanced_ece": ms_ece_bal,
        "pooled_ece": ms_ece_pool,
        "max_real_neg_fpr": round(
            max((v["rate"] for v in ms_fpr.values() if not v["is_positive_class"]), default=0.0), 4
        ),
    }

    save_manifest_atomic(manifest_path, manifest)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2A bagged multi-cohort trainer.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--denoiser-pt", type=Path, default=Path("checkpoints/denoiser_pretrained.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--recalibrate-only", action="store_true")
    args = parser.parse_args(argv)

    if args.recalibrate_only:
        summary = recalibrate_phase2a_manifest(
            repo_root=REPO_ROOT,
            denoiser_pt=args.denoiser_pt,
            output_dir=args.output_dir,
            folds=args.folds,
            seed=args.seed,
            device_pref=args.device,
        )
        print(json.dumps(summary, indent=2))
        return 0

    summary = train_and_export_phase2a(
        repo_root=REPO_ROOT,
        denoiser_pt=args.denoiser_pt,
        output_dir=args.output_dir,
        folds=args.folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        device_pref=args.device,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
