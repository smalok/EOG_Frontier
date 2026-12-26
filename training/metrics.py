"""Pure NumPy/SciPy binary classification metrics and threshold calibration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import rankdata

_EPS: float = 1e-12


@dataclass(frozen=True, slots=True)
class BinaryMetrics:
    """Summary metrics for one binary neurodegenerative screening classifier."""

    auroc: float
    auprc: float
    sensitivity: float
    specificity: float
    f1: float
    threshold: float


@dataclass(frozen=True, slots=True)
class YoudenResult:
    """Optimal operating point maximizing Youden's J (sensitivity + specificity - 1)."""

    threshold: float
    j_statistic: float
    sensitivity: float
    specificity: float


def _validate_binary_inputs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    if yt.size != yp.size or yt.size == 0:
        raise ValueError(f"Mismatched or empty inputs: y_true={yt.shape}, y_prob={yp.shape}")
    if not np.all(np.isin(yt, (0, 1))):
        raise ValueError("y_true must contain only 0 and 1 values")
    if not np.all(np.isfinite(yp)):
        raise ValueError("y_prob contains NaN or Inf values")
    return yt, np.clip(yp, 0.0, 1.0)


def _compute_auroc(yt: np.ndarray, yp: np.ndarray) -> float:
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(yp, method="average")
    pos_rank_sum = float(np.sum(ranks[yt == 1]))
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return float(np.clip(u_stat / (n_pos * n_neg), 0.0, 1.0))


def _compute_auprc(yt: np.ndarray, yp: np.ndarray) -> float:
    n_pos = int(np.sum(yt == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-yp, kind="mergesort")
    yp_sorted = yp[order]
    yt_sorted = yt[order]
    # Collapse tied probability groups so AUPRC is order-independent on constant/tied scores.
    distinct_idx = np.flatnonzero(np.diff(yp_sorted) != 0)
    threshold_idx = np.concatenate((distinct_idx, [yt_sorted.size - 1]))
    tp = np.cumsum(yt_sorted == 1)[threshold_idx]
    fp = np.cumsum(yt_sorted == 0)[threshold_idx]
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / float(n_pos)
    precision_ext = np.concatenate(([1.0], precision))
    recall_ext = np.concatenate(([0.0], recall))
    return float(np.clip(np.sum(np.diff(recall_ext) * precision_ext[1:]), 0.0, 1.0))


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> BinaryMetrics:
    """Compute AUROC, AUPRC, sensitivity, specificity, and F1 score."""
    yt, yp = _validate_binary_inputs(y_true, y_prob)
    y_pred = (yp >= threshold).astype(np.int64)

    tp = int(np.sum((yt == 1) & (y_pred == 1)))
    tn = int(np.sum((yt == 0) & (y_pred == 0)))
    fp = int(np.sum((yt == 0) & (y_pred == 1)))
    fn = int(np.sum((yt == 1) & (y_pred == 0)))

    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    f1 = (2.0 * precision * sensitivity) / max(precision + sensitivity, _EPS)

    return BinaryMetrics(
        auroc=round(_compute_auroc(yt, yp), 6),
        auprc=round(_compute_auprc(yt, yp), 6),
        sensitivity=round(float(sensitivity), 6),
        specificity=round(float(specificity), 6),
        f1=round(float(f1), 6),
        threshold=float(threshold),
    )


def optimize_youden_j(y_true: np.ndarray, y_prob: np.ndarray) -> YoudenResult:
    """Find the probability threshold maximizing Youden's J statistic."""
    yt, yp = _validate_binary_inputs(y_true, y_prob)
    candidates = np.unique(np.concatenate(([0.0], yp, [1.0 + 1e-9])))
    n_pos = max(int(np.sum(yt == 1)), 1)
    n_neg = max(int(np.sum(yt == 0)), 1)

    best_j = -2.0
    best_thr = 0.5
    best_sens = 0.0
    best_spec = 0.0

    for thr in candidates:
        y_pred = (yp >= thr).astype(np.int64)
        tp = int(np.sum((yt == 1) & (y_pred == 1)))
        tn = int(np.sum((yt == 0) & (y_pred == 0)))
        sens = tp / float(n_pos)
        spec = tn / float(n_neg)
        j_stat = sens + spec - 1.0
        if j_stat > best_j:
            best_j = j_stat
            best_thr = float(np.clip(thr, 0.0, 1.0))
            best_sens = sens
            best_spec = spec

    return YoudenResult(
        threshold=round(best_thr, 6),
        j_statistic=round(float(best_j), 6),
        sensitivity=round(float(best_sens), 6),
        specificity=round(float(best_spec), 6),
    )


@dataclass(frozen=True, slots=True)
class PrecisionRecallThreshold:
    """Optimal operating point maximizing F1 score across probability thresholds."""

    threshold: float
    f1: float
    precision: float
    recall: float


def optimize_pr_f1(y_true: np.ndarray, y_prob: np.ndarray) -> PrecisionRecallThreshold:
    """Find the probability threshold maximizing binary F1 score."""
    yt, yp = _validate_binary_inputs(y_true, y_prob)
    n_pos = int(np.sum(yt == 1))
    if n_pos == 0:
        return PrecisionRecallThreshold(threshold=0.5, f1=0.0, precision=0.0, recall=0.0)

    candidates = np.unique(np.concatenate(([0.0], yp, [1.0 + 1e-9])))
    best_f1 = -1.0
    best_thr = 0.5
    best_prec = 0.0
    best_rec = 0.0

    for thr in candidates:
        y_pred = yp >= thr
        tp = int(np.sum((yt == 1) & y_pred))
        fp = int(np.sum((yt == 0) & y_pred))
        prec = tp / max(tp + fp, 1)
        rec = tp / float(n_pos)
        f1 = (2.0 * prec * rec) / max(prec + rec, _EPS)
        if f1 > best_f1 + _EPS or (
            abs(f1 - best_f1) <= _EPS and prec > best_prec + _EPS
        ):
            best_f1 = f1
            best_thr = float(np.clip(thr, 0.0, 1.0))
            best_prec = prec
            best_rec = rec

    return PrecisionRecallThreshold(
        threshold=round(best_thr, 6),
        f1=round(float(best_f1), 6),
        precision=round(float(best_prec), 6),
        recall=round(float(best_rec), 6),
    )


def aggregate_subject_predictions(
    subject_ids: Sequence[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Aggregate epoch probabilities to subject-level mean probabilities.

    Validates that every epoch for a given ``subject_id`` shares the same label.
    Returns ``(y_true_subject, y_prob_subject, unique_subject_ids)`` sorted
    deterministically by subject ID.
    """
    yt, yp = _validate_binary_inputs(y_true, y_prob)
    if len(subject_ids) != yt.size:
        raise ValueError(
            f"subject_ids length ({len(subject_ids)}) != y_true length ({yt.size})"
        )

    grouped_probs: dict[str, list[float]] = {}
    subject_labels: dict[str, int] = {}

    for raw_sid, lbl_val, prob_val in zip(subject_ids, yt.tolist(), yp.tolist(), strict=True):
        sid = str(raw_sid)
        lbl = int(lbl_val)
        if sid in subject_labels and subject_labels[sid] != lbl:
            raise ValueError(f"Conflicting labels for subject_id {sid!r}")
        subject_labels[sid] = lbl
        grouped_probs.setdefault(sid, []).append(float(prob_val))

    unique_sids = sorted(grouped_probs.keys())
    y_true_subj = np.array([subject_labels[sid] for sid in unique_sids], dtype=np.int64)
    y_prob_subj = np.array(
        [float(np.mean(grouped_probs[sid])) for sid in unique_sids], dtype=np.float64
    )
    return y_true_subj, y_prob_subj, unique_sids


def calibrate_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Calibrate Gate 1/2 thresholds strictly satisfying ``0 < initial <= confirm <= high < 1``."""
    yt, yp = _validate_binary_inputs(y_true, y_prob)
    youden = optimize_youden_j(yt, yp)
    pr_f1 = optimize_pr_f1(yt, yp)

    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    pos_ratio = n_pos / float(max(yt.size, 1))

    # Only blend PR-F1 for rare-positive cohorts (e.g. ALS); on positive-majority
    # cohorts (e.g. PD 116 vs 28), PR-F1 collapses to threshold 0.0 (specificity = 0).
    if pos_ratio < 0.20 and n_neg > 0 and pr_f1.threshold > 0.05:
        raw_initial = 0.5 * youden.threshold + 0.5 * pr_f1.threshold
    else:
        raw_initial = youden.threshold

    initial = round(float(np.clip(raw_initial, 0.20, 0.85)), 6)
    confirm_raw = max(initial + 0.05, pr_f1.threshold)
    confirm = round(float(np.clip(confirm_raw, 0.25, 0.90)), 6)
    confirm = max(initial, confirm)

    q85_pos_or_075 = float(np.quantile(yp[yt == 1], 0.85)) if n_pos > 0 else 0.75
    high = round(float(np.clip(max(confirm + 0.10, q85_pos_or_075), confirm, 0.95)), 6)

    return {
        "initial": initial,
        "high": high,
        "confirm": confirm,
        "youden_threshold": youden.threshold,
        "pr_f1_threshold": pr_f1.threshold,
    }


def _stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(logits, dtype=np.float64), -40.0, 40.0)
    return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=np.float64)


def _binary_nll(yt: np.ndarray, logits: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    # Stable BCE with logits: max(z,0) - z*y + log(1 + exp(-|z|))
    loss = np.maximum(z, 0.0) - z * yt + np.log1p(np.exp(-np.abs(z)))
    return float(np.mean(loss))


def compute_ece_brier(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[float, float]:
    """Compute Expected Calibration Error (ECE) and Brier score."""
    yt, yp = _validate_binary_inputs(y_true, y_prob)
    yt_f = yt.astype(np.float64)
    brier = float(np.mean((yp - yt_f) ** 2))
    edges = np.linspace(0.0, 1.0, max(2, n_bins) + 1)
    ece = 0.0
    total = float(yt.size)
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (yp >= lo) & (yp < hi if i < len(edges) - 2 else yp <= hi)
        if np.any(mask):
            weight = float(np.sum(mask)) / total
            ece += weight * abs(float(np.mean(yt_f[mask])) - float(np.mean(yp[mask])))
    return round(float(ece), 6), round(float(brier), 6)


def compute_balanced_ece_brier(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[float, float]:
    """Compute class-balanced (50/50 prevalence weighted) ECE and Brier score."""
    yt, yp = _validate_binary_inputs(y_true, y_prob)
    yt_f = yt.astype(np.float64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return compute_ece_brier(yt, yp, n_bins=n_bins)
    weights = np.where(yt == 1, 0.5 / float(n_pos), 0.5 / float(n_neg))
    brier = float(np.sum(weights * ((yp - yt_f) ** 2)))
    edges = np.linspace(0.0, 1.0, max(2, n_bins) + 1)
    ece = 0.0
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (yp >= lo) & (yp < hi if i < len(edges) - 2 else yp <= hi)
        if np.any(mask):
            w_bin = float(np.sum(weights[mask]))
            if w_bin > 0.0:
                acc_bin = float(np.sum(weights[mask] * yt_f[mask]) / w_bin)
                conf_bin = float(np.sum(weights[mask] * yp[mask]) / w_bin)
                ece += w_bin * abs(acc_bin - conf_bin)
    return round(float(ece), 6), round(float(brier), 6)


def apply_prior_adjustment(
    calibrator: dict[str, Any],
    *,
    prior_pos: float,
    target_prior: float = 0.5,
) -> dict[str, Any]:
    """Shift a Platt/temperature calibrator intercept from ``prior_pos`` to ``target_prior``."""
    p_src = float(np.clip(prior_pos, 1e-6, 1.0 - 1e-6))
    p_dst = float(np.clip(target_prior, 1e-6, 1.0 - 1e-6))
    logit_shift = float(np.log((p_dst / (1.0 - p_dst)) / (p_src / (1.0 - p_src))))
    pooled_bias = float(calibrator.get("bias", 0.0))
    return {
        "method": f"{calibrator.get('method', 'platt')}_prior_adjusted",
        "scale": float(calibrator.get("scale", 1.0)),
        "bias": round(pooled_bias + logit_shift, 6),
        "pooled_bias": round(pooled_bias, 6),
        "prior_pos": round(p_src, 6),
        "target_prior": round(p_dst, 6),
        "logit_shift": round(logit_shift, 6),
        **(
            {"cv_scores": calibrator["cv_scores"]}
            if "cv_scores" in calibrator
            else {}
        ),
    }


def fit_temperature_scaling(y_true: np.ndarray, logits: np.ndarray) -> dict[str, Any]:
    """Fit monotone temperature scalar ``T > 0`` minimizing NLL on OOF logits."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1).astype(np.float64)
    lg = np.asarray(logits, dtype=np.float64).reshape(-1)
    if yt.size != lg.size or yt.size == 0 or not np.all(np.isfinite(lg)):
        return {"method": "temperature", "scale": 1.0, "bias": 0.0, "temperature": 1.0}

    def obj(temp: float) -> float:
        return _binary_nll(yt, lg / temp)

    res = minimize_scalar(obj, bounds=(0.15, 10.0), method="bounded")
    best_t = float(res.x) if np.isfinite(res.x) and res.x > 0.0 else 1.0
    return {
        "method": "temperature",
        "scale": round(1.0 / best_t, 6),
        "bias": 0.0,
        "temperature": round(best_t, 6),
    }


def fit_platt_scaling(
    y_true: np.ndarray,
    logits: np.ndarray,
    *,
    l2_reg: float = 1e-3,
) -> dict[str, Any]:
    """Fit monotone Platt scaling ``sigmoid(a * logit + b)`` with ``a > 0``."""
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1).astype(np.float64)
    lg = np.asarray(logits, dtype=np.float64).reshape(-1)
    if yt.size != lg.size or yt.size == 0 or not np.all(np.isfinite(lg)):
        return {"method": "platt", "scale": 1.0, "bias": 0.0}

    def obj(params: np.ndarray) -> float:
        log_a, b = float(params[0]), float(params[1])
        a = float(np.exp(np.clip(log_a, -3.5, 3.5)))
        reg = l2_reg * ((log_a) ** 2 + (b) ** 2)
        return _binary_nll(yt, a * lg + b) + reg

    res = minimize(obj, x0=np.array([0.0, 0.0]), method="L-BFGS-B")
    log_a = float(res.x[0]) if res.success or np.all(np.isfinite(res.x)) else 0.0
    b = float(res.x[1]) if res.success or np.all(np.isfinite(res.x)) else 0.0
    a = float(np.exp(np.clip(log_a, -3.5, 3.5)))
    return {
        "method": "platt",
        "scale": round(a, 6),
        "bias": round(b, 6),
    }


def apply_logit_calibrator(logits: np.ndarray, cal: dict[str, Any] | None) -> np.ndarray:
    """Apply a serialized Platt/temperature calibrator to raw logits."""
    lg = np.asarray(logits, dtype=np.float64)
    if not cal:
        return _stable_sigmoid(lg)
    scale = float(cal.get("scale", 1.0))
    bias = float(cal.get("bias", 0.0))
    return _stable_sigmoid(scale * lg + bias)


def select_best_oof_calibrator(
    y_true: np.ndarray,
    oof_logits: np.ndarray,
    *,
    subject_ids: Sequence[str] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compare identity, temperature, and Platt scaling using OOF NLL/Brier/ECE.

    When ``subject_ids`` are supplied, evaluates each method with simple 5-fold
    subject-grouped cross-validation inside the OOF array to prevent overfitting,
    then refits the winning method on the full OOF logits.
    """
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    lg = np.asarray(oof_logits, dtype=np.float64).reshape(-1)

    def _fit_one(method: str, y_sub: np.ndarray, z_sub: np.ndarray) -> dict[str, Any]:
        if method == "temperature":
            return fit_temperature_scaling(y_sub, z_sub)
        if method == "platt":
            return fit_platt_scaling(y_sub, z_sub)
        return {"method": "identity", "scale": 1.0, "bias": 0.0}

    methods = ("identity", "temperature", "platt")
    scores: dict[str, float] = {}
    if subject_ids is not None and len(set(subject_ids)) >= 10:
        uniq = sorted(set(str(s) for s in subject_ids))
        sid_arr = np.asarray([str(s) for s in subject_ids])
        for method in methods:
            cv_probs = np.empty_like(lg, dtype=np.float64)
            for k in range(5):
                val_s = {s for i, s in enumerate(uniq) if i % 5 == k}
                vm = np.isin(sid_arr, list(val_s))
                tm = ~vm
                cal_k = _fit_one(method, yt[tm], lg[tm])
                cv_probs[vm] = apply_logit_calibrator(lg[vm], cal_k)
            ece_k, brier_k = compute_ece_brier(yt, cv_probs)
            scores[method] = brier_k + 0.5 * ece_k
    else:
        for method in methods:
            cal_m = _fit_one(method, yt, lg)
            p_m = apply_logit_calibrator(lg, cal_m)
            ece_m, brier_m = compute_ece_brier(yt, p_m)
            scores[method] = brier_m + 0.5 * ece_m

    best_method = min(methods, key=lambda m: scores[m])
    best_cal = _fit_one(best_method, yt, lg)
    best_cal["cv_scores"] = {k: round(v, 6) for k, v in scores.items()}
    return best_cal, apply_logit_calibrator(lg, best_cal)
