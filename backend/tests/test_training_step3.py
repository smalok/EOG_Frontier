"""Tests for Step 3 offline training pipeline and SHA-256 checkpoint loading."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import mne
import numpy as np
import pytest
import torch

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.metrics import (  # noqa: E402
    aggregate_subject_predictions,
    calibrate_thresholds,
    optimize_pr_f1,
)
from training.preprocessing import (  # noqa: E402
    extract_2ch_from_mne_raw,
    preprocess_2ch_signal,
)
from training.pretrain_denoising import main as pretrain_main  # noqa: E402
from training.train_pipeline import main as train_main  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.ml.classifier import EEGNetBiLSTMAttention  # noqa: E402
from app.services.ml_service import MLRuntimeService  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_preprocess_2ch_signal_resamples_filters_and_rejects_bad_epochs() -> None:
    fs_in = 500.0
    n_sec = 6
    t = np.arange(int(fs_in * n_sec), dtype=np.float64) / fs_in
    h = 60.0 * np.sin(2.0 * np.pi * 4.0 * t)
    v = 90.0 * np.sin(2.0 * np.pi * 2.0 * t)
    sig = np.vstack((h, v))
    # Inject flatline in second 2 and saturation spike in second 4.
    sig[:, 500:1000] = 0.0
    sig[0, 1750] = 5000.0

    epochs = preprocess_2ch_signal(sig, src_sps=fs_in, target_sps=250, epoch_len=250, notch_hz=50.0)
    assert epochs.ndim == 3
    assert epochs.shape[1:] == (2, 250)
    assert epochs.dtype == np.float32
    assert 1 <= epochs.shape[0] < n_sec
    assert np.all(np.isfinite(epochs))


def test_extract_2ch_from_mne_raw_proxy_and_dedicated_eog() -> None:
    sfreq = 250.0
    n = 500
    t = np.arange(n) / sfreq
    # Frontal proxy test (MNE stores Volts).
    f7 = 30e-6 * np.sin(2 * np.pi * 2 * t)
    f8 = -30e-6 * np.sin(2 * np.pi * 2 * t)
    fp1 = 100e-6 * np.sin(2 * np.pi * 1 * t)
    fp2 = 100e-6 * np.sin(2 * np.pi * 1 * t)
    cz = np.zeros(n)
    info = mne.create_info(["F7", "F8", "Fp1", "Fp2", "Cz"], sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(np.vstack([f7, f8, fp1, fp2, cz]), info, verbose=False)

    sig_uv, fs_out, mode, h_def, v_def = extract_2ch_from_mne_raw(raw)
    assert fs_out == sfreq
    assert mode == "frontal_eeg_proxy"
    assert h_def == "F7-F8"
    assert "Fp1" in v_def and "Fp2" in v_def
    # Bilateral blink polarity is preserved (not canceled by Fp1 - Fp2).
    assert np.max(np.abs(sig_uv[0])) == pytest.approx(60.0, abs=1.0)
    assert np.max(np.abs(sig_uv[1])) == pytest.approx(100.0, abs=1.0)

    # Dedicated EOG priority test.
    eogl = 40e-6 * np.ones(n)
    eogr = -40e-6 * np.ones(n)
    info_eog = mne.create_info(
        ["EOG-L", "EOG-R", "Fp1", "Fp2", "Cz"],
        sfreq=sfreq,
        ch_types=["eog", "eog", "eeg", "eeg", "eeg"],
    )
    raw_eog = mne.io.RawArray(np.vstack([eogl, eogr, fp1, fp2, cz]), info_eog, verbose=False)
    sig_eog, _, mode_eog, h_eog_def, _ = extract_2ch_from_mne_raw(raw_eog)
    assert mode_eog == "dedicated_eog"
    assert "EOG" in h_eog_def
    assert np.mean(sig_eog[0]) == pytest.approx(80.0, abs=1e-3)


def test_metrics_pr_subject_agg_and_threshold_ordering() -> None:
    sids = ["S1", "S1", "S2", "S2", "S3", "S3", "S4", "S4"]
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.2, 0.4, 0.6, 0.8, 0.75, 0.95])

    pr = optimize_pr_f1(y_true, y_prob)
    assert pr.f1 == pytest.approx(1.0)

    ys, ps, uniq = aggregate_subject_predictions(sids, y_true, y_prob)
    assert uniq == ["S1", "S2", "S3", "S4"]
    assert ys.tolist() == [0, 0, 1, 1]
    assert ps.tolist() == pytest.approx([0.15, 0.30, 0.70, 0.85])

    thr = calibrate_thresholds(y_true, y_prob)
    assert 0.0 < thr["initial"] <= thr["confirm"] <= thr["high"] < 1.0

    with pytest.raises(ValueError, match="Conflicting labels"):
        aggregate_subject_predictions(["S1", "S1"], np.array([0, 1]), np.array([0.2, 0.8]))


def test_pretrain_and_train_synthetic_smoke_and_manifest(tmp_path: Path) -> None:
    den_path = tmp_path / "denoiser_pretrained.pt"
    art_dir = tmp_path / "artifacts"
    rc_pre = pretrain_main(
        [
            "--synthetic-smoke",
            "--epochs",
            "1",
            "--batch-size",
            "32",
            "--device",
            "cpu",
            "--out-path",
            str(den_path),
            "--manifest-dir",
            str(art_dir),
        ]
    )
    assert rc_pre == 0
    assert den_path.is_file()

    rc_tr = train_main(
        [
            "--disease",
            "AD",
            "--folds",
            "3",
            "--epochs",
            "1",
            "--batch-size",
            "32",
            "--device",
            "cpu",
            "--synthetic-smoke",
            "--pretrained-denoiser",
            str(den_path),
            "--output-dir",
            str(art_dir),
        ]
    )
    assert rc_tr == 0

    manifest = json.loads((art_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["denoiser"]["validation_status"] == "synthetic_smoke_only"
    ad_meta = manifest["branches"]["AD"]
    assert ad_meta["validation_status"] == "synthetic_smoke_only"
    assert ad_meta["is_untrained_scaffold"] is True
    assert 0.0 < ad_meta["thresholds"]["initial"] <= ad_meta["thresholds"]["confirm"] <= ad_meta["thresholds"]["high"] < 1.0


def test_runtime_weights_loader_security_and_honesty_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights_dir = tmp_path / "models"
    weights_dir.mkdir()

    model = EEGNetBiLSTMAttention(channels=2).eval()
    ad_pt = weights_dir / "ad_best.pt"
    pd_pt = weights_dir / "pd_best.pt"
    als_pt = weights_dir / "als_best.pt"
    torch.save({"state_dict": model.state_dict()}, ad_pt)
    torch.save({"state_dict": model.state_dict()}, pd_pt)
    torch.save({"state_dict": model.state_dict()}, als_pt)

    manifest = {
        "schema_version": "1.0",
        "branches": {
            # Valid public-proxy trained AD -> branch flag clears to False.
            "AD": {
                "file": "ad_best.pt",
                "sha256": _sha256(ad_pt),
                "model_version": "ad-proxy-v1.0",
                "validation_status": "public_proxy_cv_trained",
                "sample_rate_sps": 250,
                "thresholds": {"initial": 0.42, "confirm": 0.52, "high": 0.72},
            },
            # Synthetic smoke PD -> MUST stay is_untrained_scaffold=True.
            "PD": {
                "file": "pd_best.pt",
                "sha256": _sha256(pd_pt),
                "model_version": "pd-smoke-v0.0",
                "validation_status": "synthetic_smoke_only",
                "sample_rate_sps": 250,
            },
            # Tampered checksum ALS -> MUST be rejected (stay True).
            "ALS": {
                "file": "als_best.pt",
                "sha256": "0" * 64,
                "model_version": "als-tampered",
                "validation_status": "public_proxy_cv_trained",
                "sample_rate_sps": 250,
            },
        },
    }
    (weights_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    monkeypatch.setenv("MODEL_WEIGHTS_DIR", str(weights_dir))
    get_settings.cache_clear()
    try:
        svc = MLRuntimeService()
        snap = svc.status_snapshot()
        flags = snap["branch_untrained_flags"]
        assert flags["AD"] is False
        assert flags["PD"] is True
        assert flags["ALS"] is True
        assert flags["MS"] is True
        # Top-level flag remains True while any branch (PD, ALS, MS) is untrained.
        assert snap["is_untrained_scaffold"] is True

        # Verify ONNX fast path preserves per-branch flags & model versions.
        t = np.arange(250, dtype=np.float64) / 250.0
        bundle = svc.analyze_epoch(
            h_eog_uv=(80.0 * np.sin(2 * np.pi * 2.0 * t)).tolist(),
            v_eog_uv=(60.0 * np.sin(2 * np.pi * 1.2 * t)).tolist(),
            sample_rate_sps=250,
        )
        assert bundle.ensemble.branches["AD"].is_untrained_scaffold is False
        assert bundle.ensemble.branches["AD"].model_version == "ad-proxy-v1.0"
        assert bundle.ensemble.branches["AD"].threshold_initial == pytest.approx(0.42)
        assert bundle.ensemble.branches["MS"].is_untrained_scaffold is True
        assert bundle.ensemble.branches["PD"].is_untrained_scaffold is True
        assert bundle.ensemble.branches["ALS"].is_untrained_scaffold is True
    finally:
        get_settings.cache_clear()


def test_audit_hardening_auprc_ties_loader_isolation_and_eeget_grouping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.metrics import compute_binary_metrics
    from training.preprocessing import _infer_eeget_als_label

    # 1. Tied constant probabilities must give identical prevalence AUPRC regardless of row order.
    y_sorted = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    y_rev = y_sorted[::-1]
    p_const = np.full(8, 0.5)
    m_a = compute_binary_metrics(y_sorted, p_const, threshold=0.5)
    m_b = compute_binary_metrics(y_rev, p_const, threshold=0.5)
    assert m_a.auprc == pytest.approx(0.25, abs=1e-6)
    assert m_b.auprc == pytest.approx(0.25, abs=1e-6)

    # 1b. Positive-majority (80% pos, like PD 116 vs 28) must NOT collapse initial threshold
    # via degenerate PR-F1=0.0.
    y_maj = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    p_maj = np.array([0.32, 0.38, 0.52, 0.55, 0.58, 0.62, 0.66, 0.70, 0.75, 0.80])
    thr_maj = calibrate_thresholds(y_maj, p_maj)
    assert thr_maj["initial"] == pytest.approx(thr_maj["youden_threshold"], abs=1e-6)
    assert thr_maj["initial"] > 0.38

    # 2. EEGET-ALS multi-session layout groups strictly by subject ID (parts[1]).
    assert _infer_eeget_als_label("EEGET-ALS Dataset/ALS01/time10/scenario3/EEG.edf", {}) == ("ALS01", 1)
    assert _infer_eeget_als_label("EEGET-ALS Dataset/id99/time1/scenario7/EEG.edf", {}) == ("id99", 0)

    # 3. Path traversal, bad sample_rate_sps, tampered denoiser, and non-int branch field must not
    # break loading of remaining valid branches.
    weights_dir = tmp_path / "hardened"
    weights_dir.mkdir()
    model = EEGNetBiLSTMAttention(channels=2).eval()
    ad_pt = weights_dir / "ad_best.pt"
    pd_pt = weights_dir / "pd_best.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "disease": "AD",
            "validation_status": "public_proxy_cv_trained",
            "is_untrained_scaffold": False,
            "sample_rate_sps": 250,
        },
        ad_pt,
    )
    torch.save({"state_dict": model.state_dict()}, pd_pt)
    outside = tmp_path / "escape.pt"
    torch.save({"state_dict": model.state_dict()}, outside)

    manifest = {
        "schema_version": "1.0",
        "denoiser": {
            "file": "missing_den.pt",
            "sha256": "0" * 64,
            "validation_status": "public_proxy_pretrained",
        },
        "branches": {
            "PD": {
                "file": "pd_best.pt",
                "sha256": _sha256(pd_pt),
                "validation_status": "public_proxy_cv_trained",
                "sample_rate_sps": "bad-int",
            },
            "MS": {
                "file": "../escape.pt",
                "sha256": _sha256(outside),
                "validation_status": "public_proxy_cv_trained",
                "sample_rate_sps": 250,
            },
            "ALS": {
                "file": "ad_best.pt",
                "sha256": _sha256(ad_pt),
                "validation_status": "public_proxy_cv_trained",
                "sample_rate_sps": 500,
            },
            "AD": {
                "file": "ad_best.pt",
                "sha256": _sha256(ad_pt),
                "model_version": "ad-proxy-v1.0",
                "validation_status": "public_proxy_cv_trained",
                "sample_rate_sps": 250,
                "thresholds": {"initial": 0.6, "confirm": 0.4, "high": 0.3},
            },
        },
    }
    (weights_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    monkeypatch.setenv("MODEL_WEIGHTS_DIR", str(weights_dir))
    get_settings.cache_clear()
    try:
        svc = MLRuntimeService()
        snap = svc.status_snapshot()
        assert snap["denoiser_pretrained"] is False
        assert snap["branch_untrained_flags"] == {"PD": True, "AD": False, "MS": True, "ALS": True}
        assert snap["is_untrained_scaffold"] is True
    finally:
        get_settings.cache_clear()
