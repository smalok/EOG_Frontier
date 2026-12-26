"""Phase 2A regression tests: bipolar derivation, OOF calibration, abstain gate, cold-start."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mne
import numpy as np
import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.metrics import (  # noqa: E402
    compute_ece_brier,
    select_best_oof_calibrator,
)
from training.preprocessing import extract_2ch_from_mne_raw  # noqa: E402

from app.api.v1.sessions import _compute_full_session_analysis  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.ml.scale_features import (  # noqa: E402
    SCALE_FEATURE_NAMES,
    assess_epoch_physical_validity,
    extract_epoch_scale_features,
)
from app.services.ml_service import MLRuntimeService  # noqa: E402
from app.services.pdf_report import generate_session_report_pdf  # noqa: E402


def test_4ch_eog_bipolar_derivation_removes_unipolar_duplication() -> None:
    rng = np.random.default_rng(7)
    sfreq = 250.0
    n = 1000
    common = 80e-6 * rng.normal(size=n)
    h_diff = 30e-6 * np.sin(2 * np.pi * 1.5 * np.arange(n) / sfreq)
    v_blink = 90e-6 * np.exp(-0.5 * ((np.arange(n) / sfreq - 2.0) / 0.08) ** 2)
    data = np.vstack(
        [
            common + 0.5 * h_diff,
            common + 0.2 * h_diff,
            common - 0.2 * h_diff,
            common - 0.5 * h_diff,
            v_blink + 5e-6 * rng.normal(size=n),
            v_blink + 5e-6 * rng.normal(size=n),
            np.zeros(n),
        ]
    )
    info = mne.create_info(
        ["EOG1", "EOG2", "EOG3", "EOG4", "Fp1", "Fp2", "Pz"],
        sfreq=sfreq,
        ch_types=["eeg"] * 7,
    )
    raw = mne.io.RawArray(data, info, verbose=False)
    sig_uv, fs_out, mode, h_def, v_def = extract_2ch_from_mne_raw(raw)
    assert fs_out == sfreq
    assert mode == "bipolar_eog_proxy"
    assert h_def == "EOG1-EOG4"
    assert v_def == "0.5*(Fp1+Fp2)-Pz"
    corr = abs(float(np.corrcoef(sig_uv[0], sig_uv[1])[0, 1]))
    assert corr < 0.25


def test_oof_calibrator_fixes_logit_bias_shift() -> None:
    rng = np.random.default_rng(42)
    n = 400
    y = rng.integers(0, 2, size=n)
    # Simulate severe pos_weight shift (+2.0 bias) and overconfident scale (2.5x).
    logits = 2.5 * (y * 2.0 - 1.0) + 2.0 + rng.normal(0.0, 1.0, size=n)
    sids = [f"S-{i % 20}" for i in range(n)]
    raw_probs = 1.0 / (1.0 + np.exp(-logits))
    ece_before, brier_before = compute_ece_brier(y, raw_probs)

    cal, cal_probs = select_best_oof_calibrator(y, logits, subject_ids=sids)
    ece_after, brier_after = compute_ece_brier(y, cal_probs)
    assert cal["method"] in ("platt", "temperature")
    assert brier_after < brier_before
    assert ece_after < ece_before


def test_scale_features_and_physical_validity_gate() -> None:
    t = np.arange(250, dtype=np.float64) / 250.0
    small = np.vstack((10.0 * np.sin(2 * np.pi * 2.0 * t), 10.0 * np.cos(2 * np.pi * 2.0 * t)))
    large = small * 20.0
    f_small = extract_epoch_scale_features(small)
    f_large = extract_epoch_scale_features(large)
    assert f_small.shape == (len(SCALE_FEATURE_NAMES),)
    # Absolute RMS feature strictly differentiates 10 uV vs 200 uV.
    assert f_large[0] > f_small[0] + 2.0

    ok = assess_epoch_physical_validity(large, large, lead_off_ok=True)
    assert ok.passed is True

    sat = assess_epoch_physical_validity(small * 400.0, small * 400.0, lead_off_ok=True)
    assert sat.passed is False and sat.is_saturated is True

    flat = assess_epoch_physical_validity(np.zeros((2, 250)), np.zeros((2, 250)))
    assert flat.passed is False and flat.is_flatline is True


def test_cold_start_get_prefilter_and_abstain_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    get_settings.cache_clear()
    try:
        fresh = MLRuntimeService()
        # Must NOT raise AssertionError on a cold, uninitialized service.
        pf = fresh.get_prefilter(250)
        assert pf.sample_rate_sps == 250

        # Saturated rail capture (analogous to 7daa256a) must abstain with probability=None.
        t = np.arange(250 * 8, dtype=np.float64) / 250.0
        rail_h = (350_000.0 * np.sin(2 * np.pi * 1.5 * t)).tolist()
        rail_v = (350_000.0 * np.cos(2 * np.pi * 1.5 * t)).tolist()
        res = _compute_full_session_analysis(
            wf_epochs=[(rail_h, rail_v, 250)],
            lead_off_ok=True,
            sample_rate_sps=250,
            duration_seconds=8.0,
        )
        assert res["overall_outcome"] == "suppressed"
        assert res["valid_epoch_count"] == 0
        assert "Inconclusive" in res["summary_text"]
        for code in ("PD", "AD", "MS", "ALS"):
            br = res["branch_results"][code]
            assert br["abstained"] is True
            assert br["probability"] is None
            assert br["decision"] == "inconclusive"
            assert br["gate2_status"] == "suppressed"

        # PDF generator must render abstained/inconclusive reports cleanly without crashing.
        pdf_bytes = generate_session_report_pdf(
            report={
                "id": "rep-abstain",
                "session_id": "sess-abstain",
                "updated_at": "2026-12-23T12:00:00Z",
                "operating_mode": "mode_1_usb_isolated",
                "sample_rate_sps": 250,
                "duration_seconds": 8.0,
                "validity_status": "too_short",
                "epoch_count": 8,
                "valid_epoch_count": 0,
                "valid_epoch_pct": 0.0,
                "mean_snr_db": -0.5,
                "mean_baseline_drift_uv": 12000.0,
                "max_baseline_drift_uv": 15000.0,
                "filter_config": {"bandpass_hz": [0.5, 40.0], "notch_hz": 50},
                "branch_results": res["branch_results"],
                "features": res["features"],
                "summary_text": res["summary_text"],
            },
            patient_code="PT-SAT",
            patient_name="Saturation Test",
            h_eog_denoised=[],
            v_eog_denoised=[],
        )
        assert pdf_bytes.startswith(b"%PDF")
    finally:
        get_settings.cache_clear()


def test_phase2a_manifest_recalibrated_sensitivity_and_specificity() -> None:
    manifest_path = REPO_ROOT / "artifacts" / "models" / "manifest.json"
    if not manifest_path.is_file():
        pytest.skip("Local artifacts/models/manifest.json not present.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    branches = manifest["branches"]
    for code in ("PD", "AD", "ALS", "MS"):
        entry = branches[code]
        subj = entry["cv_metrics_subject"]
        cal_m = entry["calibration_metrics_oof"]
        thr = entry["thresholds"]
        assert entry["calibrator"]["method"] == "platt_prior_adjusted"
        assert thr["search_range"] == [0.05, 0.9]
        assert subj["oof_sensitivity"] > 0.40, f"{code} sensitivity too low: {subj}"
        assert subj["oof_specificity"] >= 0.85, f"{code} specificity too low: {subj}"
        assert cal_m["balanced_ece"] < 0.08, f"{code} balanced ECE too high: {cal_m}"
        assert 0.05 <= thr["initial"] <= thr["confirm"] <= thr["high"] < 1.0
    assert branches["ALS"]["validation_status"] == "experimental_low_sample"
    assert branches["MS"]["validation_status"] == "synthetic_biomarker_baseline"


def test_phase2a_recalibrated_live_sub002_and_9cbf_check(monkeypatch: pytest.MonkeyPatch) -> None:
    manifest_path = REPO_ROOT / "artifacts" / "models" / "manifest.json"
    sub002_csv = Path.home() / "Downloads" / "ds004584_sub-002_2ch.csv"
    if not manifest_path.is_file() or not sub002_csv.is_file():
        pytest.skip("Local manifest.json or ds004584_sub-002_2ch.csv not present.")

    from app.services.eog_file_loader import parse_uploaded_eog_file
    from app.services.ml_service import ml_service

    monkeypatch.setenv("MODEL_WEIGHTS_DIR", str(manifest_path.parent))
    monkeypatch.setenv("EOG_NOTCH_HZ", "50")
    get_settings.cache_clear()
    ml_service.reload()
    try:
        parsed = parse_uploaded_eog_file(
            sub002_csv.read_bytes(), sub002_csv.name, sample_rate_override=250.0, unit="uv"
        )
        res = _compute_full_session_analysis(
            wf_epochs=[(parsed.h_eog_uv, parsed.v_eog_uv, 250)],
            lead_off_ok=True,
            sample_rate_sps=250,
            duration_seconds=len(parsed.h_eog_uv) / 250.0,
        )
        assert res["overall_outcome"] == "routine"
        assert res["branch_results"]["AD"]["decision"] == "routine"
        assert res["branch_results"]["ALS"]["decision"] == "routine"
        assert res["branch_results"]["MS"]["decision"] == "routine"
    finally:
        get_settings.cache_clear()
        ml_service.reload()
