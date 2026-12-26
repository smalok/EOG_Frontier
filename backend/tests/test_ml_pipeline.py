"""Comprehensive unit tests for backend/app/ml/ and offline training/ scaffold."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.cv_split import stratified_subject_kfold  # noqa: E402
from training.dataset_adapters import DATASET_REGISTRY, resample_to_target_sps  # noqa: E402
from training.metrics import compute_binary_metrics, optimize_youden_j  # noqa: E402
from training.train_pipeline import main as train_cli_main  # noqa: E402

from app.ml import (  # noqa: E402
    ADS1299_FRAME_BYTES,
    DEFAULT_SAMPLE_RATE_SPS,
    DEFAULT_THRESHOLDS,
    DISEASES,
    AdaptiveAutoEncoder,
    ADS1299FrameDecoder,
    BranchPrediction,
    EEGNetBiLSTMAttention,
    ParallelScreeningEnsemble,
    PlainLanguageChatbot,
    SignalQualityAuditor,
    SignalQualityReport,
    TwoStageDenoiser,
    TwoStageVerificationEngine,
    WaveletArtifactNet,
    compute_emg_fatigue_metrics,
    compute_saliency_focus_score,
    raw_to_microvolts,
    select_device,
    sign_extend_24bit,
)


def _build_ads1299_frame(
    loff_statp: int = 0,
    loff_statn: int = 0,
    gpio: int = 0,
    ch_values: list[int] | None = None,
) -> bytes:
    """Pack a synthetic 27-byte ADS1299 frame."""
    status = (0xC << 20) | ((loff_statp & 0xFF) << 12) | ((loff_statn & 0xFF) << 4) | (gpio & 0x0F)
    buf = bytearray([(status >> 16) & 0xFF, (status >> 8) & 0xFF, status & 0xFF])
    vals = ch_values if ch_values is not None else [0] * 8
    assert len(vals) == 8
    for val in vals:
        raw = val & 0xFFFFFF
        buf.extend([(raw >> 16) & 0xFF, (raw >> 8) & 0xFF, raw & 0xFF])
    return bytes(buf)


def _make_clean_eog(n_samples: int = 250, fs: int = 250) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / float(fs)
    h_eog = 120.0 * np.sin(2.0 * np.pi * 2.0 * t)
    v_eog = 80.0 * np.sin(2.0 * np.pi * 1.2 * t + 0.4)
    return np.vstack((h_eog, v_eog))


def _make_branch_pred(
    disease: str = "PD",
    prob: float = 0.72,
    focus: float = 0.45,
    weights: list[float] | None = None,
) -> BranchPrediction:
    thr = DEFAULT_THRESHOLDS[disease]
    w = weights if weights is not None else [0.02, 0.03, 0.50, 0.30, 0.10, 0.05]
    return BranchPrediction(
        disease=disease,
        model_version=f"{disease.lower()}-scaffold-v0.1",
        probability=prob,
        threshold_initial=thr.initial,
        threshold_high=thr.high,
        threshold_confirm=thr.confirm,
        saliency_weights=w,
        saliency_focus_score=focus,
        latency_ms=4.2,
        device="cpu",
        gate1_status="provisional_alert" if prob >= thr.initial else "routine",
        is_untrained_scaffold=True,
    )


def _make_quality_report(
    passed: bool = True,
    lead_off_ok: bool = True,
    stage2_artifact_flag: bool = False,
) -> SignalQualityReport:
    return SignalQualityReport(
        snr_db=18.5 if passed else 2.0,
        baseline_drift_uv=40.0 if passed else 800.0,
        impedance_ok=lead_off_ok and passed,
        lead_off_ok=lead_off_ok,
        stage2_artifact_flag=stage2_artifact_flag,
        passed=passed,
        reasons=[] if passed else ["Synthetic fault for test"],
    )


class TestADS1299Protocol:
    @pytest.mark.parametrize(
        ("b2", "b1", "b0", "expected"),
        [
            (0x00, 0x00, 0x00, 0),
            (0x00, 0x00, 0x01, 1),
            (0xFF, 0xFF, 0xFF, -1),
            (0x7F, 0xFF, 0xFF, 8_388_607),
            (0x80, 0x00, 0x00, -8_388_608),
            (0x80, 0x00, 0x01, -8_388_607),
            (0xFF, 0xFF, 0xFE, -2),
        ],
    )
    def test_sign_extend_24bit_edge_cases(self, b2: int, b1: int, b0: int, expected: int) -> None:
        assert sign_extend_24bit(b2, b1, b0) == expected

    def test_sign_extend_rejects_out_of_range_byte(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            sign_extend_24bit(256, 0, 0)

    def test_raw_to_microvolts_full_scale(self) -> None:
        uv_pos = raw_to_microvolts(8_388_607, vref=4.5, gain=12)
        assert uv_pos == pytest.approx(375_000.0, rel=1e-6)
        assert raw_to_microvolts(0, vref=4.5, gain=12) == 0.0
        assert raw_to_microvolts(-1000, vref=4.5, gain=12) < 0.0

    def test_decode_frame_and_hex_roundtrip(self) -> None:
        decoder = ADS1299FrameDecoder()
        raw = _build_ads1299_frame(
            loff_statp=0x00,
            loff_statn=0x00,
            gpio=0x05,
            ch_values=[1000, -2000, 10, 20, 30, 40, 50, 60],
        )
        assert len(raw) == ADS1299_FRAME_BYTES
        frame = decoder.decode_frame(raw)
        assert frame.lead_off_ok is True
        assert frame.affected_channels == []
        assert frame.gpio_bits == 0x05
        assert frame.channels_raw == [1000, -2000, 10, 20, 30, 40, 50, 60]
        assert frame.h_eog_uv == pytest.approx(frame.channels_uv[0])
        assert frame.v_eog_uv == pytest.approx(frame.channels_uv[1])
        assert frame.sample_rate_sps == DEFAULT_SAMPLE_RATE_SPS

        spaced_hex = " ".join(f"{b:02X}" for b in raw)
        frame_hex = decoder.decode_hex(spaced_hex)
        assert frame_hex == frame

    def test_decode_frame_lead_off_detection_active_channels_only(self) -> None:
        decoder = ADS1299FrameDecoder()
        # Fault on CH1 positive and CH2 negative.
        raw_fault = _build_ads1299_frame(loff_statp=0x01, loff_statn=0x02)
        frame_fault = decoder.decode_frame(raw_fault)
        assert frame_fault.lead_off_ok is False
        assert frame_fault.affected_channels == [1, 2]

        # Fault only on powered-down CH3 should not invalidate 2-channel EOG.
        raw_ch3 = _build_ads1299_frame(loff_statp=0x04, loff_statn=0x08)
        frame_ch3 = decoder.decode_frame(raw_ch3)
        assert frame_ch3.lead_off_ok is True
        assert frame_ch3.affected_channels == []

    def test_decode_frame_rejects_wrong_length(self) -> None:
        decoder = ADS1299FrameDecoder()
        with pytest.raises(ValueError, match="27-byte"):
            decoder.decode_frame(b"\x00" * 10)


class TestSignalQualityAndDenoising:
    def test_signal_quality_auditor_pass_and_fail_paths(self) -> None:
        auditor = SignalQualityAuditor(min_snr_db=6.0, max_drift_uv=500.0)
        clean = _make_clean_eog(250, 250)
        report_ok = auditor.audit(clean, sample_rate_sps=250, lead_off_ok=True)
        assert report_ok.passed is True
        assert report_ok.snr_db > 6.0
        assert report_ok.impedance_ok is True

        # Inject large linear drift.
        drift = np.linspace(-600.0, 600.0, 250)
        report_drift = auditor.audit(clean + drift, sample_rate_sps=250, lead_off_ok=True)
        assert report_drift.passed is False
        assert report_drift.impedance_ok is False

        # Lead-off fault.
        report_loff = auditor.audit(clean, sample_rate_sps=250, lead_off_ok=False)
        assert report_loff.passed is False
        assert report_loff.lead_off_ok is False

        # Stage 2 severe artifact flag.
        report_art = auditor.audit(
            clean, sample_rate_sps=250, lead_off_ok=True, stage2_artifact_flag=True
        )
        assert report_art.passed is False
        assert report_art.stage2_artifact_flag is True

        with pytest.raises(ValueError, match="shape"):
            auditor.audit(np.zeros((1, 250)))

    @pytest.mark.parametrize("length", [127, 250, 251, 300])
    def test_stage1_and_stage2_preserve_arbitrary_shapes(self, length: int) -> None:
        x = torch.randn(2, 2, length)
        ae = AdaptiveAutoEncoder(in_channels=2).eval()
        wnn = WaveletArtifactNet(in_channels=2, levels=3).eval()
        with torch.inference_mode():
            y1 = ae(x)
            y2, art = wnn(y1)
        assert y1.shape == (2, 2, length)
        assert y2.shape == (2, 2, length)
        assert art.shape == (2, 2, length)

    def test_two_stage_denoiser_outputs_and_artifact_flag(self) -> None:
        sig = _make_clean_eog(251, 250)
        denoiser = TwoStageDenoiser(device="cpu", artifact_threshold=0.65)
        result = denoiser.denoise(sig)
        assert result.stage1_out.shape == (2, 251)
        assert result.stage2_out.shape == (2, 251)
        assert np.allclose(result.rectified_out, np.abs(result.stage2_out))
        assert np.all(np.isfinite(result.stage2_out))
        assert 0.0 <= result.artifact_ratio <= 2.0

        # Very low threshold forces artifact flag on a noisy burst.
        rng = np.random.default_rng(7)
        burst = sig + 150.0 * rng.standard_normal(sig.shape)
        strict_denoiser = TwoStageDenoiser(device="cpu", artifact_threshold=0.001)
        flagged = strict_denoiser.denoise(burst)
        assert flagged.stage2_artifact_flag is True


class TestEmgFatigue:
    def test_spectral_shift_40hz_vs_10hz(self) -> None:
        fs = 250
        t = np.arange(500, dtype=np.float64) / float(fs)
        sig_40 = np.sin(2.0 * np.pi * 40.0 * t)
        sig_10 = np.sin(2.0 * np.pi * 10.0 * t)

        m40 = compute_emg_fatigue_metrics(sig_40, sample_rate_sps=fs)
        m10 = compute_emg_fatigue_metrics(sig_10, sample_rate_sps=fs)

        assert m40.mnf_hz > m10.mnf_hz + 20.0
        assert m40.mdf_hz > m10.mdf_hz + 20.0
        assert m10.fatigue_index > m40.fatigue_index
        assert m40.peak_psd_hz == pytest.approx(40.0, abs=2.5)
        assert m10.peak_psd_hz == pytest.approx(10.0, abs=2.5)
        assert m40.zero_crossings > m10.zero_crossings
        assert len(m40.rectified_samples) == 500
        assert all(v >= 0.0 for v in m40.rectified_samples)

    def test_zero_and_short_signal_no_nan(self) -> None:
        zero_metrics = compute_emg_fatigue_metrics(np.zeros(64), sample_rate_sps=250)
        assert zero_metrics.mav == 0.0
        assert zero_metrics.rms == 0.0
        assert zero_metrics.mnf_hz == 0.0
        assert zero_metrics.mdf_hz == 0.0

        short_metrics = compute_emg_fatigue_metrics(np.array([1.0, -1.0]), sample_rate_sps=250)
        assert short_metrics.zero_crossings == 1
        assert np.isfinite(short_metrics.fatigue_index)


class TestClassifierEnsembleVerificationChatbot:
    @pytest.mark.parametrize("shape", [(2, 2, 64), (2, 1, 2, 250)])
    def test_eegnet_bilstm_attention_output_and_simplex(self, shape: tuple[int, ...]) -> None:
        model = EEGNetBiLSTMAttention(channels=2).eval()
        x = torch.randn(*shape)
        with torch.inference_mode():
            logits, attn = model(x)
        assert logits.shape == (shape[0], 1)
        assert attn.ndim == 2 and attn.shape[0] == shape[0]
        row_sums = attn.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

    def test_select_device_and_focus_score(self) -> None:
        dev = select_device("cpu")
        assert dev.type == "cpu"
        uniform_focus = compute_saliency_focus_score(np.full(10, 0.1))
        peaked_focus = compute_saliency_focus_score(np.array([0.99] + [0.01 / 9] * 9))
        assert uniform_focus == pytest.approx(0.0, abs=1e-5)
        assert peaked_focus > 0.8

    def test_parallel_ensemble_four_branches(self) -> None:
        ensemble = ParallelScreeningEnsemble(device="cpu", seed=123)
        sig = _make_clean_eog(250, 250)
        pred = ensemble.predict(sig, sample_rate_sps=250)
        assert tuple(pred.branches.keys()) == DISEASES
        assert pred.is_untrained_scaffold is True
        for disease in DISEASES:
            bp = pred.branches[disease]
            assert bp.is_untrained_scaffold is True
            assert 0.0 <= bp.probability <= 1.0
            assert 0.0 <= bp.saliency_focus_score <= 1.0
            assert sum(bp.saliency_weights) == pytest.approx(1.0, abs=1e-3)

        single = ensemble.predict_disease("MS", sig)
        assert single.disease == "MS"
        assert single.probability == pytest.approx(pred.branches["MS"].probability, abs=1e-6)

    def test_verification_loop_all_outcomes(self) -> None:
        engine = TwoStageVerificationEngine(min_saliency_focus=0.05)
        q_ok = _make_quality_report(passed=True)
        q_bad = _make_quality_report(passed=False, lead_off_ok=False)
        q_art = _make_quality_report(passed=False, stage2_artifact_flag=True)

        # 1. Routine when below initial threshold.
        low_pred = _make_branch_pred("PD", prob=0.30)
        d_routine = engine.evaluate(low_pred, q_ok)
        assert d_routine.outcome == "routine"

        # 2. Single-pass NEVER confirms!
        high_pred = _make_branch_pred("PD", prob=0.78)
        d_single = engine.evaluate(high_pred, q_ok)
        assert d_single.gate1_status == "provisional_alert"
        assert d_single.outcome == "provisional_alert"
        assert d_single.outcome != "confirmed"

        # 3. Confirmed when all 3 Gate 2 audits pass.
        sub_ok = _make_branch_pred("PD", prob=0.71, focus=0.35)
        d_conf = engine.evaluate(high_pred, q_ok, sub_ok, q_ok)
        assert d_conf.outcome == "confirmed"
        assert d_conf.quality_audit_passed is True
        assert d_conf.temporal_consistency_passed is True
        assert d_conf.re_inference_passed is True
        assert d_conf.reprep_recommended is False

        # 4. Suppressed on quality/lead-off failure with re-prep recommendation.
        d_supp_loff = engine.evaluate(high_pred, q_ok, sub_ok, q_bad)
        assert d_supp_loff.outcome == "suppressed"
        assert d_supp_loff.reprep_recommended is True

        # 5. Suppressed on Stage 2 artifact failure.
        d_supp_art = engine.evaluate(high_pred, q_art, sub_ok, q_ok)
        assert d_supp_art.outcome == "suppressed"
        assert d_supp_art.reprep_recommended is True

        # 6. Downgraded when subsequent probability falls below confirm threshold.
        sub_low = _make_branch_pred("PD", prob=0.40, focus=0.35)
        d_down = engine.evaluate(high_pred, q_ok, sub_low, q_ok)
        assert d_down.outcome == "downgraded"
        assert d_down.re_inference_passed is False
        assert d_down.reprep_recommended is False

        # 7. Downgraded when saliency focus is flat.
        sub_flat = _make_branch_pred("PD", prob=0.75, focus=0.01)
        d_flat = engine.evaluate(high_pred, q_ok, sub_flat, q_ok)
        assert d_flat.outcome == "downgraded"
        assert d_flat.temporal_consistency_passed is False

    def test_chatbot_non_alarmist_grounding(self) -> None:
        engine = TwoStageVerificationEngine()
        bot = PlainLanguageChatbot()
        q_ok = _make_quality_report(passed=True)
        q_bad = _make_quality_report(passed=False, lead_off_ok=False)

        conf = engine.evaluate(
            _make_branch_pred("AD", prob=0.80), q_ok, _make_branch_pred("AD", prob=0.76), q_ok
        )
        g_conf = bot.explain(conf, patient_context="rural clinic visit")
        assert g_conf.grounded_in_confirmed_alert is True
        assert "not a medical diagnosis" in g_conf.disclaimer.lower()
        assert "iec 60601-1" in g_conf.disclaimer.lower()
        assert "healthcare professional" in g_conf.summary.lower()
        assert "attention" in g_conf.saliency_evidence.lower()

        supp = engine.evaluate(
            _make_branch_pred("AD", prob=0.80), q_ok, _make_branch_pred("AD", prob=0.76), q_bad
        )
        g_supp = bot.explain(supp)
        assert g_supp.grounded_in_confirmed_alert is False
        assert any("re-prepare" in step.lower() for step in g_supp.next_steps)


class TestTrainingScaffoldAndIsolation:
    def test_stratified_subject_kfold_zero_leakage(self) -> None:
        subject_ids: list[str] = []
        labels: list[int] = []
        for idx in range(10):
            for _ in range(4):
                subject_ids.append(f"NEG-{idx}")
                labels.append(0)
                subject_ids.append(f"POS-{idx}")
                labels.append(1)

        folds = stratified_subject_kfold(subject_ids, labels, n_splits=5, seed=42)
        assert len(folds) == 5
        seen_val: set[str] = set()
        for f in folds:
            assert f.train_subjects.isdisjoint(f.val_subjects)
            assert len(f.val_subjects) == 4
            assert seen_val.isdisjoint(f.val_subjects)
            seen_val |= set(f.val_subjects)
            assert len(set(f.train_indices.tolist()) & set(f.val_indices.tolist())) == 0
        assert len(seen_val) == 20

        with pytest.raises(ValueError, match="Conflicting labels"):
            stratified_subject_kfold(["S1", "S1", "S2", "S3"], [0, 1, 0, 1], n_splits=2)

    def test_metrics_and_youden_j(self) -> None:
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_prob = np.array([0.05, 0.12, 0.25, 0.30, 0.70, 0.80, 0.88, 0.96])
        m = compute_binary_metrics(y_true, y_prob, threshold=0.5)
        assert m.auroc == pytest.approx(1.0)
        assert m.auprc == pytest.approx(1.0)
        assert m.sensitivity == pytest.approx(1.0)
        assert m.specificity == pytest.approx(1.0)
        assert m.f1 == pytest.approx(1.0)

        youden = optimize_youden_j(y_true, y_prob)
        assert youden.j_statistic == pytest.approx(1.0)
        assert 0.30 < youden.threshold <= 0.70

    def test_resample_500_to_250_and_registry(self) -> None:
        assert "ds004504" in DATASET_REGISTRY
        assert "ms_gap_transfer" in DATASET_REGISTRY
        t_500 = np.arange(1000, dtype=np.float64) / 500.0
        sig_500 = np.vstack((np.sin(2 * np.pi * 5 * t_500), np.cos(2 * np.pi * 3 * t_500)))
        sig_250 = resample_to_target_sps(sig_500, src_sps=500, target_sps=250)
        assert sig_250.shape == (2, 500)
        assert np.all(np.isfinite(sig_250))

    def test_train_pipeline_cli_dry_run(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = train_cli_main(["--disease", "ALS", "--folds", "5", "--dry-run"])
        assert exit_code == 0
        out = json.loads(capsys.readouterr().out)
        assert out["disease"] == "ALS"
        assert out["subject_overlap_total"] == 0

    def test_ml_package_strictly_isolated_from_training_and_raw_data(self) -> None:
        ml_dir = BACKEND_ROOT / "app" / "ml"
        py_files = sorted(ml_dir.glob("*.py"))
        assert len(py_files) >= 9

        for path in py_files:
            source = path.read_text(encoding="utf-8")
            assert "data/raw/" not in source, f"Raw data path leaked into {path.name}"
            assert "data/processed/" not in source, f"Processed data path leaked into {path.name}"

            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("training"), (
                            f"Forbidden import {alias.name!r} in {path.name}"
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not mod.startswith("training"), (
                        f"Forbidden from-import {mod!r} in {path.name}"
                    )
