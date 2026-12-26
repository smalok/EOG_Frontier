"""Tests for causal EOG pre-filter, MS biophysical synthesis, and provenance guards."""

from __future__ import annotations

import hashlib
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

from training.ms_synthesis import augment_healthy_epoch, synthesize_ms_epoch  # noqa: E402
from training.train_ms_baseline import load_real_healthy_pool  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.ml.classifier import EEGNetBiLSTMAttention  # noqa: E402
from app.ml.signal_filter import CausalEogPrefilter  # noqa: E402
from app.services.ml_service import MLRuntimeService  # noqa: E402


def _rms_db(after: np.ndarray, before: np.ndarray) -> float:
    return float(20.0 * np.log10((np.std(after) + 1e-12) / (np.std(before) + 1e-12)))


def test_causal_prefilter_bandpass_attenuation_and_stability() -> None:
    fs = 250
    t = np.arange(fs * 6, dtype=np.float64) / float(fs)
    pf = CausalEogPrefilter(sample_rate_sps=fs, notch_hz=50)

    # 0.1 Hz slow drift should be strongly attenuated (evaluate settled tail).
    drift = np.vstack((200.0 * np.sin(2 * np.pi * 0.1 * t), 200.0 * np.sin(2 * np.pi * 0.1 * t)))
    out_drift = pf.apply(drift)
    assert np.all(np.isfinite(out_drift))
    assert _rms_db(out_drift[:, fs * 3 :], drift[:, fs * 3 :]) < -18.0

    # 5 Hz physiological EOG passband should remain near unity gain.
    sig5 = np.vstack((100.0 * np.sin(2 * np.pi * 5.0 * t), 80.0 * np.sin(2 * np.pi * 5.0 * t)))
    out_5 = pf.apply(sig5)
    assert _rms_db(out_5[:, fs:], sig5[:, fs:]) > -1.0

    # 80 Hz high-frequency noise should be strongly attenuated.
    hf80 = np.vstack((100.0 * np.sin(2 * np.pi * 80.0 * t), 100.0 * np.sin(2 * np.pi * 80.0 * t)))
    out_80 = pf.apply(hf80)
    assert _rms_db(out_80[:, fs:], hf80[:, fs:]) < -18.0


@pytest.mark.parametrize(("notch_hz", "other_hz"), [(50, 60), (60, 50)])
def test_causal_prefilter_notch_50_and_60_hz(notch_hz: int, other_hz: int) -> None:
    fs = 250
    t = np.arange(fs * 4, dtype=np.float64) / float(fs)
    # Isolate notch selectivity with wide passband first, then verify combined bandpass+notch depth.
    pf_notch_only = CausalEogPrefilter(sample_rate_sps=fs, highcut_hz=120.0, notch_hz=notch_hz)
    pf_combined = CausalEogPrefilter(sample_rate_sps=fs, notch_hz=notch_hz)

    tone_target = np.vstack(
        (100.0 * np.sin(2 * np.pi * notch_hz * t), 100.0 * np.sin(2 * np.pi * notch_hz * t))
    )
    tone_other = np.vstack(
        (100.0 * np.sin(2 * np.pi * other_hz * t), 100.0 * np.sin(2 * np.pi * other_hz * t))
    )

    out_target = pf_notch_only.apply(tone_target)
    out_other = pf_notch_only.apply(tone_other)
    # Check settled tail (last 2 s) for steady-state selective notch depth.
    assert _rms_db(out_target[:, fs * 2 :], tone_target[:, fs * 2 :]) < -18.0
    assert _rms_db(out_other[:, fs * 2 :], tone_other[:, fs * 2 :]) > -2.0

    # Combined 0.5-40 Hz bandpass + notch must suppress mains even more deeply.
    out_comb = pf_combined.apply(tone_target)
    assert _rms_db(out_comb[:, fs * 2 :], tone_target[:, fs * 2 :]) < -30.0


def test_causal_prefilter_zero_lookahead_and_edge_safety() -> None:
    fs = 250
    rng = np.random.default_rng(7)
    sig_a = 500.0 + rng.normal(0.0, 40.0, size=(2, 250))
    sig_b = sig_a.copy()
    # Perturb ONLY future samples (t >= 125).
    sig_b[:, 125:] += 900.0

    pf = CausalEogPrefilter(sample_rate_sps=fs, notch_hz=50)
    out_a = pf.apply(sig_a)
    out_b = pf.apply(sig_b)
    assert np.all(np.isfinite(out_a))
    # First 125 outputs must be bit-for-bit identical (zero lookahead leakage).
    assert np.array_equal(out_a[:, :125], out_b[:, :125])

    # Streaming chunked execution matches whole-epoch causal execution.
    c1, zbp, zn = pf.apply_streaming(sig_a[:, :100])
    c2, _, _ = pf.apply_streaming(sig_a[:, 100:], zi_bp=zbp, zi_notch=zn)
    assert np.allclose(np.concatenate((c1, c2), axis=1), out_a, atol=1e-10)

    # Constant DC input must produce finite, non-exploding output with no NaN edges.
    dc = np.full((2, 250), 1200.0, dtype=np.float64)
    out_dc = pf.apply(dc)
    assert np.all(np.isfinite(out_dc))
    assert np.max(np.abs(out_dc)) < 1e-6

    with pytest.raises(ValueError, match="Unsupported notch_hz"):
        CausalEogPrefilter(sample_rate_sps=250, notch_hz=55)


def test_ms_biophysical_synthesis_and_healthy_pool_isolation(tmp_path: Path) -> None:
    fs = 250
    t = np.arange(fs, dtype=np.float64) / float(fs)
    healthy = np.vstack(
        (
            80.0 * np.sin(2 * np.pi * 0.8 * t),
            50.0 * np.sin(2 * np.pi * 0.7 * t),
        )
    )
    rng_h = np.random.default_rng(11)
    rng_m = np.random.default_rng(11)
    h_aug = augment_healthy_epoch(healthy, rng=rng_h, sps=fs, notch_hz=50.0)
    ms_ep = synthesize_ms_epoch(healthy, rng=rng_m, sps=fs, adduct_side=1, notch_hz=50.0)

    assert h_aug.shape == (2, 250) and h_aug.dtype == np.float32
    assert ms_ep.shape == (2, 250) and ms_ep.dtype == np.float32
    assert np.all(np.isfinite(h_aug)) and np.all(np.isfinite(ms_ep))

    # Measure 2-6 Hz spectral band energy across 20 epochs to verify nystagmus injection.
    freqs = np.fft.rfftfreq(fs, d=1.0 / fs)
    band = (freqs >= 2.0) & (freqs <= 6.0)
    h_pow: list[float] = []
    m_pow: list[float] = []
    rng_batch = np.random.default_rng(99)
    for _ in range(20):
        ha = augment_healthy_epoch(healthy, rng=rng_batch, sps=fs, notch_hz=50.0)
        ms = synthesize_ms_epoch(healthy, rng=rng_batch, sps=fs, adduct_side=1, notch_hz=50.0)
        h_pow.append(float(np.mean(np.abs(np.fft.rfft(ha[0]))[band] ** 2)))
        m_pow.append(float(np.mean(np.abs(np.fft.rfft(ms[0]))[band] ** 2)))
    assert np.mean(m_pow) > np.mean(h_pow) * 2.0

    # Verify load_real_healthy_pool strictly excludes y==1 and namespaces subject IDs.
    p_mix = tmp_path / "mix.npz"
    np.savez(
        p_mix,
        X=np.zeros((4, 2, 250), dtype=np.float32),
        y=np.array([0, 0, 1, 1], dtype=np.int64),
        subject_ids=np.array(["sub-1", "sub-1", "sub-2", "sub-2"]),
    )
    x_hc, sids, keys, counts = load_real_healthy_pool([("ds_test", p_mix, 10)])
    assert x_hc.shape == (2, 2, 250)
    assert set(sids.tolist()) == {"ds_test:sub-1"}
    assert keys == ["ds_test"]
    assert counts == {"ds_test": 1}


def test_ml_service_accepts_synthetic_biomarker_baseline_and_exposes_prefilter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights_dir = tmp_path / "ms_art"
    weights_dir.mkdir()
    model = EEGNetBiLSTMAttention(channels=2).eval()
    ms_pt = weights_dir / "ms_best.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "disease": "MS",
            "model_version": "ms-synth-baseline-v1.0",
            "validation_status": "synthetic_biomarker_baseline",
            "is_untrained_scaffold": False,
            "sample_rate_sps": 250,
        },
        ms_pt,
    )
    sha = hashlib.sha256(ms_pt.read_bytes()).hexdigest()
    (weights_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "branches": {
                    "MS": {
                        "file": "ms_best.pt",
                        "sha256": sha,
                        "model_version": "ms-synth-baseline-v1.0",
                        "validation_status": "synthetic_biomarker_baseline",
                        "sample_rate_sps": 250,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    monkeypatch.setenv("MODEL_WEIGHTS_DIR", str(weights_dir))
    monkeypatch.setenv("EOG_NOTCH_HZ", "60")
    monkeypatch.setenv("EOG_PREFILTER_ENABLED", "true")
    get_settings.cache_clear()
    try:
        svc = MLRuntimeService()
        snap = svc.status_snapshot()
        assert snap["branch_untrained_flags"]["MS"] is False
        assert snap["branch_validation_statuses"]["MS"] == "synthetic_biomarker_baseline"
        assert snap["has_non_clinical_baseline"] is True
        assert snap["prefilter_config"]["notch_hz"] == 60
        assert snap["prefilter_config"]["causal"] is True

        # End-to-end latency with causal pre-filter + ONNX Runtime stays comfortably < 50 ms.
        t = np.arange(250, dtype=np.float64) / 250.0
        h = (80.0 * np.sin(2 * np.pi * 2.0 * t)).tolist()
        v = (60.0 * np.sin(2 * np.pi * 1.2 * t)).tolist()
        bundle = svc.analyze_epoch(h_eog_uv=h, v_eog_uv=v, sample_rate_sps=250)
        assert bundle.ensemble.total_latency_ms < 50.0
        assert bundle.ensemble.branches["MS"].model_version == "ms-synth-baseline-v1.0"
        assert bundle.ensemble.branches["MS"].is_untrained_scaffold is False
    finally:
        get_settings.cache_clear()
