"""Tests for Stage 2 offline DC-step/mains prefilter fix and /sessions/upload-analyze."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from app.core.config import Settings, get_settings
from app.db.session import db_manager
from app.main import fastapi_app
from app.ml.signal_filter import CausalEogPrefilter


def _blink_signal_2ch(
    *,
    duration_sec: float = 12.0,
    sps: int = 250,
    dc_h: float = -923.0,
    dc_v: float = 6024.0,
    mains_uv: float = 0.0,
    mains_hz: float = 50.08,
) -> np.ndarray:
    n = int(round(duration_sec * sps))
    t = np.arange(n, dtype=np.float64) / float(sps)
    h = np.full(n, dc_h, dtype=np.float64)
    v = np.full(n, dc_v, dtype=np.float64)
    for center in (2.0, 5.5, 8.5):
        if center < duration_sec - 0.5:
            v += 380.0 * np.exp(-0.5 * ((t - center) / 0.08) ** 2)
    h += 120.0 * np.sin(2.0 * np.pi * 0.8 * t)
    if mains_uv > 0.0:
        h += 0.25 * mains_uv * np.sin(2.0 * np.pi * mains_hz * t + 0.3)
        v += mains_uv * np.sin(2.0 * np.pi * mains_hz * t - 1.5)
    return np.vstack((h, v))


def test_offline_prefilter_eliminates_dc_step_ringing_and_suppresses_mains() -> None:
    pf = CausalEogPrefilter(sample_rate_sps=250, notch_hz=50)

    # Case 1: +6,024 uV DC offset (CH2) and -923 uV (CH1) + real blink pulses.
    sig = _blink_signal_2ch(duration_sec=12.0, sps=250, dc_h=-923.0, dc_v=6024.0, mains_uv=0.0)
    out = pf.apply_offline(sig)
    assert out.shape == sig.shape
    assert np.all(np.isfinite(out))
    # Startup window (t=0..3s) must stay clean (< 500 uV; no +6000 uV DC-step ringing).
    assert float(np.max(np.abs(out[1, : 250 * 3]))) < 500.0
    # Blink pulse at t=5.5s must remain clearly preserved (> 150 uV).
    assert float(np.max(out[1, 250 * 5 : 250 * 6])) > 150.0

    # Case 2: Heavy 6,000 uV amplitude (12 mV pp) 50.08 Hz mains + +6,024 uV DC.
    sig_m = _blink_signal_2ch(duration_sec=15.0, sps=250, dc_h=-923.0, dc_v=6024.0, mains_uv=6000.0)
    out_m = pf.apply_offline(sig_m)
    assert np.all(np.isfinite(out_m))
    # Initial edge transient (t=0..0.5s) stays well below the old +6,464 uV ringing.
    assert float(np.max(np.abs(out_m[1, :125]))) < 1100.0
    # t=0.5..2.5s settled cleanly well below 300 uV.
    assert float(np.max(np.abs(out_m[1, 125:625]))) < 300.0
    # Deep > 45 dB attenuation of 50.08 Hz mains in steady tail.
    raw_ac = sig_m[1, 1250:] - np.median(sig_m[1, 1250:])
    sp_raw = np.abs(np.fft.rfft(raw_ac * np.hanning(len(raw_ac))))
    sp_out = np.abs(np.fft.rfft(out_m[1, 1250:] * np.hanning(len(out_m[1, 1250:]))))
    freqs = np.fft.rfftfreq(len(raw_ac), d=1.0 / 250.0)
    band50 = (freqs >= 49.0) & (freqs <= 51.0)
    atten_db = 20.0 * np.log10((float(sp_out[band50].max()) + 1e-12) / float(sp_raw[band50].max()))
    assert atten_db < -45.0

    # Case 3: Short 64-sample signal works without padding or shape errors.
    short_sig = sig[:, :64]
    short_out = pf.apply_offline(short_sig)
    assert short_out.shape == short_sig.shape
    assert np.all(np.isfinite(short_out))


def test_offline_prefilter_period_aligned_prefix_eliminates_mains_phase_ringing() -> None:
    """2500 uV 50.1 Hz and 60.1 Hz sines at worst-case phases must stay < 50 uV in first 0.5 s."""
    sps = 250
    t = np.arange(sps * 10, dtype=np.float64) / float(sps)
    for notch_hz, mains_hz in ((50, 50.1), (60, 60.1)):
        pf = CausalEogPrefilter(sample_rate_sps=sps, notch_hz=notch_hz)
        for phi in (0.0, np.pi / 4.0, np.pi / 2.0, np.pi):
            wave = 2500.0 * np.sin(2.0 * np.pi * mains_hz * t + phi)
            out = pf.apply_offline(np.vstack((wave, wave)))
            assert np.all(np.isfinite(out))
            assert float(np.max(np.abs(out[:, :125]))) < 50.0


def test_upload_analyze_npz_csv_validation_and_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "upload_test.db"
    url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("ALLOW_SQLITE_FALLBACK", "false")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    get_settings.cache_clear()

    async def _run() -> None:
        settings = Settings(
            database_url=url,
            allow_sqlite_fallback=False,
            environment="test",
            model_device="cpu",
        )
        await db_manager.init(settings=settings, override_url=url)
        try:
            transport = httpx.ASGITransport(app=fastapi_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                pt = (
                    await ac.post(
                        "/api/v1/patients",
                        json={"external_code": "PT-UP-01", "display_name": "Upload Subject"},
                    )
                ).json()

                sig = _blink_signal_2ch(duration_sec=4.0, sps=250, dc_h=-923.0, dc_v=6024.0)

                # 1. App-exported .npz archive (2, 1000) float32 + metadata_json.
                npz_buf = io.BytesIO()
                np.savez_compressed(
                    npz_buf,
                    signal=sig.astype(np.float32),
                    sample_rate_sps=np.int32(250),
                    metadata_json=np.array(
                        json.dumps({"sample_rate_sps": 250, "channels": ["H-EOG", "V-EOG"]})
                    ),
                )
                r_npz = await ac.post(
                    "/api/v1/sessions/upload-analyze",
                    data={"patient_id": pt["id"], "unit": "uv"},
                    files={"file": ("eog_export.npz", npz_buf.getvalue(), "application/octet-stream")},
                )
                assert r_npz.status_code == 200
                rep_npz = r_npz.json()
                assert rep_npz["epoch_count"] == 4
                assert rep_npz["features"]["total_samples"] == 1000
                assert set(rep_npz["branch_results"].keys()) == {"PD", "AD", "MS", "ALS"}
                # PDF download works identically to recorded sessions.
                pdf_r = await ac.get(f"/api/v1/reports/{rep_npz['id']}/pdf")
                assert pdf_r.status_code == 200 and pdf_r.content.startswith(b"%PDF-")

                # 2. CSV with comments, header, sample_index, timestamp_ms.
                csv_hdr = io.StringIO()
                csv_hdr.write("# sample_rate_sps=250\n")
                csv_hdr.write("sample_index,timestamp_ms,h_eog_uv,v_eog_uv\n")
                for i in range(sig.shape[1]):
                    csv_hdr.write(f"{i},{i * 4.0:.3f},{sig[0, i]:.4f},{sig[1, i]:.4f}\n")
                r_csv_hdr = await ac.post(
                    "/api/v1/sessions/upload-analyze",
                    data={"patient_id": pt["id"], "unit": "uv"},
                    files={"file": ("recording.csv", csv_hdr.getvalue().encode("utf-8"), "text/csv")},
                )
                assert r_csv_hdr.status_code == 200
                assert r_csv_hdr.json()["epoch_count"] == 4

                # 3. Raw headerless 2-column CSV in mV at 500 Hz -> resampled to 250 SPS & scaled ×1000.
                sig_500_mv = _blink_signal_2ch(duration_sec=2.0, sps=500, dc_h=0.0, dc_v=0.0) / 1000.0
                csv_raw = "\n".join(
                    f"{sig_500_mv[0, i]:.6f},{sig_500_mv[1, i]:.6f}"
                    for i in range(sig_500_mv.shape[1])
                )
                r_csv_raw = await ac.post(
                    "/api/v1/sessions/upload-analyze",
                    data={"patient_id": pt["id"], "sample_rate_sps": "500", "unit": "mv"},
                    files={"file": ("raw_500hz_mv.csv", csv_raw.encode("utf-8"), "text/csv")},
                )
                assert r_csv_raw.status_code == 200
                rep_raw = r_csv_raw.json()
                assert rep_raw["sample_rate_sps"] == 250
                assert rep_raw["epoch_count"] == 2
                assert rep_raw["features"]["total_samples"] == 500

                # 4. Validation rejections (unsupported ext, empty, 3-ch ambiguous CSV, NaN NPY, bad EDF).
                bad_ext = await ac.post(
                    "/api/v1/sessions/upload-analyze",
                    data={"patient_id": pt["id"]},
                    files={"file": ("bad.bin", b"1234", "application/octet-stream")},
                )
                assert bad_ext.status_code == 422

                bad_empty = await ac.post(
                    "/api/v1/sessions/upload-analyze",
                    data={"patient_id": pt["id"]},
                    files={"file": ("empty.csv", b"", "text/csv")},
                )
                assert bad_empty.status_code == 400

                bad_3ch = await ac.post(
                    "/api/v1/sessions/upload-analyze",
                    data={"patient_id": pt["id"]},
                    files={"file": ("three.csv", b"1,2,3\n1,2,3\n" * 40, "text/csv")},
                )
                assert bad_3ch.status_code == 422

                nan_buf = io.BytesIO()
                nan_arr = np.zeros((2, 250), dtype=np.float32)
                nan_arr[0, 10] = np.nan
                np.save(nan_buf, nan_arr)
                bad_nan = await ac.post(
                    "/api/v1/sessions/upload-analyze",
                    data={"patient_id": pt["id"]},
                    files={"file": ("nan.npy", nan_buf.getvalue(), "application/octet-stream")},
                )
                assert bad_nan.status_code == 422

                bad_edf = await ac.post(
                    "/api/v1/sessions/upload-analyze",
                    data={"patient_id": pt["id"]},
                    files={"file": ("broken.edf", b"not-an-edf", "application/octet-stream")},
                )
                assert bad_edf.status_code == 422

                # Total persisted reports == 3 (only the 3 valid uploads).
                assert len((await ac.get("/api/v1/reports")).json()) == 3
        finally:
            await db_manager.close()
            get_settings.cache_clear()

    asyncio.run(_run())
