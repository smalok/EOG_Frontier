"""Tests for pure-raw live streaming, lossless contiguous recording, and zero alert spam."""

from __future__ import annotations

import asyncio
import io
import math
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from app.core.config import Settings, get_settings
from app.db.session import db_manager
from app.main import fastapi_app
from app.realtime import socket_server
from app.realtime.usb_acquisition import acquisition_manager


def _synthetic_eog(
    n: int = 250, freq_hz: float = 2.0, amp_uv: float = 120.0
) -> tuple[list[float], list[float]]:
    h_eog = [amp_uv * math.sin(2.0 * math.pi * freq_hz * i / 250.0) for i in range(n)]
    v_eog = [0.6 * amp_uv * math.cos(2.0 * math.pi * freq_hz * i / 250.0) for i in range(n)]
    return h_eog, v_eog


def test_preview_stream_emits_raw_chunk_with_zero_db_writes_or_alert_spam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "preview_only.db"
    url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("ALLOW_SQLITE_FALLBACK", "false")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    get_settings.cache_clear()

    emitted: list[tuple[str, dict[str, Any]]] = []

    async def _capture_emit(event: str, data: dict[str, Any], **_kwargs: Any) -> None:
        emitted.append((event, data))

    monkeypatch.setattr(socket_server.sio, "emit", _capture_emit)
    socket_server.reset_persistence_state()

    async def _run() -> None:
        settings = Settings(
            database_url=url,
            allow_sqlite_fallback=False,
            environment="test",
            model_device="cpu",
        )
        await db_manager.init(settings=settings, override_url=url)
        try:
            h_eog, v_eog = _synthetic_eog(n=10)
            # In Mode 1 USB, Wi-Fi sample chunks are ignored while device presence updates cleanly.
            await socket_server.raw_chunk(
                "sid-preview",
                {
                    "session_id": "live-eog-01",
                    "device_id": "esp32s3-ads1299-proto-01",
                    "ip": "10.240.10.142",
                    "rssi": -54,
                    "fw_mode": "unified",
                    "timestamp_ms": 800,
                    "sample_rate_sps": 250,
                    "seq": 0,
                    "h_eog_uv": h_eog,
                    "v_eog_uv": v_eog,
                    "lead_off_ok": True,
                    "simulated": False,
                },
            )
            assert [d for ev, d in emitted if ev == "raw_chunk"] == []
            assert acquisition_manager.status_snapshot()["wifi"]["connected"] is True

            # Switch to Mode 2 Wi-Fi: still Standby by default (zero raw_chunk emitted).
            await acquisition_manager.switch_mode("mode2_wifi")
            await socket_server.raw_chunk(
                "sid-preview",
                {
                    "session_id": "live-eog-01",
                    "timestamp_ms": 900,
                    "sample_rate_sps": 250,
                    "seq": 0,
                    "h_eog_uv": h_eog,
                    "v_eog_uv": v_eog,
                    "lead_off_ok": True,
                    "simulated": False,
                },
            )
            assert [d for ev, d in emitted if ev == "raw_chunk"] == []

            # Manual Preview ON emits raw_chunk without writing to the DB or firing alerts.
            await acquisition_manager.set_preview_enabled(True)
            await socket_server.raw_chunk(
                "sid-preview",
                {
                    "session_id": "live-eog-01",
                    "timestamp_ms": 1000,
                    "sample_rate_sps": 250,
                    "seq": 1,
                    "h_eog_uv": h_eog,
                    "v_eog_uv": v_eog,
                    "lead_off_ok": True,
                    "simulated": False,
                },
            )
            await socket_server.flush_pending_persistence()

            chunks = [data for ev, data in emitted if ev == "raw_chunk"]
            assert len(chunks) == 1
            assert len(chunks[0]["h_eog_uv"]) == 10
            assert not any(ev == "alert_event" for ev, _ in emitted)
            assert not any(ev == "screening_update" for ev, _ in emitted)

            transport = httpx.ASGITransport(app=fastapi_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                assert (await ac.get("/api/v1/patients")).json() == []
                assert (await ac.get("/api/v1/sessions")).json() == []
                assert (await ac.get("/api/v1/alerts")).json() == []
                assert (await ac.get("/api/v1/reports")).json() == []
        finally:
            await acquisition_manager.shutdown()
            socket_server.reset_persistence_state()
            await db_manager.close()
            get_settings.cache_clear()

    asyncio.run(_run())


def test_timed_recording_persists_contiguous_raw_blob_without_alert_spam_and_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "timed_rec.db"
    url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("ALLOW_SQLITE_FALLBACK", "false")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    get_settings.cache_clear()

    emitted: list[tuple[str, dict[str, Any]]] = []

    async def _capture_emit(event: str, data: dict[str, Any], **_kwargs: Any) -> None:
        emitted.append((event, data))

    monkeypatch.setattr(socket_server.sio, "emit", _capture_emit)
    socket_server.reset_persistence_state()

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
                        json={"external_code": "PT-REC-01", "display_name": "Timed Test Subject"},
                    )
                ).json()

                rec_resp = await ac.post(
                    "/api/v1/acquisition/recording/start",
                    json={"patient_id": pt["id"], "duration_sec": 30, "mode": "mode2_wifi"},
                )
                assert rec_resp.status_code == 200
                rec_sid = rec_resp.json()["session_id"]
                assert rec_resp.json()["is_recording"] is True

                h_eog, v_eog = _synthetic_eog()
                for idx in range(2):
                    await socket_server.eog_epoch(
                        "wifi-dev-1",
                        {
                            "session_id": "live-eog-01",
                            "timestamp_ms": 1000 + idx * 1000,
                            "sample_rate_sps": 250,
                            "h_eog_uv": h_eog,
                            "v_eog_uv": v_eog,
                            "lead_off_ok": True,
                            "simulated": False,
                        },
                    )
                # Simulated packet must never persist even while recording is active.
                await socket_server.eog_epoch(
                    "wifi-dev-sim",
                    {
                        "session_id": "live-eog-01",
                        "timestamp_ms": 3000,
                        "sample_rate_sps": 250,
                        "h_eog_uv": h_eog,
                        "v_eog_uv": v_eog,
                        "lead_off_ok": True,
                        "simulated": True,
                    },
                )
                await socket_server.flush_pending_persistence()

                stop_resp = await ac.post("/api/v1/acquisition/recording/stop")
                assert stop_resp.status_code == 200
                assert stop_resp.json()["is_recording"] is False
                assert stop_resp.json()["last_completed_session_id"] == rec_sid
                assert stop_resp.json()["last_completed_samples"] == 500
                assert stop_resp.json()["last_completed_epochs"] == 2

                sessions = (await ac.get("/api/v1/sessions")).json()
                rec_sess = next(s for s in sessions if s["id"] == rec_sid)
                assert rec_sess["epoch_count"] == 2
                assert rec_sess["total_samples"] == 500
                assert rec_sess["is_raw_only"] is True
                assert rec_sess["mean_snr_db"] is None
                assert rec_sess["has_exportable_waveform"] is True

                # Zero per-epoch alerts or reports generated during streaming!
                assert (await ac.get("/api/v1/alerts")).json() == []
                assert (await ac.get("/api/v1/reports")).json() == []
                assert not any(ev == "alert_event" for ev, _ in emitted)

                npz_resp = await ac.get(
                    f"/api/v1/sessions/{rec_sid}/export", params={"format": "npz"}
                )
                assert npz_resp.status_code == 200
                with np.load(io.BytesIO(npz_resp.content)) as archive:
                    assert archive["signal"].shape == (2, 500)
                    assert bool(archive["has_denoised"]) is False
                    assert int(archive["sample_rate_sps"]) == 250
        finally:
            await acquisition_manager.shutdown()
            socket_server.reset_persistence_state()
            await db_manager.close()
            get_settings.cache_clear()

    asyncio.run(_run())
