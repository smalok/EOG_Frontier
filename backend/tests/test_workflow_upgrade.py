"""Tests for direct USB/Wi-Fi manager, full-session analysis, EOG features, and PDF export."""

from __future__ import annotations

import asyncio
import math
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from app.core.config import Settings, get_settings
from app.db.session import db_manager
from app.main import fastapi_app
from app.ml.eog_features import extract_eog_features
from app.realtime import socket_server, usb_acquisition
from app.realtime.usb_acquisition import acquisition_manager


def _eog_epoch_with_blink_and_saccade(epoch_idx: int) -> tuple[list[float], list[float]]:
    sps = 250
    h = np.zeros(sps, dtype=np.float64)
    v = np.zeros(sps, dtype=np.float64)
    t = np.arange(sps, dtype=np.float64) / float(sps)
    # Base gentle eye drift + horizontal saccade step (causes strong |dH/dt| peak)
    h[:] = 10.0 * np.sin(2.0 * math.pi * 1.0 * t)
    sacc_center = 120
    h[sacc_center:] += 220.0 * (1.0 / (1.0 + np.exp(-(np.arange(sps - sacc_center) - 3) / 1.5)))
    # Vertical blink pulse (~280 uV, ~160 ms width) on V-EOG
    blink = 280.0 * np.exp(-0.5 * ((t - 0.5) / 0.045) ** 2)
    v[:] = blink + 8.0 * np.cos(2.0 * math.pi * 2.0 * t + epoch_idx)
    return h.tolist(), v.tolist()


def test_usb_safe_open_mode_switch_and_wifi_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[Any, ...]] = []

    class FakePort:
        device = "COM8"
        description = "Silicon Labs CP210x USB to UART Bridge (COM8)"
        hwid = "USB VID:PID=10C4:EA60"
        manufacturer = "Silicon Laboratories"
        vid = 0x10C4

    class FakeSerial:
        def __init__(self, port: str | None = None) -> None:
            events.append(("init", port))
            self.port = port
            self.baudrate = 0
            self.timeout = 0.0
            self.rtscts = True
            self.dsrdtr = True
            self._dtr = True
            self._rts = True

        @property
        def dtr(self) -> bool:
            return self._dtr

        @dtr.setter
        def dtr(self, val: bool) -> None:
            self._dtr = val
            events.append(("dtr", val))

        @property
        def rts(self) -> bool:
            return self._rts

        @rts.setter
        def rts(self, val: bool) -> None:
            self._rts = val
            events.append(("rts", val))

        def open(self) -> None:
            events.append(("open", self.port, self.baudrate, self.rtscts, self.dsrdtr, self._dtr, self._rts))

        def readline(self) -> bytes:
            return b""

        def __enter__(self) -> FakeSerial:
            return self

        def __exit__(self, *_a: Any) -> None:
            events.append(("close",))

    monkeypatch.setattr(usb_acquisition.serial.tools.list_ports, "comports", lambda: [FakePort()])
    monkeypatch.setattr(usb_acquisition.serial, "Serial", FakeSerial)

    async def _noop_emit(_event: str, _data: dict[str, Any], **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(socket_server.sio, "emit", _noop_emit)
    acquisition_manager.reset_state()

    async def _run() -> None:
        try:
            transport = httpx.ASGITransport(app=fastapi_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                ports_resp = await ac.get("/api/v1/acquisition/usb/ports")
                assert ports_resp.status_code == 200
                ports = ports_resp.json()["ports"]
                assert len(ports) == 1
                assert ports[0]["device"] == "COM8"
                assert ports[0]["is_likely_esp32"] is True

                conn_resp = await ac.post(
                    "/api/v1/acquisition/usb/connect",
                    json={"port": "COM8", "baud": 115200, "session_id": "live-eog-01"},
                )
                assert conn_resp.status_code == 200
                assert conn_resp.json()["usb"]["connected"] is True
                assert conn_resp.json()["transport_state"] == "usb"
                assert events[0] == ("init", None)
                assert events[1] == ("dtr", False) and events[2] == ("rts", False)
                assert events[3] == ("open", "COM8", 115200, False, False, False, False)
                assert events[4] == ("dtr", False) and events[5] == ("rts", False)

                # Switching to mode2_wifi automatically disconnects USB.
                mode_resp = await ac.post(
                    "/api/v1/acquisition/mode",
                    json={"mode": "mode2_wifi"},
                )
                assert mode_resp.status_code == 200
                assert mode_resp.json()["active_mode"] == "mode2_wifi"
                assert mode_resp.json()["usb"]["connected"] is False
                assert "primary_ws_url" in mode_resp.json()["wifi"]

                # USB connect is rejected while in mode2_wifi mode.
                blocked = await ac.post(
                    "/api/v1/acquisition/usb/connect",
                    json={"port": "COM8"},
                )
                assert blocked.status_code == 409

                # USB-tagged Socket.IO frame is rejected in mode2_wifi mode.
                emitted: list[str] = []

                async def _track_emit(ev: str, _data: dict[str, Any], **_kw: Any) -> None:
                    emitted.append(ev)

                monkeypatch.setattr(socket_server.sio, "emit", _track_emit)
                await socket_server.eog_epoch(
                    "usb-bridge-sid",
                    {
                        "session_id": "live-eog-01",
                        "source": "usb",
                        "sample_rate_sps": 250,
                        "h_eog_uv": [0.0] * 250,
                        "v_eog_uv": [0.0] * 250,
                    },
                )
                assert "raw_chunk" not in emitted
        finally:
            await acquisition_manager.shutdown()
            acquisition_manager.reset_state()

    asyncio.run(_run())


def test_eog_features_detects_blinks_and_saccades_and_handles_flat() -> None:
    h_chunks: list[list[float]] = []
    v_chunks: list[list[float]] = []
    for idx in range(4):
        hr, vr = _eog_epoch_with_blink_and_saccade(idx)
        h_chunks.append(hr)
        v_chunks.append(vr)
    feat = extract_eog_features(
        h_eog_uv=np.concatenate(h_chunks),
        v_eog_uv=np.concatenate(v_chunks),
        sample_rate_sps=250,
        mean_snr_db=16.5,
        mean_baseline_drift_uv=12.0,
        valid_epoch_pct=100.0,
    )
    assert feat.total_samples == 1000
    assert feat.blink_count >= 2
    assert feat.blink_rate_per_min > 0.0
    assert feat.saccade_count >= 2
    assert feat.saccade_mean_peak_velocity_uv_s > 200.0
    assert feat.h_eog_pp_uv > 150.0
    assert feat.v_eog_pp_uv > 200.0

    flat = extract_eog_features(
        h_eog_uv=np.zeros(250),
        v_eog_uv=np.zeros(250),
        sample_rate_sps=250,
        mean_snr_db=0.0,
        mean_baseline_drift_uv=0.0,
        valid_epoch_pct=0.0,
    )
    assert flat.blink_count == 0
    assert flat.saccade_count == 0


def test_full_session_analysis_single_report_pdf_and_cascade_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "full_report.db"
    url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("ALLOW_SQLITE_FALLBACK", "false")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    get_settings.cache_clear()

    async def _noop_emit(_event: str, _data: dict[str, Any], **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(socket_server.sio, "emit", _noop_emit)
    acquisition_manager.reset_state()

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
                        json={"external_code": "PT-FULL-01", "display_name": "Full Analysis Subject"},
                    )
                ).json()

                # Invalid recording duration rejected with 422.
                bad_dur = await ac.post(
                    "/api/v1/acquisition/recording/start",
                    json={"patient_id": pt["id"], "duration_sec": 45, "mode": "mode2_wifi"},
                )
                assert bad_dur.status_code == 422

                start = await ac.post(
                    "/api/v1/acquisition/recording/start",
                    json={"patient_id": pt["id"], "duration_sec": 30, "mode": "mode2_wifi"},
                )
                assert start.status_code == 200
                sid = start.json()["session_id"]

                for idx in range(3):
                    hr, vr = _eog_epoch_with_blink_and_saccade(idx)
                    await socket_server.eog_epoch(
                        "wifi-dev-full",
                        {
                            "session_id": "live-eog-01",
                            "timestamp_ms": 1000 + idx * 1000,
                            "sample_rate_sps": 250,
                            "h_eog_uv": hr,
                            "v_eog_uv": vr,
                            "lead_off_ok": True,
                            "simulated": False,
                        },
                    )
                await socket_server.flush_pending_persistence()
                await ac.post("/api/v1/acquisition/recording/stop")

                # Run full-session analysis TWICE -> must still produce exactly 1 upserted report.
                r1 = await ac.post(f"/api/v1/sessions/{sid}/analyze-full")
                assert r1.status_code == 200
                r2 = await ac.post(f"/api/v1/sessions/{sid}/analyze-full")
                assert r2.status_code == 200
                rep = r2.json()
                assert rep["id"] == r1.json()["id"]
                assert rep["epoch_count"] == 3
                assert set(rep["branch_results"].keys()) == {"PD", "AD", "MS", "ALS"}
                assert rep["features"]["total_samples"] == 750
                assert "confidence_score" in rep["branch_results"]["PD"]

                reports_list = (await ac.get("/api/v1/reports")).json()
                assert len(reports_list) == 1
                assert (await ac.get("/api/v1/alerts")).json() == []

                # Clinician review saves notes + outcome.
                rev = await ac.post(
                    f"/api/v1/reports/{rep['id']}/review",
                    json={
                        "clinician_outcome": "reviewed_routine",
                        "reviewed_by": "dr.rao",
                        "clinician_notes": "Clean blink and saccade trace.",
                    },
                )
                assert rev.status_code == 200
                assert rev.json()["clinician_outcome"] == "reviewed_routine"
                assert rev.json()["clinician_notes"] == "Clean blink and saccade trace."

                # PDF download returns valid %PDF- bytes.
                pdf_resp = await ac.get(f"/api/v1/reports/{rep['id']}/pdf")
                assert pdf_resp.status_code == 200
                assert pdf_resp.headers["content-type"] == "application/pdf"
                assert f'eog_report_{sid}.pdf' in pdf_resp.headers.get("content-disposition", "")
                assert pdf_resp.content.startswith(b"%PDF-")
                assert len(pdf_resp.content) > 5000

                # Hard delete patient leaves zero orphaned session_reports rows.
                del_resp = await ac.delete(f"/api/v1/patients/{pt['id']}")
                assert del_resp.status_code == 200
                assert del_resp.json()["deleted_counts"]["session_reports"] == 1
                with sqlite3.connect(db_file) as conn:
                    assert conn.execute("SELECT COUNT(*) FROM session_reports").fetchone()[0] == 0
                    assert conn.execute("SELECT COUNT(*) FROM biopotential_epochs").fetchone()[0] == 0
        finally:
            await acquisition_manager.shutdown()
            acquisition_manager.reset_state()
            await db_manager.close()
            get_settings.cache_clear()

    asyncio.run(_run())


def test_usb_direct_pipeline_preview_and_recording_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real DATA: serial lines -> usb_acquisition -> socket_server -> DB -> analyze-full."""
    db_file = tmp_path / "usb_e2e.db"
    url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("ALLOW_SQLITE_FALLBACK", "false")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    get_settings.cache_clear()

    scale = (12.0 * 8388607.0) / (4.5 * 1_000_000.0)
    h_ep, v_ep = _eog_epoch_with_blink_and_saccade(0)

    def _epoch_lines(start_idx: int) -> list[bytes]:
        return [
            f"DATA:{(start_idx + i) * 4},1,{int(round(h_ep[i] * scale))},{int(round(v_ep[i] * scale))},0,0,0,0,0,0\n".encode()
            for i in range(250)
        ]

    # Queue holds 2 epochs for preview, then script pushes 2 more epochs during recording.
    import collections
    import time as real_time

    line_queue: collections.deque[bytes] = collections.deque(_epoch_lines(0) + _epoch_lines(250))

    class QueuedFakeSerial:
        def __init__(self, port: str | None = None) -> None:
            self.port = port
            self.baudrate = 0
            self.timeout = 0.0
            self.rtscts = False
            self.dsrdtr = False
            self.dtr = False
            self.rts = False

        def open(self) -> None:
            return None

        def readline(self) -> bytes:
            if line_queue:
                return line_queue.popleft()
            real_time.sleep(0.02)
            return b""

        def __enter__(self) -> QueuedFakeSerial:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    emitted: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    async def _capture_emit(event: str, data: dict[str, Any], **kwargs: Any) -> None:
        emitted.append((event, data, kwargs))

    monkeypatch.setattr(usb_acquisition.serial, "Serial", QueuedFakeSerial)
    monkeypatch.setattr(socket_server.sio, "emit", _capture_emit)
    acquisition_manager.reset_state()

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
                # 1. Standby by default after USB connect: drains stale lines with ZERO emissions.
                conn_resp = await ac.post(
                    "/api/v1/acquisition/usb/connect",
                    json={"port": "COM8", "baud": 115200, "session_id": "live-eog-01"},
                )
                assert conn_resp.status_code == 200
                conn_data = conn_resp.json()
                assert conn_data["preview_enabled"] is False
                assert conn_data["stream_active"] is False
                assert conn_data["usb"]["consumer_stalled"] is False
                await asyncio.sleep(0.35)
                assert [e for e in emitted if e[0] == "raw_chunk"] == []
                st_idle = (await ac.get("/api/v1/acquisition/status")).json()
                assert st_idle["usb"]["chunks_emitted"] == 0
                assert st_idle["usb"]["samples_emitted"] == 0
                assert st_idle["usb"]["consumer_stalled"] is False

                # 2. Manual Preview ON streams fresh samples without DB writes.
                prev_on = await ac.post("/api/v1/acquisition/preview", json={"enabled": True})
                assert prev_on.status_code == 200
                assert prev_on.json()["preview_enabled"] is True
                assert prev_on.json()["stream_active"] is True
                line_queue.extend(_epoch_lines(0) + _epoch_lines(250))
                deadline = real_time.monotonic() + 8.0
                while real_time.monotonic() < deadline:
                    raw_events = [e for e in emitted if e[0] == "raw_chunk"]
                    streamed_n = sum(len(e[1]["h_eog_uv"]) for e in raw_events)
                    if streamed_n >= 500:
                        break
                    await asyncio.sleep(0.05)

                raw_preview = [e for e in emitted if e[0] == "raw_chunk"]
                assert sum(len(e[1]["h_eog_uv"]) for e in raw_preview) >= 500
                assert raw_preview[0][1]["source"] == "usb"
                assert raw_preview[0][2].get("room") == socket_server._clinician_session_room(
                    "live-eog-01"
                )
                # Zero DB writes during preview!
                assert (await ac.get("/api/v1/sessions")).json() == []
                assert (await ac.get("/api/v1/alerts")).json() == []
                assert (await ac.get("/api/v1/reports")).json() == []

                # Pause Preview returns cleanly to Standby (no emissions while idle).
                prev_off = await ac.post("/api/v1/acquisition/preview", json={"enabled": False})
                assert prev_off.status_code == 200
                assert prev_off.json()["preview_enabled"] is False
                assert prev_off.json()["stream_active"] is False
                emitted.clear()
                line_queue.extend(_epoch_lines(400)[:50])
                await asyncio.sleep(0.25)
                assert [e for e in emitted if e[0] == "raw_chunk"] == []

                # 3. Active timed recording auto-enables streaming, captures 500 fresh samples,
                #    and auto-returns to Standby on stop.
                pt = (
                    await ac.post(
                        "/api/v1/patients",
                        json={"external_code": "PT-USB-E2E", "display_name": "USB E2E Subject"},
                    )
                ).json()
                emitted.clear()
                start_resp = await ac.post(
                    "/api/v1/acquisition/recording/start",
                    json={"patient_id": pt["id"], "duration_sec": 30, "mode": "mode1_usb"},
                )
                assert start_resp.status_code == 200
                rec_sid = start_resp.json()["session_id"]
                assert acquisition_manager.is_streaming is True

                line_queue.extend(_epoch_lines(500) + _epoch_lines(750))
                deadline = real_time.monotonic() + 8.0
                while real_time.monotonic() < deadline:
                    if acquisition_manager.recorded_samples >= 500:
                        break
                    await asyncio.sleep(0.05)
                assert acquisition_manager.recorded_samples == 500

                # Live raw_chunk continues firing during active recording!
                rec_chunks = [e for e in emitted if e[0] == "raw_chunk"]
                assert any(
                    e[2].get("room") == socket_server._clinician_session_room("live-eog-01")
                    for e in rec_chunks
                )
                assert any(
                    e[2].get("room") == socket_server._clinician_session_room(rec_sid)
                    for e in rec_chunks
                )

                stop_resp = await ac.post("/api/v1/acquisition/recording/stop")
                assert stop_resp.status_code == 200
                assert stop_resp.json()["last_completed_samples"] == 500
                assert stop_resp.json()["last_completed_epochs"] == 2
                st_after_stop = (await ac.get("/api/v1/acquisition/status")).json()
                assert st_after_stop["preview_enabled"] is False
                assert st_after_stop["stream_active"] is False

                rec_resp = await ac.get(f"/api/v1/sessions/{rec_sid}/recording")
                assert rec_resp.status_code == 200
                rec_data = rec_resp.json()
                assert len(rec_data["epochs"]) == 1
                assert rec_data["epochs"][0]["is_raw_only"] is True
                assert len(rec_data["epochs"][0]["h_eog_raw"]) == 500
                assert rec_data["epochs"][0]["h_eog_denoised"] == []

                # Analyze full session -> continuous filter + internal 250-sample segmentation -> denoised overlay + 1 report!
                rep_resp = await ac.post(f"/api/v1/sessions/{rec_sid}/analyze-full")
                assert rep_resp.status_code == 200
                rep = rep_resp.json()
                assert rep["epoch_count"] == 2
                assert set(rep["branch_results"].keys()) == {"PD", "AD", "MS", "ALS"}
                assert len((await ac.get("/api/v1/reports")).json()) == 1
                assert (await ac.get("/api/v1/alerts")).json() == []
                assert acquisition_manager.usb_last_error is None

                rec_after = (await ac.get(f"/api/v1/sessions/{rec_sid}/recording")).json()
                assert rec_after["epochs"][0]["is_raw_only"] is False
                assert len(rec_after["epochs"][0]["h_eog_denoised"]) == 500

                # /sessions/{id} keeps effective epoch_count=2 and duration_seconds=2.0 after analyze-full!
                sess_after = (await ac.get(f"/api/v1/sessions/{rec_sid}")).json()
                assert sess_after["is_raw_only"] is False
                assert sess_after["epoch_count"] == 2
                assert sess_after["total_samples"] == 500
                assert sess_after["duration_seconds"] == pytest.approx(2.0, abs=0.01)
        finally:
            await acquisition_manager.shutdown()
            acquisition_manager.reset_state()
            await db_manager.close()
            get_settings.cache_clear()

    asyncio.run(_run())


def test_usb_consumer_timeout_recovers_and_surfaces_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hung epoch callback must time out, surface usb_last_error, and recover next batch."""
    import collections
    import time as real_time

    calls = 0

    async def _flaky_epoch_cb(_sid: str, _payload: dict[str, Any], _src: str) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(2.0)

    def _batch_chunks(start_idx: int) -> list[bytes]:
        raw = "".join(
            f"DATA:{(start_idx + i) * 4},1,1000,-1000,0,0,0,0,0,0\n" for i in range(250)
        ).encode()
        # Split across arbitrary boundaries to test buffered chunk assembly.
        return [raw[i : i + 137] for i in range(0, len(raw), 137)]

    chunk_q: collections.deque[bytes] = collections.deque()

    class ChunkedFakeSerial:
        def __init__(self, port: str | None = None) -> None:
            self.port = port
            self.baudrate = 0
            self.timeout = 0.0
            self.rtscts = False
            self.dsrdtr = False
            self.dtr = False
            self.rts = False

        @property
        def in_waiting(self) -> int:
            return len(chunk_q[0]) if chunk_q else 0

        def open(self) -> None:
            return None

        def read(self, size: int = 1) -> bytes:
            if not chunk_q:
                real_time.sleep(0.01)
                return b""
            head = chunk_q.popleft()
            if len(head) > size:
                chunk_q.appendleft(head[size:])
                return head[:size]
            return head

        def __enter__(self) -> ChunkedFakeSerial:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    emitted_statuses: list[dict[str, Any]] = []

    async def _capture_status(event: str, payload: dict[str, Any]) -> None:
        if event == "acquisition_status":
            emitted_statuses.append(payload)

    async def _noop_flush() -> None:
        return None

    monkeypatch.setattr(usb_acquisition.serial, "Serial", ChunkedFakeSerial)
    acquisition_manager.reset_state()
    acquisition_manager.epoch_cb_timeout_sec = 0.25
    acquisition_manager.bind_callbacks(
        on_epoch=_flaky_epoch_cb,
        on_status=_capture_status,
        on_flush=_noop_flush,
    )

    async def _run() -> None:
        try:
            await acquisition_manager.connect_usb(
                port="COM8", baud=115200, session_id="live-eog-01"
            )
            await acquisition_manager.set_preview_enabled(True)
            chunk_q.extend(_batch_chunks(0) + _batch_chunks(250))
            deadline = real_time.monotonic() + 4.0
            while real_time.monotonic() < deadline:
                if acquisition_manager.usb_samples_emitted >= 10 and calls >= 2:
                    break
                await asyncio.sleep(0.05)

            assert calls >= 2
            assert acquisition_manager.usb_samples_emitted >= 10
            assert acquisition_manager.usb_frames_parsed == 500
            assert any(
                "timed out" in str(st["usb"]["last_error"] or "")
                for st in emitted_statuses
            )
        finally:
            await acquisition_manager.shutdown()
            socket_server.bind_acquisition_callbacks()
            acquisition_manager.reset_state()

    asyncio.run(_run())


def test_usb_queue_full_and_loop_runtime_error_are_not_silent() -> None:
    """Preview queue overflow drops oldest display chunk cleanly; loop RuntimeError surfaces."""
    acquisition_manager.reset_state()

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[tuple[int, list[float], list[float], bool] | None] = asyncio.Queue(maxsize=1)
        q.put_nowait((1, [0.0] * 10, [0.0] * 10, True))
        acquisition_manager.usb_frames_parsed = 20
        acquisition_manager._enqueue_epoch_from_thread(loop, q, (2, [1.0] * 10, [1.0] * 10, True))
        await asyncio.sleep(0)
        assert acquisition_manager.usb_dropped_preview_chunks == 1
        # Newest chunk replaced the oldest display chunk cleanly.
        seq, _, _, _ = q.get_nowait()
        assert seq == 2

    asyncio.run(_run())

    # Simulate unexpected closed loop while stop_event is NOT set.
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    dummy_q: asyncio.Queue[tuple[int, list[float], list[float], bool] | None] = asyncio.Queue(maxsize=1)
    import threading

    acquisition_manager.usb_last_error = None
    acquisition_manager._enqueue_epoch_from_thread(
        closed_loop,
        dummy_q,
        (1, [1.0] * 10, [1.0] * 10, True),
        stop_event=threading.Event(),
    )
    assert acquisition_manager.usb_last_error is not None
    assert "Event loop handoff failed" in acquisition_manager.usb_last_error
    acquisition_manager.reset_state()


def test_zero_epoch_recording_is_marked_no_epochs_not_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completed timed recording with 0 saved epochs must NOT be marked valid."""
    db_file = tmp_path / "zero_ep.db"
    url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("ALLOW_SQLITE_FALLBACK", "false")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    get_settings.cache_clear()

    async def _noop_emit(_event: str, _data: dict[str, Any], **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(socket_server.sio, "emit", _noop_emit)
    acquisition_manager.reset_state()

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
                        json={"external_code": "PT-EMPTY-01", "display_name": "Empty Rec Subject"},
                    )
                ).json()
                start = await ac.post(
                    "/api/v1/acquisition/recording/start",
                    json={"patient_id": pt["id"], "duration_sec": 60, "mode": "mode1_usb"},
                )
                assert start.status_code == 200
                sid = start.json()["session_id"]
                stopped = await acquisition_manager.stop_recording(reason="completed")
                assert stopped["last_completed_epochs"] == 0
                assert stopped["last_completed_validity"] == "no_epochs"
                sess = (await ac.get(f"/api/v1/sessions/{sid}")).json()
                assert sess["validity_status"] == "no_epochs"
        finally:
            await acquisition_manager.shutdown()
            acquisition_manager.reset_state()
            await db_manager.close()
            get_settings.cache_clear()

    asyncio.run(_run())


def test_warmup_preroll_discards_exact_samples_preserves_fifo_and_saves_clean_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """warmup_sec=4 discards first 1,000 samples across mid-chunk boundary, saves exact 15,000."""
    import json

    db_file = tmp_path / "warmup_fifo.db"
    url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("ALLOW_SQLITE_FALLBACK", "false")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    get_settings.cache_clear()

    async def _noop_emit(_event: str, _data: dict[str, Any], **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(socket_server.sio, "emit", _noop_emit)
    acquisition_manager.reset_state()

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
                        json={"external_code": "PT-WARM-01", "display_name": "Warmup Subject"},
                    )
                ).json()

                start_resp = await ac.post(
                    "/api/v1/acquisition/recording/start",
                    json={
                        "patient_id": pt["id"],
                        "duration_sec": 60,
                        "mode": "mode2_wifi",
                        "warmup_sec": 4,
                    },
                )
                assert start_resp.status_code == 200
                rec_start = start_resp.json()
                rec_sid = rec_start["session_id"]
                assert rec_start["warmup_sec"] == 4
                assert rec_start["is_warming_up"] is True
                assert rec_start["warmup_remaining_sec"] == pytest.approx(4.0, abs=0.01)
                assert rec_start["elapsed_sec"] == 0.0
                assert rec_start["recorded_samples"] == 0
                assert rec_start["target_samples"] == 15000

                # Feed 995 samples (all discarded; 5 warm-up samples remain).
                acquisition_manager.append_recording_samples(
                    [float(-9999 - i) for i in range(995)],
                    [float(9999 + i) for i in range(995)],
                    False,
                    source="wifi",
                )
                mid_snap = acquisition_manager.recording_snapshot()
                assert mid_snap["is_warming_up"] is True
                assert mid_snap["recorded_samples"] == 0
                assert mid_snap["elapsed_sec"] == 0.0
                assert mid_snap["warmup_remaining_sec"] == pytest.approx(0.02, abs=0.01)

                # Feed straddling 12-sample chunk: indices 0..4 discarded, 5..11 kept in FIFO order!
                straddle_h = [-500.0, -501.0, -502.0, -503.0, -504.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
                straddle_v = [-v for v in straddle_h]
                taken = acquisition_manager.append_recording_samples(
                    straddle_h, straddle_v, True, source="wifi"
                )
                assert taken == 7
                after_warmup = acquisition_manager.recording_snapshot()
                assert after_warmup["is_warming_up"] is False
                assert after_warmup["warmup_remaining_sec"] == 0.0
                assert after_warmup["recorded_samples"] == 7

                # Fill exact remainder up to 15,000 (+ extra tail samples ignored).
                rem = 15000 - 7
                acquisition_manager.append_recording_samples(
                    [float(100 + i) for i in range(rem + 25)],
                    [float(-(100 + i)) for i in range(rem + 25)],
                    True,
                    source="wifi",
                )
                stopped = await acquisition_manager.stop_recording(reason="completed")
                assert stopped["last_completed_session_id"] == rec_sid
                assert stopped["last_completed_samples"] == 15000
                assert stopped["last_completed_epochs"] == 60
                assert stopped["last_completed_validity"] == "valid"

                # Verify exact decrypted samples in SQLite (zero warmup spikes, exact FIFO).
                con = sqlite3.connect(str(db_file))
                row = con.execute(
                    "SELECT raw_payload_ref, sample_count, impedance_ok FROM biopotential_epochs WHERE session_id = ?",
                    (rec_sid,),
                ).fetchone()
                con.close()
                assert row is not None
                assert row[1] == 15000
                assert row[2] == 1  # Warmup lead_off=False must NOT taint clean capture.
                assert not row[0].startswith("aes256gcm:v1:")
                decrypted = json.loads(row[0])
                assert len(decrypted["h_eog_raw"]) == 15000
                assert decrypted["h_eog_raw"][:7] == [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
                assert decrypted["h_eog_raw"][7] == 100.0
                assert decrypted["h_eog_raw"][-1] == float(100 + rem - 1)
                assert decrypted["v_eog_raw"][:7] == [-10.0, -11.0, -12.0, -13.0, -14.0, -15.0, -16.0]
        finally:
            await acquisition_manager.shutdown()
            acquisition_manager.reset_state()
            await db_manager.close()
            get_settings.cache_clear()

    asyncio.run(_run())


def test_warmup_cancel_deletes_empty_session_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling during warm-up (recorded_samples == 0) leaves zero empty session behind."""
    db_file = tmp_path / "warmup_cancel.db"
    url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("ALLOW_SQLITE_FALLBACK", "false")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("MODEL_DEVICE", "cpu")
    get_settings.cache_clear()

    async def _noop_emit(_event: str, _data: dict[str, Any], **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(socket_server.sio, "emit", _noop_emit)
    acquisition_manager.reset_state()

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
                        json={"external_code": "PT-CANCEL-01", "display_name": "Cancel Subject"},
                    )
                ).json()
                start_resp = await ac.post(
                    "/api/v1/acquisition/recording/start",
                    json={
                        "patient_id": pt["id"],
                        "duration_sec": 60,
                        "mode": "mode2_wifi",
                        "warmup_sec": 4,
                    },
                )
                assert start_resp.status_code == 200
                rec_sid = start_resp.json()["session_id"]

                # Feed only 200 warmup samples (< 1,000), then cancel via /recording/stop.
                acquisition_manager.append_recording_samples(
                    [5000.0] * 200, [-5000.0] * 200, True, source="wifi"
                )
                stop_resp = await ac.post("/api/v1/acquisition/recording/stop")
                assert stop_resp.status_code == 200
                stopped = stop_resp.json()
                assert stopped["is_recording"] is False
                assert stopped["last_completed_session_id"] is None
                assert stopped["last_completed_reason"] == "cancelled_warmup"
                assert stopped["last_completed_samples"] == 0

                # Confirm empty session row was deleted cleanly from SQLite.
                assert (await ac.get(f"/api/v1/sessions/{rec_sid}")).status_code == 404
                assert (await ac.get("/api/v1/sessions")).json() == []
        finally:
            await acquisition_manager.shutdown()
            acquisition_manager.reset_state()
            await db_manager.close()
            get_settings.cache_clear()

    asyncio.run(_run())
