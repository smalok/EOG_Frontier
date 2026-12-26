"""Tests for UDP LAN auto-discovery responder and unified Mode 1 / Mode 2 coordination."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.core.config import Settings, get_settings
from app.db.session import db_manager
from app.main import fastapi_app
from app.realtime import socket_server
from app.realtime.udp_discovery import UdpDiscoveryResponder, build_discovery_reply
from app.realtime.usb_acquisition import acquisition_manager


def test_build_discovery_reply_valid_and_invalid() -> None:
    json_beacon = json.dumps(
        {
            "type": "eog_discover",
            "device_id": "esp32s3-ads1299-proto-01",
            "session_id": "live-eog-01",
            "fw_mode": "unified",
        }
    ).encode("utf-8")
    reply_raw = build_discovery_reply(
        json_beacon, ("127.0.0.1", 55123), ws_port=8000, discovery_port=4210
    )
    assert reply_raw is not None
    reply = json.loads(reply_raw.decode("utf-8"))
    assert reply == {
        "type": "eog_backend",
        "host": "127.0.0.1",
        "port": 8000,
        "path": "/socket.io/?EIO=4&transport=websocket",
        "discovery_port": 4210,
    }

    assert build_discovery_reply(b"random garbage", ("127.0.0.1", 55123)) is None
    assert build_discovery_reply(b'{"type":"other"}', ("127.0.0.1", 55123)) is None


def test_udp_discovery_responder_loopback_roundtrip() -> None:
    async def _run() -> None:
        responder = UdpDiscoveryResponder()
        started = await responder.start(host="127.0.0.1", discovery_port=0, ws_port=8000)
        assert started is True
        assert responder.active_port is not None
        try:
            port = responder.active_port

            def _udp_exchange() -> dict[str, Any]:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as cli:
                    cli.settimeout(2.0)
                    beacon = json.dumps(
                        {"type": "eog_discover", "device_id": "esp32s3-test"}
                    ).encode("utf-8")
                    cli.sendto(beacon, ("127.0.0.1", port))
                    data, _addr = cli.recvfrom(512)
                    return dict(json.loads(data.decode("utf-8")))

            payload = await asyncio.to_thread(_udp_exchange)
            assert payload["type"] == "eog_backend"
            assert payload["host"] == "127.0.0.1"
            assert payload["port"] == 8000
            assert payload["path"] == "/socket.io/?EIO=4&transport=websocket"
        finally:
            await responder.stop()

    asyncio.run(_run())


def test_unified_wifi_metadata_mutual_exclusion_and_lossless_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "unified_wifi.db"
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
    monkeypatch.setattr(socket_server.sio, "enter_room", lambda _sid, _room: asyncio.sleep(0))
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
                # Device joins while UI is still on Mode 1 USB -> presence saved, chunks ignored.
                await socket_server.join_session(
                    "esp-sid-1",
                    {
                        "session_id": "live-eog-01",
                        "role": "device",
                        "device_id": "esp32s3-unified-01",
                        "ip": "10.240.10.55",
                        "rssi": -51,
                        "fw_mode": "unified",
                    },
                )
                st_m1 = (await ac.get("/api/v1/acquisition/status")).json()
                assert st_m1["active_mode"] == "mode1_usb"
                assert st_m1["wifi"]["connected"] is True
                assert st_m1["wifi"]["devices"][0]["device_id"] == "esp32s3-unified-01"
                assert st_m1["wifi"]["devices"][0]["ip"] == "10.240.10.55"
                assert st_m1["wifi"]["devices"][0]["rssi"] == -51
                assert st_m1["wifi"]["devices"][0]["fw_mode"] == "unified"

                # Even if preview were enabled on Mode 1, Wi-Fi sample chunks are strictly ignored.
                await acquisition_manager.set_preview_enabled(True)
                emitted.clear()
                await socket_server.raw_chunk(
                    "esp-sid-1",
                    {
                        "session_id": "live-eog-01",
                        "device_id": "esp32s3-unified-01",
                        "ip": "10.240.10.55",
                        "rssi": -49,
                        "fw_mode": "unified",
                        "seq": 1,
                        "sample_rate_sps": 250,
                        "h_eog_uv": [10.0] * 10,
                        "v_eog_uv": [-10.0] * 10,
                        "lead_off_ok": True,
                        "source": "wifi",
                    },
                )
                assert [ev for ev, _ in emitted if ev == "raw_chunk"] == []

                # Switch to Mode 2 Battery Wi-Fi -> resets preview to Standby, preserves presence.
                sw = (await ac.post("/api/v1/acquisition/mode", json={"mode": "mode2_wifi"})).json()
                assert sw["active_mode"] == "mode2_wifi"
                assert sw["preview_enabled"] is False
                assert sw["stream_active"] is False
                assert sw["wifi"]["connected"] is True

                # Start timed recording -> auto-streams raw_chunk and captures 500 lossless samples.
                pt = (
                    await ac.post(
                        "/api/v1/patients",
                        json={"external_code": "PT-WIFI-01", "display_name": "Wi-Fi Unified Subject"},
                    )
                ).json()
                start_resp = await ac.post(
                    "/api/v1/acquisition/recording/start",
                    json={"patient_id": pt["id"], "duration_sec": 30, "mode": "mode2_wifi"},
                )
                assert start_resp.status_code == 200
                rec_sid = start_resp.json()["session_id"]

                emitted.clear()
                for seq in range(50):
                    await socket_server.raw_chunk(
                        "esp-sid-1",
                        {
                            "session_id": "live-eog-01",
                            "device_id": "esp32s3-unified-01",
                            "ip": "10.240.10.55",
                            "rssi": -48,
                            "fw_mode": "unified",
                            "seq": seq + 2,
                            "sample_rate_sps": 250,
                            "h_eog_uv": [float(seq)] * 10,
                            "v_eog_uv": [float(-seq)] * 10,
                            "lead_off_ok": True,
                            "source": "wifi",
                        },
                    )
                raw_emits = [ev for ev, _ in emitted if ev == "raw_chunk"]
                assert len(raw_emits) == 100  # 50 chunks × 2 rooms (preview room + rec room)

                stop_resp = await ac.post("/api/v1/acquisition/recording/stop")
                assert stop_resp.status_code == 200
                assert stop_resp.json()["last_completed_samples"] == 500
                assert stop_resp.json()["last_completed_epochs"] == 2
                st_done = (await ac.get("/api/v1/acquisition/status")).json()
                assert st_done["preview_enabled"] is False
                assert st_done["stream_active"] is False

                sess = (await ac.get(f"/api/v1/sessions/{rec_sid}")).json()
                assert sess["total_samples"] == 500
                assert sess["epoch_count"] == 2
                assert sess["is_raw_only"] is True
                assert (await ac.get("/api/v1/alerts")).json() == []
        finally:
            await acquisition_manager.shutdown()
            socket_server.reset_persistence_state()
            await db_manager.close()
            get_settings.cache_clear()

    asyncio.run(_run())


def test_status_broadcasts_scoped_to_clinicians_room_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep acquisition_status / recording_status off ESP32-S3 device sockets."""
    emitted: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    entered: list[tuple[str, str]] = []

    async def _capture_emit(event: str, data: dict[str, Any], **kwargs: Any) -> None:
        emitted.append((event, data, kwargs))

    async def _capture_enter_room(sid: str, room: str) -> None:
        entered.append((sid, room))

    monkeypatch.setattr(socket_server.sio, "emit", _capture_emit)
    monkeypatch.setattr(socket_server.sio, "enter_room", _capture_enter_room)
    socket_server.reset_persistence_state()

    async def _run() -> None:
        try:
            await socket_server.join_session(
                "clin-1", {"session_id": "live-eog-01", "role": "clinician"}
            )
            assert ("clin-1", socket_server.CLINICIANS_ROOM) in entered
            assert (
                "clin-1",
                socket_server._clinician_session_room("live-eog-01"),
            ) in entered

            entered.clear()
            emitted.clear()
            await socket_server.join_session(
                "esp-dev-1",
                {
                    "session_id": "live-eog-01",
                    "role": "device",
                    "device_id": "esp32s3-unified-01",
                    "ip": "10.240.10.55",
                    "rssi": -50,
                    "fw_mode": "unified",
                },
            )
            assert entered == []
            assert len(emitted) == 1
            assert emitted[0][0] == "acquisition_status"
            assert emitted[0][2].get("room") == socket_server.CLINICIANS_ROOM

            # Force >= 5.0 s elapsed since last status emit and send a Wi-Fi raw_chunk.
            emitted.clear()
            acquisition_manager._wifi_last_status_emit["esp-dev-1"] = -10.0
            await socket_server.raw_chunk(
                "esp-dev-1",
                {
                    "session_id": "live-eog-01",
                    "seq": 1,
                    "sample_rate_sps": 250,
                    "h_eog_uv": [1.0] * 10,
                    "v_eog_uv": [2.0] * 10,
                    "lead_off_ok": True,
                    "source": "wifi",
                },
            )
            status_emits = [kw for ev, _d, kw in emitted if ev == "acquisition_status"]
            assert len(status_emits) == 1
            assert status_emits[0].get("room") == socket_server.CLINICIANS_ROOM
            # Presence stays online strictly from Socket.IO / raw_chunk (zero UDP TTL).
            assert acquisition_manager.status_snapshot()["wifi"]["connected"] is True

            # Periodic recording_status broadcast must also stay strictly in clinicians room.
            emitted.clear()
            await socket_server._broadcast_status(
                "recording_status", acquisition_manager.recording_snapshot()
            )
            assert emitted[0][0] == "recording_status"
            assert emitted[0][2].get("room") == socket_server.CLINICIANS_ROOM

            # Disconnect notification targets clinicians room only.
            emitted.clear()
            await socket_server.disconnect("esp-dev-1")
            assert emitted[0][0] == "acquisition_status"
            assert emitted[0][2].get("room") == socket_server.CLINICIANS_ROOM
            assert acquisition_manager.status_snapshot()["wifi"]["connected"] is False
        finally:
            socket_server.reset_persistence_state()

    asyncio.run(_run())


def test_wifi_raw_chunk_fifo_order_and_no_device_echo(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Prevent yielding acquisition_status emits from reordering Mode 2 chunks or echoing to ESP32."""
    assert socket_server.sio.async_handlers is False

    emitted: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    entered: list[tuple[str, str]] = []

    async def _yielding_emit(event: str, data: dict[str, Any], **kwargs: Any) -> None:
        if event == "acquisition_status":
            await asyncio.sleep(0.02)
        emitted.append((event, data, kwargs))

    async def _capture_enter_room(sid: str, room: str) -> None:
        entered.append((sid, room))

    monkeypatch.setattr(socket_server.sio, "emit", _yielding_emit)
    monkeypatch.setattr(socket_server.sio, "enter_room", _capture_enter_room)
    socket_server.reset_persistence_state()

    async def _run() -> None:
        try:
            await socket_server.join_session(
                "clin-1", {"session_id": "live-eog-01", "role": "clinician"}
            )
            await socket_server.join_session(
                "esp-dev-1",
                {
                    "session_id": "live-eog-01",
                    "role": "device",
                    "device_id": "esp32s3-unified-01",
                    "ip": "10.240.10.55",
                    "rssi": -49,
                    "fw_mode": "unified",
                },
            )
            # Device socket must never join any broadcast room.
            device_rooms = [room for sid, room in entered if sid == "esp-dev-1"]
            assert device_rooms == []

            acquisition_manager.active_mode = "mode2_wifi"
            acquisition_manager.preview_enabled = True
            acquisition_manager.is_recording = True
            acquisition_manager.recording_mode = "mode2_wifi"
            acquisition_manager.recording_session_id = "rec-fifo-01"
            acquisition_manager._rec_target_samples = 250
            acquisition_manager._rec_h_buf.clear()
            acquisition_manager._rec_v_buf.clear()

            # Force chunk N (seq=10) to trigger should_broadcast == True so sio.emit yields.
            acquisition_manager._wifi_last_status_emit["esp-dev-1"] = -10.0
            emitted.clear()

            chunk_n = {
                "session_id": "live-eog-01",
                "seq": 10,
                "sample_rate_sps": 250,
                "h_eog_uv": [100.0, 101.0],
                "v_eog_uv": [-100.0, -101.0],
                "lead_off_ok": True,
                "source": "wifi",
            }
            chunk_n_plus_1 = {
                "session_id": "live-eog-01",
                "seq": 11,
                "sample_rate_sps": 250,
                "h_eog_uv": [200.0, 201.0],
                "v_eog_uv": [-200.0, -201.0],
                "lead_off_ok": False,
                "source": "wifi",
            }
            await asyncio.gather(
                socket_server.raw_chunk("esp-dev-1", chunk_n),
                socket_server.raw_chunk("esp-dev-1", chunk_n_plus_1),
            )

            # Gap packet (seq=13 instead of 12) must log out-of-order warning cleanly.
            with caplog.at_level(logging.WARNING, logger="app.realtime.socket_server"):
                await socket_server.raw_chunk(
                    "esp-dev-1",
                    {
                        "session_id": "live-eog-01",
                        "seq": 13,
                        "sample_rate_sps": 250,
                        "h_eog_uv": [300.0, 301.0],
                        "v_eog_uv": [-300.0, -301.0],
                        "lead_off_ok": True,
                        "source": "wifi",
                    },
                )

            assert list(acquisition_manager._rec_h_buf) == [
                100.0,
                101.0,
                200.0,
                201.0,
                300.0,
                301.0,
            ]
            assert list(acquisition_manager._rec_v_buf) == [
                -100.0,
                -101.0,
                -200.0,
                -201.0,
                -300.0,
                -301.0,
            ]
            assert any("wifi_seq_out_of_order" in rec.message for rec in caplog.records)

            # Every raw_chunk & lead_off_warning must target clinician-only rooms.
            allowed_rooms = {
                socket_server._clinician_session_room("live-eog-01"),
                socket_server._clinician_session_room("rec-fifo-01"),
            }
            chunk_emits = [kw for ev, _d, kw in emitted if ev == "raw_chunk"]
            loff_emits = [kw for ev, _d, kw in emitted if ev == "lead_off_warning"]
            assert len(chunk_emits) == 6  # 3 chunks × 2 clinician rooms
            assert len(loff_emits) == 1
            for kw in chunk_emits + loff_emits:
                assert kw.get("room") in allowed_rooms
                assert kw.get("to") != "esp-dev-1"
        finally:
            socket_server.reset_persistence_state()

    asyncio.run(_run())
