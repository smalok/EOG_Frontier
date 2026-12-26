"""python-socketio AsyncServer handlers for pure-raw live EOG streaming.

Stage 1 architecture: zero filtering, zero denoising, zero ML inference, and
zero per-second DB writes during live preview or timed recording. All DSP and
4-branch classification run post-recording on ``POST /sessions/{id}/analyze-full``.
"""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Any

import socketio

from app.core.config import enforce_sample_rate, get_settings
from app.realtime.usb_acquisition import acquisition_manager
from app.services.ml_service import ml_service

logger = logging.getLogger(__name__)

CLINICIANS_ROOM = "clinicians"

_last_loff_emit: dict[str, float] = {}
_last_wifi_seq: dict[str, int] = {}


def _clinician_session_room(session_id: str) -> str:
    """Return the clinician-only Socket.IO room for a session (never device sockets)."""
    return f"{CLINICIANS_ROOM}:{session_id}"


async def flush_pending_persistence() -> None:
    """Compatibility no-op: continuous raw recording persists once on stop."""
    return None


def reset_persistence_state(session_id: str | None = None) -> None:
    """Clear in-memory acquisition tracking state (used for test hygiene)."""
    if session_id is None:
        _last_loff_emit.clear()
        _last_wifi_seq.clear()
    else:
        _last_loff_emit.pop(session_id, None)
    acquisition_manager.reset_state()


def _create_socket_server() -> socketio.AsyncServer:
    settings = get_settings()
    origins = settings.cors_origin_list or ["http://localhost:3000"]
    return socketio.AsyncServer(
        async_mode="asgi",
        async_handlers=False,
        cors_allowed_origins=origins,
        logger=False,
        engineio_logger=False,
    )


sio = _create_socket_server()


async def _broadcast_status(event: str, payload: dict[str, Any]) -> None:
    await sio.emit(event, payload, room=CLINICIANS_ROOM)


@sio.event  # type: ignore[untyped-decorator]
async def connect(sid: str, _environ: dict[str, Any]) -> None:
    logger.info("socketio_connected sid=%s", sid)


@sio.event  # type: ignore[untyped-decorator]
async def disconnect(sid: str) -> None:
    _last_wifi_seq.pop(sid, None)
    acquisition_manager.unregister_sid(sid)
    logger.info("socketio_disconnected sid=%s", sid)
    with contextlib.suppress(Exception):
        await sio.emit(
            "acquisition_status",
            acquisition_manager.status_snapshot(),
            room=CLINICIANS_ROOM,
        )


@sio.event  # type: ignore[untyped-decorator]
async def join_session(sid: str, data: Any) -> None:
    if not isinstance(data, dict):
        await sio.emit(
            "lead_off_warning",
            {"session_id": "", "affected_channels": [], "message": "Invalid join_session payload."},
            to=sid,
        )
        return
    session_id = str(data.get("session_id", "")).strip()
    role = str(data.get("role", "clinician")).strip()
    if not session_id:
        await sio.emit(
            "lead_off_warning",
            {"session_id": "", "affected_channels": [], "message": "Missing session_id."},
            to=sid,
        )
        return
    raw_rssi = data.get("rssi")
    rssi_val: int | None = None
    if isinstance(raw_rssi, (int, float)) and not isinstance(raw_rssi, bool):
        rssi_val = int(raw_rssi)
    acquisition_manager.register_device_join(
        sid,
        session_id,
        role,
        device_id=str(data.get("device_id", "")).strip() or None,
        ip=str(data.get("ip", "")).strip() or None,
        rssi=rssi_val,
        fw_mode=str(data.get("fw_mode", "")).strip() or None,
    )
    logger.info("socketio_join_session sid=%s session_id=%s role=%s", sid, session_id, role)
    if role.lower() in {"device", "usb_bridge"}:
        await sio.emit(
            "acquisition_status",
            acquisition_manager.status_snapshot(),
            room=CLINICIANS_ROOM,
        )
    else:
        await sio.enter_room(sid, CLINICIANS_ROOM)
        await sio.enter_room(sid, _clinician_session_room(session_id))
        await sio.emit("acquisition_status", acquisition_manager.status_snapshot(), to=sid)
        await sio.emit("recording_status", acquisition_manager.recording_snapshot(), to=sid)


async def process_raw_chunk_stream(sid: str, data: Any, *, source: str = "wifi") -> None:
    """Forward pure-raw H-EOG / V-EOG chunks straight to browsers & recording buffer.

    Zero bandpass/notch filtering, zero TwoStageDenoiser, zero ML inference, and
    zero SQLite writes happen in this hot path. Samples are appended synchronously
    before any ``await sio.emit(...)`` so concurrent tasks can never reorder chunks.
    """
    if not isinstance(data, dict):
        if sid != "backend-usb":
            await sio.emit(
                "lead_off_warning",
                {"session_id": "", "affected_channels": [], "message": "Invalid raw chunk payload."},
                to=sid,
            )
        return

    session_id = str(data.get("session_id", "default")).strip() or "default"
    should_broadcast = False
    if source == "wifi":
        raw_rssi = data.get("rssi")
        rssi_val: int | None = None
        if isinstance(raw_rssi, (int, float)) and not isinstance(raw_rssi, bool):
            rssi_val = int(raw_rssi)
        should_broadcast = acquisition_manager.touch_wifi_frame(
            sid,
            session_id,
            device_id=str(data.get("device_id", "")).strip() or None,
            ip=str(data.get("ip", "")).strip() or None,
            rssi=rssi_val,
            fw_mode=str(data.get("fw_mode", "")).strip() or None,
        )

    if acquisition_manager.should_reject_source(source):
        logger.debug("chunk_rejected_wrong_mode source=%s mode=%s", source, acquisition_manager.active_mode)
        if should_broadcast:
            await sio.emit(
                "acquisition_status",
                acquisition_manager.status_snapshot(),
                room=CLINICIANS_ROOM,
            )
        if sid != "backend-usb" and source == "usb":
            await sio.emit(
                "lead_off_warning",
                {
                    "session_id": session_id,
                    "affected_channels": [],
                    "message": "USB packets are rejected while backend is in Mode 2 Wi-Fi mode.",
                },
                to=sid,
            )
        return

    try:
        timestamp_ms = int(data.get("timestamp_ms", int(time.time() * 1000)))
        sample_rate_sps = enforce_sample_rate(int(data.get("sample_rate_sps", 250)))
        seq = int(data.get("seq", 0))
    except (TypeError, ValueError) as exc:
        if should_broadcast:
            await sio.emit(
                "acquisition_status",
                acquisition_manager.status_snapshot(),
                room=CLINICIANS_ROOM,
            )
        if sid != "backend-usb":
            await sio.emit(
                "lead_off_warning",
                {"session_id": session_id, "affected_channels": [], "message": str(exc)},
                to=sid,
            )
        return

    h_eog = data.get("h_eog_uv", [])
    v_eog = data.get("v_eog_uv", [])
    lead_off_ok = bool(data.get("lead_off_ok", True))
    simulated = bool(data.get("simulated", False))

    if not (
        isinstance(h_eog, list)
        and isinstance(v_eog, list)
        and len(h_eog) >= 1
        and len(h_eog) == len(v_eog)
    ):
        if should_broadcast:
            await sio.emit(
                "acquisition_status",
                acquisition_manager.status_snapshot(),
                room=CLINICIANS_ROOM,
            )
        if sid != "backend-usb":
            await sio.emit(
                "lead_off_warning",
                {
                    "session_id": session_id,
                    "affected_channels": [],
                    "message": "Raw EOG chunk must supply matching non-empty H-EOG and V-EOG arrays.",
                },
                to=sid,
            )
        return

    raw_h = [round(float(x), 3) for x in h_eog]
    raw_v = [round(float(x), 3) for x in v_eog]

    if source == "wifi" and seq > 0:
        prev_seq = _last_wifi_seq.get(sid)
        if prev_seq is not None and seq != prev_seq + 1:
            logger.warning(
                "wifi_seq_out_of_order sid=%s session_id=%s prev_seq=%d seq=%d delta=%d",
                sid,
                session_id,
                prev_seq,
                seq,
                seq - prev_seq,
            )
        _last_wifi_seq[sid] = seq

    # Mode 1 USB appends samples directly inside the OS reader thread (zero-drop).
    # Mode 2 Wi-Fi / Socket.IO chunks append synchronously here BEFORE any await.
    target_rec_id = (
        acquisition_manager.active_recording_target(session_id=session_id, source=source)
        if not simulated
        else None
    )
    if source != "usb" and target_rec_id is not None:
        acquisition_manager.append_recording_samples(raw_h, raw_v, lead_off_ok, source=source)

    if should_broadcast:
        await sio.emit(
            "acquisition_status",
            acquisition_manager.status_snapshot(),
            room=CLINICIANS_ROOM,
        )

    # Standby / Paused by default: do NOT emit raw_chunk packets to browsers unless
    # a timed recording or manual operator Preview is actively enabled.
    if not acquisition_manager.is_streaming:
        return

    clinician_room = _clinician_session_room(session_id)
    if not lead_off_ok:
        now = time.monotonic()
        if now - _last_loff_emit.get(session_id, 0.0) >= 1.0:
            _last_loff_emit[session_id] = now
            await sio.emit(
                "lead_off_warning",
                {
                    "session_id": session_id,
                    "affected_channels": ["H-EOG", "V-EOG"],
                    "message": "Lead-off fault detected on active EOG electrodes.",
                },
                room=clinician_room,
            )

    chunk_payload = {
        "session_id": session_id,
        "timestamp_ms": timestamp_ms,
        "sample_rate_sps": sample_rate_sps,
        "seq": seq,
        "h_eog_uv": raw_h,
        "v_eog_uv": raw_v,
        "lead_off_ok": lead_off_ok,
        "simulated": simulated,
        "source": source,
    }
    await sio.emit("raw_chunk", chunk_payload, room=clinician_room)
    if target_rec_id is not None and target_rec_id != session_id:
        await sio.emit("raw_chunk", chunk_payload, room=_clinician_session_room(target_rec_id))


# Backward-compatible alias for tests/callers invoking process_epoch_stream directly.
async def process_epoch_stream(sid: str, data: Any, *, source: str = "wifi") -> None:
    await process_raw_chunk_stream(sid, data, source=source)


def _resolve_socket_source(sid: str, data: Any) -> str:
    if isinstance(data, dict) and str(data.get("source", "")).strip().lower() == "usb":
        return "usb"
    if acquisition_manager.is_usb_bridge_sid(sid):
        return "usb"
    return "wifi"


@sio.event  # type: ignore[untyped-decorator]
async def raw_chunk(sid: str, data: dict[str, Any]) -> None:
    await process_raw_chunk_stream(sid, data, source=_resolve_socket_source(sid, data))


@sio.event  # type: ignore[untyped-decorator]
async def eeg_frame(sid: str, data: dict[str, Any]) -> None:
    await process_raw_chunk_stream(sid, data, source=_resolve_socket_source(sid, data))


@sio.event  # type: ignore[untyped-decorator]
async def eog_epoch(sid: str, data: dict[str, Any]) -> None:
    await process_raw_chunk_stream(sid, data, source=_resolve_socket_source(sid, data))


@sio.event  # type: ignore[untyped-decorator]
async def raw_ads1299_packet(sid: str, data: Any) -> None:
    if not isinstance(data, dict):
        await sio.emit(
            "lead_off_warning",
            {"session_id": "", "affected_channels": [], "message": "Invalid packet payload."},
            to=sid,
        )
        return
    session_id = str(data.get("session_id", "default")).strip() or "default"
    hex_frame = str(data.get("hex_frame", "")).strip()
    try:
        timestamp_ms = int(data.get("timestamp_ms", 0))
        gain = int(data.get("gain", 12))
        sample_rate_sps = enforce_sample_rate(int(data.get("sample_rate_sps", 250)))
        frame = ml_service.decode_frame(
            hex_frame=hex_frame, gain=gain, sample_rate_sps=sample_rate_sps
        )
    except (TypeError, ValueError) as exc:
        await sio.emit(
            "lead_off_warning",
            {"session_id": session_id, "affected_channels": [], "message": str(exc)},
            to=sid,
        )
        return

    clinician_room = _clinician_session_room(session_id)
    if not frame.lead_off_ok:
        await sio.emit(
            "lead_off_warning",
            {
                "session_id": session_id,
                "affected_channels": [f"CH{ch}" for ch in frame.affected_channels],
                "message": "ADS1299 lead-off comparator reported open electrode contact.",
            },
            room=clinician_room,
        )
    await sio.emit(
        "raw_frame_decoded",
        {
            "session_id": session_id,
            "timestamp_ms": timestamp_ms,
            "sample_rate_sps": frame.sample_rate_sps,
            "h_eog_uv": round(frame.h_eog_uv, 3),
            "v_eog_uv": round(frame.v_eog_uv, 3),
            "lead_off_ok": frame.lead_off_ok,
            "affected_channels": frame.affected_channels,
        },
        room=clinician_room,
    )


def bind_acquisition_callbacks() -> None:
    """Explicitly bind AcquisitionManager callbacks to Socket.IO & flush helper."""
    acquisition_manager.bind_callbacks(
        on_epoch=lambda sid, payload, src: process_raw_chunk_stream(sid, payload, source=src),
        on_status=_broadcast_status,
        on_flush=flush_pending_persistence,
    )


bind_acquisition_callbacks()
