"""Backend-managed USB serial acquisition, Mode 2 Wi-Fi coordination, and timed recording."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import logging
import socket
import threading
import time
import weakref
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

import serial
import serial.tools.list_ports
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import enforce_sample_rate, get_settings
from app.db.base import utc_now
from app.db.models import AcquisitionSession, BiopotentialEpoch, Patient
from app.db.session import db_manager
from app.services.audit_service import record_audit
from app.services.session_service import evaluate_session_validity

logger = logging.getLogger(__name__)

AcquisitionMode = Literal["mode1_usb", "mode2_wifi"]
OperatingModeDb = Literal["mode_1_usb_isolated", "mode_2_battery_wireless"]

ALLOWED_RECORDING_DURATIONS: tuple[int, ...] = (30, 60, 120, 180, 240)
VREF_VOLTS = 4.5
DEFAULT_GAIN = 12
SAMPLE_RATE_SPS = 250
BATCH_SIZE = 250
RAW_CHUNK_SAMPLES = 10
RAW_CHUNK_MAX_LATENCY_SEC = 0.045
RECORDING_GRACE_SEC = 3.0
MAX_SIGNED_24BIT = float((1 << 23) - 1)

_ESP32_HINT_TOKENS = ("cp210", "silicon labs", "esp32", "ch340", "ch343", "ch910", "ftdi", "usb-serial", "usb serial")
_ESP32_VIDS = frozenset({0x10C4, 0x303A, 0x1A86, 0x0403})

EpochCallback = Callable[[str, dict[str, Any], str], Awaitable[None]]
StatusCallback = Callable[[str, dict[str, Any]], Awaitable[None]]


@dataclass(frozen=True)
class ParsedCsvFrame:
    timestamp_ms: int
    lead_off_ok: bool
    h_eog_uv: float
    v_eog_uv: float


def raw_to_uv(raw_count: int, *, vref: float = VREF_VOLTS, gain: int = DEFAULT_GAIN) -> float:
    """Convert a signed 24-bit ADS1299 integer count to microvolts."""
    return (float(raw_count) * vref / (float(gain) * MAX_SIGNED_24BIT)) * 1_000_000.0


def parse_csv_line(line: str) -> ParsedCsvFrame | None:
    """Parse ``DATA:<millis>,<loff_ok>,<ch0>,...,<ch7>`` emitted by Mode 1 firmware."""
    stripped = line.strip()
    if not stripped.startswith("DATA:"):
        return None
    parts = stripped[5:].split(",")
    if len(parts) < 4:
        return None
    try:
        ts_ms = int(parts[0])
        loff_ok = int(parts[1]) == 1
        ch0 = int(parts[2])
        ch1 = int(parts[3])
    except ValueError:
        return None
    return ParsedCsvFrame(
        timestamp_ms=ts_ms,
        lead_off_ok=loff_ok,
        h_eog_uv=round(raw_to_uv(ch0), 4),
        v_eog_uv=round(raw_to_uv(ch1), 4),
    )


def open_serial_port(port: str, baud: int = 115200, timeout: float = 1.0) -> serial.Serial:
    """Open serial port without asserting DTR/RTS so Windows CP210x does not reset ESP32-S3."""
    ser = serial.Serial(port=None)
    ser.port = port
    ser.baudrate = baud
    ser.timeout = timeout
    ser.rtscts = False
    ser.dsrdtr = False
    ser.dtr = False
    ser.rts = False
    ser.open()
    # Re-assert LOW immediately after open() in case Windows CP210x pulsed lines.
    ser.dtr = False
    ser.rts = False
    return ser


def list_usb_ports() -> list[dict[str, Any]]:
    """Enumerate system serial ports, flagging likely CP210x / ESP32-S3 devices first."""
    results: list[dict[str, Any]] = []
    for info in serial.tools.list_ports.comports():
        desc = str(info.description or "")
        hwid = str(info.hwid or "")
        manufacturer = str(getattr(info, "manufacturer", "") or "")
        vid = getattr(info, "vid", None)
        combined = f"{desc} {hwid} {manufacturer}".lower()
        is_likely = (vid in _ESP32_VIDS) or any(tok in combined for tok in _ESP32_HINT_TOKENS)
        results.append(
            {
                "device": str(info.device),
                "description": desc,
                "hwid": hwid,
                "manufacturer": manufacturer,
                "is_likely_esp32": bool(is_likely),
            }
        )
    results.sort(key=lambda item: (not bool(item["is_likely_esp32"]), str(item["device"])))
    return results


def detect_lan_ipv4_addresses(port: int = 8000) -> dict[str, Any]:
    """Best-effort detection of host LAN IPv4 addresses for Mode 2 ESP32-S3 Wi-Fi setup."""
    candidates: list[str] = []
    primary: str | None = None
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))
            ip = str(probe.getsockname()[0])
            if ip and not ip.startswith("127."):
                primary = ip
                candidates.append(ip)
    except OSError:
        pass

    try:
        hostname = socket.gethostname()
        for entry in socket.getaddrinfo(hostname, None, family=socket.AF_INET):
            ip = str(entry[4][0])
            if ip and not ip.startswith("127.") and not ip.startswith("169.254.") and ip not in candidates:
                candidates.append(ip)
    except OSError:
        pass

    if primary is None and candidates:
        primary = candidates[0]

    ws_urls = [
        f"ws://{ip}:{port}/socket.io/?EIO=4&transport=websocket"
        for ip in candidates
    ]
    return {
        "lan_ip": primary,
        "lan_ips": candidates,
        "ws_port": port,
        "ws_path": "/socket.io/?EIO=4&transport=websocket",
        "ws_urls": ws_urls,
        "primary_ws_url": ws_urls[0] if ws_urls else f"ws://<PC_LAN_IP>:{port}/socket.io/?EIO=4&transport=websocket",
    }


def _to_db_mode(mode: AcquisitionMode) -> OperatingModeDb:
    return "mode_1_usb_isolated" if mode == "mode1_usb" else "mode_2_battery_wireless"


class AcquisitionManager:
    """Coordinates Mode 1 USB serial streaming, Mode 2 Wi-Fi presence, and timed recording."""

    def __init__(self) -> None:
        self.active_mode: AcquisitionMode = "mode1_usb"
        self.active_session_id: str = "live-eog-01"

        self.usb_connected: bool = False
        self.usb_port: str | None = None
        self.usb_baud: int = 115200
        self.usb_last_error: str | None = None
        self.usb_frames_parsed: int = 0
        self.usb_samples_emitted: int = 0
        self.usb_chunks_emitted: int = 0
        self.usb_last_sample_ms: int | None = None
        self.usb_effective_sps: float = 0.0
        self.usb_dropped_preview_chunks: int = 0
        self.usb_lead_off_ok: bool = True
        self.preview_enabled: bool = False
        self.epoch_cb_timeout_sec: float = 2.0
        self._usb_connected_monotonic: float | None = None
        self._stream_started_monotonic: float | None = None
        self._usb_last_chunk_monotonic: float | None = None
        self._usb_last_status_emit_monotonic: float = 0.0
        self._serial_flush_requested: threading.Event = threading.Event()
        self._serial_flush_done: threading.Event = threading.Event()
        self._usb_thread: threading.Thread | None = None
        self._usb_task: asyncio.Task[None] | None = None
        self._usb_stop_event: threading.Event | None = None

        self._wifi_sids: dict[str, str] = {}
        self._wifi_devices: dict[str, dict[str, Any]] = {}
        self._wifi_last_status_emit: dict[str, float] = {}
        self._usb_bridge_sids: set[str] = set()
        self._wifi_last_seen_ms: int | None = None

        # Lossless contiguous raw recording state machine (zero ML / zero per-second DB writes).
        self._rec_buf_lock = threading.Lock()
        self._rec_h_buf: list[float] = []
        self._rec_v_buf: list[float] = []
        self._rec_target_samples: int | None = None
        self._rec_warmup_sec: int = 0
        self._rec_warmup_target_samples: int = 0
        self._rec_warmup_discarded: int = 0
        self._rec_complete_scheduled: bool = False
        self._rec_loop: asyncio.AbstractEventLoop | None = None

        self.is_recording: bool = False
        self.recording_session_id: str | None = None
        self.recording_patient_id: str | None = None
        self.recording_patient_code: str | None = None
        self.recording_mode: AcquisitionMode | None = None
        self.target_duration_sec: int | None = None
        self._recording_wall_started_monotonic: float | None = None
        self._recording_started_monotonic: float | None = None
        self._recording_started_at_iso: str | None = None
        self.recorded_samples: int = 0
        self._recording_lead_off_ok: bool = True
        self._timer_task: asyncio.Task[None] | None = None

        self.last_completed_session_id: str | None = None
        self.last_completed_reason: str | None = None
        self.last_completed_duration_sec: float | None = None
        self.last_completed_validity: str | None = None
        self.last_completed_epochs: int = 0
        self.last_completed_samples: int = 0

        self._epoch_cb: EpochCallback | None = None
        self._status_cb: StatusCallback | None = None
        self._flush_cb: Callable[[], Awaitable[None]] | None = None
        self._stop_tasks: set[asyncio.Task[Any]] = set()
        self._rec_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
            weakref.WeakKeyDictionary()
        )

    @property
    def is_streaming(self) -> bool:
        """True only while a timed recording or manual operator preview is active."""
        return self.preview_enabled or self.is_recording

    @property
    def usb_epochs_emitted(self) -> int:
        return self.usb_samples_emitted // BATCH_SIZE

    @property
    def usb_dropped_batches(self) -> int:
        return self.usb_dropped_preview_chunks

    @property
    def recorded_epochs(self) -> int:
        return self.recorded_samples // BATCH_SIZE

    def _get_rec_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        lock = self._rec_locks.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            self._rec_locks[loop] = lock
        return lock

    def bind_callbacks(
        self,
        *,
        on_epoch: EpochCallback,
        on_status: StatusCallback,
        on_flush: Callable[[], Awaitable[None]],
    ) -> None:
        self._epoch_cb = on_epoch
        self._status_cb = on_status
        self._flush_cb = on_flush

    def reset_state(self) -> None:
        """Reset in-memory state (for test hygiene)."""
        self.active_mode = "mode1_usb"
        self.active_session_id = "live-eog-01"
        self.usb_connected = False
        self.usb_port = None
        self.usb_baud = 115200
        self.usb_last_error = None
        self.usb_frames_parsed = 0
        self.usb_samples_emitted = 0
        self.usb_chunks_emitted = 0
        self.usb_last_sample_ms = None
        self.usb_effective_sps = 0.0
        self.usb_dropped_preview_chunks = 0
        self.usb_lead_off_ok = True
        self.preview_enabled = False
        self.epoch_cb_timeout_sec = 2.0
        self._usb_connected_monotonic = None
        self._stream_started_monotonic = None
        self._usb_last_chunk_monotonic = None
        self._usb_last_status_emit_monotonic = 0.0
        self._serial_flush_requested.clear()
        self._serial_flush_done.clear()
        self._usb_thread = None
        self._usb_task = None
        self._usb_stop_event = None
        self._wifi_sids.clear()
        self._wifi_devices.clear()
        self._wifi_last_status_emit.clear()
        self._usb_bridge_sids.clear()
        self._wifi_last_seen_ms = None
        with self._rec_buf_lock:
            self._rec_h_buf.clear()
            self._rec_v_buf.clear()
            self._rec_target_samples = None
            self._rec_warmup_sec = 0
            self._rec_warmup_target_samples = 0
            self._rec_warmup_discarded = 0
            self._rec_complete_scheduled = False
            self._rec_loop = None
            self.recorded_samples = 0
        self.is_recording = False
        self.recording_session_id = None
        self.recording_patient_id = None
        self.recording_patient_code = None
        self.recording_mode = None
        self.target_duration_sec = None
        self._recording_wall_started_monotonic = None
        self._recording_started_monotonic = None
        self._recording_started_at_iso = None
        self._recording_lead_off_ok = True
        self._timer_task = None
        self.last_completed_session_id = None
        self.last_completed_reason = None
        self.last_completed_duration_sec = None
        self.last_completed_validity = None
        self.last_completed_epochs = 0
        self.last_completed_samples = 0

    def _elapsed_sec(self) -> float:
        if not self.is_recording or self._recording_started_monotonic is None:
            return 0.0
        return round(max(0.0, time.monotonic() - self._recording_started_monotonic), 2)

    def _wall_elapsed_sec(self) -> float:
        if not self.is_recording or self._recording_wall_started_monotonic is None:
            return 0.0
        return round(max(0.0, time.monotonic() - self._recording_wall_started_monotonic), 2)

    def recording_snapshot(self) -> dict[str, Any]:
        with self._rec_buf_lock:
            rec_samples = self.recorded_samples
            target_samples = self._rec_target_samples
            warmup_sec = self._rec_warmup_sec
            warmup_target = self._rec_warmup_target_samples
            warmup_discarded = self._rec_warmup_discarded
        is_warming_up = bool(self.is_recording and warmup_discarded < warmup_target)
        warmup_remaining_sec = (
            round(max(0.0, float(warmup_target - warmup_discarded) / float(SAMPLE_RATE_SPS)), 2)
            if is_warming_up
            else 0.0
        )
        return {
            "is_recording": self.is_recording,
            "is_warming_up": is_warming_up,
            "warmup_sec": warmup_sec,
            "warmup_remaining_sec": warmup_remaining_sec,
            "session_id": self.recording_session_id,
            "patient_id": self.recording_patient_id,
            "patient_external_code": self.recording_patient_code,
            "mode": self.recording_mode,
            "target_duration_sec": self.target_duration_sec,
            "target_samples": target_samples,
            "elapsed_sec": 0.0 if is_warming_up else self._elapsed_sec(),
            "recorded_samples": rec_samples,
            "recorded_epochs": rec_samples // BATCH_SIZE,
            "started_at": self._recording_started_at_iso,
            "lead_off_ok": self._recording_lead_off_ok,
            "last_completed_session_id": self.last_completed_session_id,
            "last_completed_reason": self.last_completed_reason,
            "last_completed_duration_sec": self.last_completed_duration_sec,
            "last_completed_validity": self.last_completed_validity,
            "last_completed_epochs": self.last_completed_epochs,
            "last_completed_samples": self.last_completed_samples,
        }

    def status_snapshot(self) -> dict[str, Any]:
        network = detect_lan_ipv4_addresses(port=8000)
        connected_mode: str = "idle"
        if self.usb_connected and self.active_mode == "mode1_usb":
            connected_mode = "usb"
        elif self._wifi_sids:
            connected_mode = "wifi"
        stall_seconds = 0.0
        consumer_stalled = False
        stream_active = self.is_streaming
        if self.usb_connected and stream_active:
            ref_mono = self._usb_last_chunk_monotonic or self._stream_started_monotonic
            if ref_mono is not None:
                stall_seconds = round(max(0.0, time.monotonic() - ref_mono), 1)
            consumer_stalled = bool(
                self.usb_frames_parsed >= 250
                and (
                    (self.usb_chunks_emitted == 0 and stall_seconds >= 2.0)
                    or stall_seconds >= 3.0
                )
            )
        return {
            "active_mode": self.active_mode,
            "transport_state": connected_mode,
            "active_session_id": self.active_session_id,
            "preview_enabled": self.preview_enabled,
            "stream_active": stream_active,
            "usb": {
                "connected": self.usb_connected,
                "port": self.usb_port,
                "baud": self.usb_baud,
                "last_error": self.usb_last_error,
                "frames_parsed": self.usb_frames_parsed,
                "samples_emitted": self.usb_samples_emitted,
                "chunks_emitted": self.usb_chunks_emitted,
                "epochs_emitted": self.usb_epochs_emitted,
                "last_sample_ms": self.usb_last_sample_ms,
                "effective_sps": round(self.usb_effective_sps, 1),
                "dropped_batches": self.usb_dropped_preview_chunks,
                "dropped_preview_chunks": self.usb_dropped_preview_chunks,
                "lead_off_ok": self.usb_lead_off_ok,
                "consumer_stalled": consumer_stalled,
                "stall_seconds": stall_seconds,
            },
            "wifi": {
                "connected": len(self._wifi_sids) > 0,
                "connected_clients": len(self._wifi_sids),
                "last_seen_ms": self._wifi_last_seen_ms,
                "device_sessions": sorted(set(self._wifi_sids.values())),
                "devices": sorted(
                    self._wifi_devices.values(),
                    key=lambda d: (str(d.get("device_id", "")), str(d.get("sid", ""))),
                ),
                "discovery_port": get_settings().discovery_port,
                **network,
            },
            "recording": self.recording_snapshot(),
            "allowed_durations_sec": list(ALLOWED_RECORDING_DURATIONS),
        }

    async def _emit_status(self, event: str, payload: dict[str, Any]) -> None:
        if self._status_cb is None:
            return
        try:
            await self._status_cb(event, payload)
        except Exception as exc:
            logger.warning("acquisition_status_emit_failed event=%s error=%s", event, exc)

    def register_device_join(
        self,
        sid: str,
        session_id: str,
        role: str,
        *,
        device_id: str | None = None,
        ip: str | None = None,
        rssi: int | None = None,
        fw_mode: str | None = None,
    ) -> None:
        role_norm = role.strip().lower()
        if role_norm == "usb_bridge":
            self._usb_bridge_sids.add(sid)
            self._wifi_sids.pop(sid, None)
            self._wifi_devices.pop(sid, None)
            self._wifi_last_status_emit.pop(sid, None)
            return
        if role_norm == "device":
            now_ms = int(time.time() * 1000)
            self._wifi_sids[sid] = session_id
            self._wifi_last_seen_ms = now_ms
            self._wifi_devices[sid] = {
                "sid": sid,
                "device_id": (device_id or "esp32s3-wifi").strip() or "esp32s3-wifi",
                "ip": (ip or "").strip() or None,
                "rssi": rssi,
                "fw_mode": (fw_mode or "mode2_wifi").strip() or "mode2_wifi",
                "session_id": session_id,
                "last_seen_ms": now_ms,
            }
            self._wifi_last_status_emit[sid] = time.monotonic()

    def is_usb_bridge_sid(self, sid: str) -> bool:
        return sid in self._usb_bridge_sids

    def touch_wifi_frame(
        self,
        sid: str,
        session_id: str,
        *,
        device_id: str | None = None,
        ip: str | None = None,
        rssi: int | None = None,
        fw_mode: str | None = None,
    ) -> bool:
        """Update Wi-Fi device presence/metadata; return True when UI status should broadcast."""
        if sid in self._usb_bridge_sids or sid == "backend-usb":
            return False
        now_ms = int(time.time() * 1000)
        now_mono = time.monotonic()
        prev = self._wifi_devices.get(sid)
        next_dev_id = (
            (device_id.strip() if device_id and device_id.strip() else None)
            or (str(prev["device_id"]) if prev else "esp32s3-wifi")
        )
        next_ip = (
            (ip.strip() if ip and ip.strip() else None)
            or (prev.get("ip") if prev else None)
        )
        next_rssi = rssi if rssi is not None else (prev.get("rssi") if prev else None)
        next_fw = (
            (fw_mode.strip() if fw_mode and fw_mode.strip() else None)
            or (str(prev["fw_mode"]) if prev else "mode2_wifi")
        )
        self._wifi_sids[sid] = session_id
        self._wifi_last_seen_ms = now_ms
        self._wifi_devices[sid] = {
            "sid": sid,
            "device_id": next_dev_id,
            "ip": next_ip,
            "rssi": next_rssi,
            "fw_mode": next_fw,
            "session_id": session_id,
            "last_seen_ms": now_ms,
        }
        changed = prev is None or (
            prev.get("device_id") != next_dev_id
            or prev.get("ip") != next_ip
            or prev.get("fw_mode") != next_fw
            or prev.get("session_id") != session_id
        )
        last_emit = self._wifi_last_status_emit.get(sid, 0.0)
        if changed or (now_mono - last_emit) >= 5.0:
            self._wifi_last_status_emit[sid] = now_mono
            return True
        return False

    def unregister_sid(self, sid: str) -> None:
        self._wifi_sids.pop(sid, None)
        self._wifi_devices.pop(sid, None)
        self._wifi_last_status_emit.pop(sid, None)
        self._usb_bridge_sids.discard(sid)

    def should_reject_source(self, source: str) -> bool:
        """Enforce strict mutual exclusion between Mode 1 USB and Mode 2 Battery Wi-Fi."""
        return (self.active_mode == "mode2_wifi" and source == "usb") or (
            self.active_mode == "mode1_usb" and source == "wifi"
        )

    def record_ingestion_error(self, source: str, message: str) -> None:
        if source == "usb":
            self.usb_last_error = message

    def clear_ingestion_error(self, source: str) -> None:
        if source == "usb" and self.usb_last_error is not None:
            self.usb_last_error = None

    def active_recording_target(self, *, session_id: str, source: str) -> str | None:
        """Return DB session ID when samples from this source belong to active recording."""
        if not self.is_recording or not self.recording_session_id:
            return None
        if self.should_reject_source(source):
            return None
        if self.recording_mode == "mode1_usb" and source == "wifi":
            return None
        if self.recording_mode == "mode2_wifi" and source == "usb":
            return None
        _ = session_id
        return self.recording_session_id

    def append_recording_samples(
        self,
        h_samples: list[float],
        v_samples: list[float],
        lead_off_ok: bool,
        *,
        source: str,
    ) -> int:
        """Losslessly append exact raw samples into the contiguous active recording buffer."""
        if not h_samples or len(h_samples) != len(v_samples):
            return 0
        if not self.is_recording or self.recording_mode != (
            "mode1_usb" if source == "usb" else "mode2_wifi"
        ):
            return 0

        schedule_stop = False
        loop_ref: asyncio.AbstractEventLoop | None = None
        with self._rec_buf_lock:
            if not self.is_recording or self._rec_target_samples is None:
                return 0
            start_idx = 0
            if self._rec_warmup_discarded < self._rec_warmup_target_samples:
                drop = min(
                    len(h_samples),
                    self._rec_warmup_target_samples - self._rec_warmup_discarded,
                )
                self._rec_warmup_discarded += drop
                start_idx = drop
                if self._rec_warmup_discarded >= self._rec_warmup_target_samples:
                    self._recording_started_monotonic = time.monotonic()
                if start_idx >= len(h_samples):
                    return 0
            remaining = self._rec_target_samples - len(self._rec_h_buf)
            if remaining <= 0:
                return 0
            tail_h = h_samples[start_idx:]
            tail_v = v_samples[start_idx:]
            take = min(len(tail_h), remaining)
            self._rec_h_buf.extend(tail_h[:take])
            self._rec_v_buf.extend(tail_v[:take])
            self.recorded_samples = len(self._rec_h_buf)
            self._recording_lead_off_ok = self._recording_lead_off_ok and lead_off_ok
            if self.recorded_samples >= self._rec_target_samples and not self._rec_complete_scheduled:
                self._rec_complete_scheduled = True
                schedule_stop = True
                loop_ref = self._rec_loop

        if schedule_stop and loop_ref is not None:
            def _trigger_stop() -> None:
                task = asyncio.create_task(self.stop_recording(reason="completed"))
                self._stop_tasks.add(task)
                task.add_done_callback(self._stop_tasks.discard)

            try:
                loop_ref.call_soon_threadsafe(_trigger_stop)
            except RuntimeError as exc:
                logger.warning("recording_auto_stop_schedule_failed error=%s", exc)
        return take

    async def switch_mode(self, mode: AcquisitionMode) -> dict[str, Any]:
        if mode not in ("mode1_usb", "mode2_wifi"):
            raise ValueError(f"Unsupported acquisition mode: {mode}")
        if self.is_recording and self.recording_mode != mode:
            await self.stop_recording(reason="mode_switched")
        if mode == "mode2_wifi" and (self.usb_connected or self._usb_task is not None):
            await self.disconnect_usb()
        self.active_mode = mode
        self.preview_enabled = False
        self.usb_last_error = None
        self.usb_effective_sps = 0.0
        self._usb_last_chunk_monotonic = None
        self._stream_started_monotonic = None
        snap = self.status_snapshot()
        await self._emit_status("acquisition_status", snap)
        return snap

    async def connect_usb(
        self,
        *,
        port: str,
        baud: int = 115200,
        session_id: str = "live-eog-01",
    ) -> dict[str, Any]:
        if self.active_mode == "mode2_wifi":
            raise RuntimeError(
                "Cannot open USB serial port while in mode2_wifi mode. Switch to mode1_usb first."
            )
        cleaned_port = port.strip()
        if not cleaned_port:
            raise ValueError("Serial port name is required.")
        cleaned_session = session_id.strip() or "live-eog-01"

        await self.disconnect_usb()
        self.active_session_id = cleaned_session
        self.usb_last_error = None
        self.usb_frames_parsed = 0
        self.usb_samples_emitted = 0
        self.usb_chunks_emitted = 0
        self.usb_last_sample_ms = None
        self.usb_effective_sps = 0.0
        self.usb_dropped_preview_chunks = 0
        self.usb_lead_off_ok = True
        self.preview_enabled = False
        self._usb_connected_monotonic = None
        self._stream_started_monotonic = None
        self._usb_last_chunk_monotonic = None
        self._usb_last_status_emit_monotonic = 0.0
        self._serial_flush_requested.clear()
        self._serial_flush_done.clear()

        ser = await asyncio.to_thread(open_serial_port, cleaned_port, baud, 0.25)
        loop = asyncio.get_running_loop()
        stop_event = threading.Event()
        preview_queue: asyncio.Queue[tuple[int, list[float], list[float], bool] | None] = (
            asyncio.Queue(maxsize=128)
        )
        self._usb_stop_event = stop_event
        self.usb_connected = True
        self.usb_port = cleaned_port
        self.usb_baud = baud
        self._usb_connected_monotonic = time.monotonic()
        logger.info("usb_serial_opened port=%s baud=%d session_id=%s", cleaned_port, baud, cleaned_session)

        self._usb_thread = threading.Thread(
            target=self._usb_serial_reader_thread,
            args=(ser, cleaned_port, baud, loop, preview_queue, stop_event),
            name=f"usb-reader-{cleaned_port}",
            daemon=True,
        )
        self._usb_task = asyncio.create_task(
            self._usb_chunk_consumer(cleaned_port, preview_queue),
            name=f"usb-consumer-{cleaned_port}",
        )
        self._usb_thread.start()
        snap = self.status_snapshot()
        await self._emit_status("acquisition_status", snap)
        return snap

    async def _request_serial_flush(self, *, timeout_sec: float = 0.25) -> None:
        """Ask the USB reader thread to discard stale UART backlog before streaming starts."""
        thread = self._usb_thread
        if thread is None or not thread.is_alive():
            return
        self._serial_flush_done.clear()
        self._serial_flush_requested.set()
        await asyncio.to_thread(self._serial_flush_done.wait, timeout_sec)

    async def set_preview_enabled(self, enabled: bool) -> dict[str, Any]:
        """Toggle optional live electrode-contact preview (OFF by default on connect)."""
        target = bool(enabled)
        if not target and self.is_recording:
            raise RuntimeError(
                "Cannot pause preview while a timed recording is active. Stop the recording first."
            )
        was_enabled = self.preview_enabled
        self.preview_enabled = target
        if target and not was_enabled:
            self.usb_last_error = None
            self.usb_effective_sps = 0.0
            self._usb_last_chunk_monotonic = None
            self._stream_started_monotonic = time.monotonic()
            await self._request_serial_flush()
        elif not target and was_enabled:
            self.usb_effective_sps = 0.0
            self._usb_last_chunk_monotonic = None
            self._stream_started_monotonic = None
            await self._request_serial_flush()
        snap = self.status_snapshot()
        await self._emit_status("acquisition_status", snap)
        return snap

    def _schedule_status_emit_on_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        now = time.monotonic()
        if now - self._usb_last_status_emit_monotonic < 1.0:
            return
        self._usb_last_status_emit_monotonic = now

        def _spawn() -> None:
            task = asyncio.create_task(self._emit_status("acquisition_status", self.status_snapshot()))
            self._stop_tasks.add(task)
            task.add_done_callback(self._stop_tasks.discard)

        try:
            loop.call_soon_threadsafe(_spawn)
        except RuntimeError as exc:
            logger.debug("usb_status_emit_loop_closed error=%s", exc)

    def _enqueue_epoch_from_thread(
        self,
        loop: asyncio.AbstractEventLoop,
        preview_queue: asyncio.Queue[tuple[int, list[float], list[float], bool] | None],
        item: tuple[int, list[float], list[float], bool] | None,
        *,
        stop_event: threading.Event | None = None,
    ) -> None:
        """Enqueue a lightweight preview chunk; drop oldest DISPLAY chunk if full.

        Timed recordings NEVER rely on this queue — they append directly in the reader thread.
        """
        def _put() -> None:
            if item is None:
                if preview_queue.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        preview_queue.get_nowait()
                preview_queue.put_nowait(None)
                return
            if preview_queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    preview_queue.get_nowait()
                self.usb_dropped_preview_chunks += 1
                self._schedule_status_emit_on_loop(loop)
            with contextlib.suppress(asyncio.QueueFull):
                preview_queue.put_nowait(item)

        try:
            loop.call_soon_threadsafe(_put)
        except RuntimeError as exc:
            if stop_event is not None and stop_event.is_set():
                logger.debug("usb_enqueue_after_stop_ignored error=%s", exc)
            else:
                self.usb_last_error = f"Event loop handoff failed: {exc}"
                logger.error("usb_enqueue_loop_error error=%s", exc)

    def _read_lines_buffered(
        self,
        ser: Any,
        rx_buf: bytearray,
        *,
        use_chunk_read: bool,
    ) -> list[bytes]:
        if not use_chunk_read:
            raw_line: bytes = ser.readline()
            return [raw_line] if raw_line else []
        waiting = int(getattr(ser, "in_waiting", 0) or 0)
        chunk = ser.read(min(4096, waiting)) if waiting > 0 else ser.read(1)
        if not chunk:
            time.sleep(0.004)
            return []
        rx_buf.extend(chunk)
        lines: list[bytes] = []
        while True:
            nl_idx = rx_buf.find(b"\n")
            if nl_idx < 0:
                break
            lines.append(bytes(rx_buf[: nl_idx + 1]))
            del rx_buf[: nl_idx + 1]
        if len(rx_buf) > 8192:
            rx_buf.clear()
        return lines

    def _usb_serial_reader_thread(
        self,
        ser: serial.Serial,
        port: str,
        baud: int,
        loop: asyncio.AbstractEventLoop,
        preview_queue: asyncio.Queue[tuple[int, list[float], list[float], bool] | None],
        stop_event: threading.Event,
    ) -> None:
        h_chunk: list[float] = []
        v_chunk: list[float] = []
        chunk_loff_ok = True
        chunk_start_mono = time.monotonic()
        chunk_seq = 0
        open_time = chunk_start_mono
        last_warn = open_time
        recent_frames: collections.deque[float] = collections.deque()
        rx_buf = bytearray()
        use_chunk_read = hasattr(ser, "read") and hasattr(ser, "in_waiting")
        was_streaming = False

        def _flush_serial_input() -> None:
            nonlocal chunk_loff_ok, chunk_start_mono
            h_chunk.clear()
            v_chunk.clear()
            chunk_loff_ok = True
            chunk_start_mono = time.monotonic()
            recent_frames.clear()
            rx_buf.clear()
            if hasattr(ser, "reset_input_buffer"):
                with contextlib.suppress(serial.SerialException, OSError):
                    ser.reset_input_buffer()

        def _flush_chunk(now_mono: float) -> None:
            nonlocal chunk_loff_ok, chunk_start_mono, chunk_seq
            if not h_chunk:
                return
            chunk_seq += 1
            batch_h = h_chunk[:]
            batch_v = v_chunk[:]
            batch_loff = chunk_loff_ok
            h_chunk.clear()
            v_chunk.clear()
            chunk_loff_ok = True
            chunk_start_mono = now_mono
            self._enqueue_epoch_from_thread(
                loop,
                preview_queue,
                (chunk_seq, batch_h, batch_v, batch_loff),
                stop_event=stop_event,
            )

        try:
            with ser:
                while not stop_event.is_set():
                    if self._serial_flush_requested.is_set():
                        self._serial_flush_requested.clear()
                        _flush_serial_input()
                        self._serial_flush_done.set()

                    streaming_now = self.is_streaming
                    if not streaming_now:
                        if was_streaming:
                            _flush_serial_input()
                            was_streaming = False
                        # Drain incoming bytes cleanly in Standby so the OS UART buffer never
                        # overflows while keeping CPU near zero and emitting zero raw_chunk frames.
                        try:
                            if use_chunk_read:
                                waiting = int(getattr(ser, "in_waiting", 0) or 0)
                                if waiting > 0:
                                    ser.read(min(4096, waiting))
                                else:
                                    time.sleep(0.01)
                            else:
                                drained = ser.readline()
                                if not drained:
                                    time.sleep(0.01)
                        except serial.SerialException as exc:
                            self.usb_last_error = str(exc)
                            logger.warning("usb_serial_read_error port=%s error=%s", port, exc)
                            break
                        continue

                    if not was_streaming:
                        was_streaming = True
                        chunk_start_mono = time.monotonic()
                        open_time = chunk_start_mono
                        last_warn = chunk_start_mono

                    try:
                        lines = self._read_lines_buffered(ser, rx_buf, use_chunk_read=use_chunk_read)
                    except serial.SerialException as exc:
                        self.usb_last_error = str(exc)
                        logger.warning("usb_serial_read_error port=%s error=%s", port, exc)
                        break

                    if stop_event.is_set():
                        break

                    now = time.monotonic()
                    if not lines:
                        if h_chunk and (now - chunk_start_mono) >= RAW_CHUNK_MAX_LATENCY_SEC:
                            _flush_chunk(now)
                        elif self.usb_frames_parsed == 0 and (now - last_warn) >= 5.0:
                            logger.warning(
                                "usb_serial_waiting_for_data port=%s baud=%d elapsed=%.1fs",
                                port,
                                baud,
                                now - open_time,
                            )
                            last_warn = now
                        continue

                    rec_h_batch: list[float] = []
                    rec_v_batch: list[float] = []
                    rec_loff = True
                    for raw_bytes in lines:
                        raw_line = raw_bytes.decode("utf-8", errors="ignore")
                        frame = parse_csv_line(raw_line)
                        if frame is None:
                            continue

                        ts_now = time.monotonic()
                        self.usb_frames_parsed += 1
                        self.usb_last_sample_ms = frame.timestamp_ms
                        self.usb_lead_off_ok = frame.lead_off_ok
                        recent_frames.append(ts_now)
                        cutoff = ts_now - 2.0
                        while recent_frames and recent_frames[0] < cutoff:
                            recent_frames.popleft()
                        if len(recent_frames) >= 2:
                            span = max(0.05, ts_now - recent_frames[0])
                            self.usb_effective_sps = float(len(recent_frames) - 1) / span

                        if self.usb_frames_parsed == 1:
                            logger.info(
                                "usb_first_data_frame port=%s ts=%d loff_ok=%d ch1=%.2f ch2=%.2f",
                                port,
                                frame.timestamp_ms,
                                int(frame.lead_off_ok),
                                frame.h_eog_uv,
                                frame.v_eog_uv,
                            )

                        rec_h_batch.append(frame.h_eog_uv)
                        rec_v_batch.append(frame.v_eog_uv)
                        rec_loff = rec_loff and frame.lead_off_ok

                        h_chunk.append(frame.h_eog_uv)
                        v_chunk.append(frame.v_eog_uv)
                        chunk_loff_ok = chunk_loff_ok and frame.lead_off_ok
                        if (
                            len(h_chunk) >= RAW_CHUNK_SAMPLES
                            or (ts_now - chunk_start_mono) >= RAW_CHUNK_MAX_LATENCY_SEC
                        ):
                            _flush_chunk(ts_now)

                    if rec_h_batch and self.is_recording and self.recording_mode == "mode1_usb":
                        self.append_recording_samples(
                            rec_h_batch, rec_v_batch, rec_loff, source="usb"
                        )
        except Exception as exc:
            self.usb_last_error = str(exc)
            logger.exception("usb_reader_thread_failed port=%s", port)
        finally:
            self._serial_flush_done.set()
            if self.is_streaming:
                _flush_chunk(time.monotonic())
            self._enqueue_epoch_from_thread(loop, preview_queue, None, stop_event=stop_event)

    async def _usb_chunk_consumer(
        self,
        port: str,
        preview_queue: asyncio.Queue[tuple[int, list[float], list[float], bool] | None],
    ) -> None:
        try:
            while True:
                item = await preview_queue.get()
                if item is None:
                    break
                if not self.is_streaming:
                    continue
                seq, batch_h, batch_v, batch_loff = item
                target_session = self.active_session_id or "live-eog-01"
                if self._epoch_cb is not None and not self.should_reject_source("usb"):
                    try:
                        await asyncio.wait_for(
                            self._epoch_cb(
                                "backend-usb",
                                {
                                    "session_id": target_session,
                                    "timestamp_ms": int(time.time() * 1000),
                                    "sample_rate_sps": enforce_sample_rate(SAMPLE_RATE_SPS),
                                    "seq": seq,
                                    "h_eog_uv": batch_h,
                                    "v_eog_uv": batch_v,
                                    "lead_off_ok": batch_loff,
                                    "simulated": False,
                                },
                                "usb",
                            ),
                            timeout=self.epoch_cb_timeout_sec,
                        )
                        self.usb_samples_emitted += len(batch_h)
                        self.usb_chunks_emitted += 1
                        self._usb_last_chunk_monotonic = time.monotonic()
                        if self.usb_chunks_emitted == 1:
                            await self._emit_status("acquisition_status", self.status_snapshot())
                    except TimeoutError:
                        self.usb_last_error = (
                            f"Raw stream emit timed out after {self.epoch_cb_timeout_sec:.1f}s."
                        )
                        logger.error(
                            "usb_chunk_callback_timeout port=%s session_id=%s",
                            port,
                            target_session,
                        )
                        await self._emit_status("acquisition_status", self.status_snapshot())
                    except Exception as exc:
                        self.usb_last_error = f"Raw stream error: {exc}"
                        logger.exception(
                            "usb_chunk_callback_failed port=%s session_id=%s",
                            port,
                            target_session,
                        )
                        await self._emit_status("acquisition_status", self.status_snapshot())
                elif self._epoch_cb is None:
                    self.usb_last_error = "Raw stream callback is not bound."
                    logger.error("usb_chunk_callback_unbound port=%s", port)
                    await self._emit_status("acquisition_status", self.status_snapshot())
        except asyncio.CancelledError:
            pass
        finally:
            self.usb_connected = False
            self.usb_port = None
            self.preview_enabled = False
            self.usb_effective_sps = 0.0
            self._usb_connected_monotonic = None
            self._stream_started_monotonic = None
            self._usb_last_chunk_monotonic = None
            self._usb_thread = None
            self._usb_task = None
            self._usb_stop_event = None
            logger.info("usb_serial_closed port=%s", port)
            await self._emit_status("acquisition_status", self.status_snapshot())

    async def disconnect_usb(self) -> dict[str, Any]:
        stop_event = self._usb_stop_event
        thread = self._usb_thread
        task = self._usb_task
        if stop_event is not None:
            stop_event.set()
        if thread is not None and thread is not threading.current_thread():
            await asyncio.to_thread(thread.join, 2.0)
        if task is not None and task is not asyncio.current_task():
            try:
                await asyncio.wait_for(task, timeout=2.0)
            except TimeoutError:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.usb_connected = False
        self.usb_port = None
        self.preview_enabled = False
        self.usb_effective_sps = 0.0
        self._usb_connected_monotonic = None
        self._stream_started_monotonic = None
        self._usb_last_chunk_monotonic = None
        self._serial_flush_requested.clear()
        self._serial_flush_done.clear()
        self._usb_thread = None
        self._usb_task = None
        self._usb_stop_event = None
        snap = self.status_snapshot()
        await self._emit_status("acquisition_status", snap)
        return snap

    async def start_recording(
        self,
        db: AsyncSession,
        *,
        patient_id: str,
        duration_sec: int,
        mode: AcquisitionMode,
        preview_session_id: str | None = None,
        warmup_sec: int = 0,
    ) -> dict[str, Any]:
        if duration_sec not in ALLOWED_RECORDING_DURATIONS:
            raise ValueError(
                f"duration_sec must be one of {list(ALLOWED_RECORDING_DURATIONS)}, got {duration_sec}."
            )
        if not (0 <= warmup_sec <= 5):
            raise ValueError(f"warmup_sec must be between 0 and 5, got {warmup_sec}.")
        if mode not in ("mode1_usb", "mode2_wifi"):
            raise ValueError(f"Unsupported mode: {mode}")

        async with self._get_rec_lock():
            if self.is_recording:
                raise RuntimeError("A recording session is already active. Stop it before starting another.")

            patient = (
                await db.execute(
                    select(Patient).where(Patient.id == patient_id, Patient.deleted_at.is_(None))
                )
            ).scalar_one_or_none()
            if patient is None:
                raise LookupError("Patient not found.")
            if not patient.consent_active:
                raise PermissionError("Patient has opted out or lacks active consent for acquisition.")

            if self.active_mode != mode:
                if mode == "mode2_wifi" and (self.usb_connected or self._usb_task is not None):
                    await self.disconnect_usb()
                self.active_mode = mode

            if preview_session_id and preview_session_id.strip():
                self.active_session_id = preview_session_id.strip()

            db_mode = _to_db_mode(mode)
            acq_session = AcquisitionSession(
                patient_id=patient.id,
                operating_mode=db_mode,
                sample_rate_sps=SAMPLE_RATE_SPS,
                channels_locked=["H-EOG", "V-EOG"],
                safety_checklist_passed=True,
                skin_prep_completed=True,
                self_test_passed=True,
                lead_off_ok=True,
                validity_status="pending",
            )
            db.add(acq_session)
            await db.flush()
            await record_audit(
                db,
                action="start_timed_recording",
                resource_type="acquisition_session",
                resource_id=acq_session.id,
                patient_id=patient.id,
                purpose="primary_screening",
                metadata_json={
                    "mode": db_mode,
                    "target_duration_sec": duration_sec,
                    "warmup_sec": warmup_sec,
                },
            )
            await db.commit()
            await db.refresh(acq_session)

            if mode == "mode1_usb" and not self.preview_enabled:
                await self._request_serial_flush()

            loop = asyncio.get_running_loop()
            now_mono = time.monotonic()
            with self._rec_buf_lock:
                self._rec_h_buf = []
                self._rec_v_buf = []
                self._rec_target_samples = duration_sec * SAMPLE_RATE_SPS
                self._rec_warmup_sec = warmup_sec
                self._rec_warmup_target_samples = warmup_sec * SAMPLE_RATE_SPS
                self._rec_warmup_discarded = 0
                self._rec_complete_scheduled = False
                self._rec_loop = loop
                self.recorded_samples = 0
                self._recording_lead_off_ok = True

            self.usb_last_error = None
            self.usb_effective_sps = 0.0
            self._usb_last_chunk_monotonic = None
            self._stream_started_monotonic = now_mono
            self.is_recording = True
            self.recording_session_id = acq_session.id
            self.recording_patient_id = patient.id
            self.recording_patient_code = patient.external_code
            self.recording_mode = mode
            self.target_duration_sec = duration_sec
            self._recording_wall_started_monotonic = now_mono
            self._recording_started_monotonic = now_mono if warmup_sec == 0 else None
            self._recording_started_at_iso = utc_now().isoformat()

            self._timer_task = asyncio.create_task(
                self._recording_timer_watcher(acq_session.id, duration_sec, warmup_sec),
                name=f"recording-timer-{acq_session.id[:8]}",
            )

        snap = self.recording_snapshot()
        await self._emit_status("recording_status", snap)
        await self._emit_status("acquisition_status", self.status_snapshot())
        return snap

    async def _recording_timer_watcher(
        self, session_id: str, target_sec: int, warmup_sec: int = 0
    ) -> None:
        try:
            while True:
                await asyncio.sleep(0.5)
                if not self.is_recording or self.recording_session_id != session_id:
                    return
                wall_elapsed = self._wall_elapsed_sec()
                if wall_elapsed >= float(warmup_sec + target_sec) + RECORDING_GRACE_SEC:
                    await self.stop_recording(reason="completed")
                    return
                await self._emit_status("recording_status", self.recording_snapshot())
        except asyncio.CancelledError:
            pass

    async def stop_recording(self, *, reason: str = "stopped_early") -> dict[str, Any]:
        async with self._get_rec_lock():
            if not self.is_recording or not self.recording_session_id:
                return self.recording_snapshot()

            session_id = self.recording_session_id
            elapsed = self._elapsed_sec()
            target = self.target_duration_sec
            timer = self._timer_task
            self._timer_task = None

            self.is_recording = False
            # Always return automatically to Standby / Paused when a recording stops or finishes.
            self.preview_enabled = False
            self.usb_effective_sps = 0.0
            self._usb_last_chunk_monotonic = None
            self._stream_started_monotonic = None
            with self._rec_buf_lock:
                h_raw = self._rec_h_buf
                v_raw = self._rec_v_buf
                lead_off_ok = self._recording_lead_off_ok
                warmup_sec = self._rec_warmup_sec
                self._rec_h_buf = []
                self._rec_v_buf = []
                self._rec_target_samples = None
                self._rec_warmup_sec = 0
                self._rec_warmup_target_samples = 0
                self._rec_warmup_discarded = 0
                self._rec_complete_scheduled = False
                self._rec_loop = None
                self.recorded_samples = len(h_raw)

            self.recording_session_id = None
            self.recording_patient_id = None
            self.recording_patient_code = None
            self.recording_mode = None
            self.target_duration_sec = None
            self._recording_wall_started_monotonic = None
            self._recording_started_monotonic = None
            self._recording_started_at_iso = None

        if timer is not None and timer is not asyncio.current_task():
            timer.cancel()
            await asyncio.gather(timer, return_exceptions=True)

        if self._flush_cb is not None:
            await self._flush_cb()

        sample_count = len(h_raw)
        logical_epochs = sample_count // BATCH_SIZE
        sample_duration = round(float(sample_count) / float(SAMPLE_RATE_SPS), 3)
        discard_empty_warmup = (
            sample_count == 0
            and warmup_sec > 0
            and reason in {"stopped_early", "cancelled_warmup"}
        )

        if discard_empty_warmup:
            if db_manager.session_factory is None:
                await db_manager.init()
            assert db_manager.session_factory is not None
            async with db_manager.session_factory() as db:
                acq_session = (
                    await db.execute(
                        select(AcquisitionSession).where(AcquisitionSession.id == session_id)
                    )
                ).scalar_one_or_none()
                if acq_session is not None:
                    await record_audit(
                        db,
                        action="cancel_warmup_recording",
                        resource_type="acquisition_session",
                        resource_id=acq_session.id,
                        patient_id=acq_session.patient_id,
                        purpose="primary_screening",
                        metadata_json={"reason": reason, "warmup_sec": warmup_sec},
                    )
                    await db.delete(acq_session)
                    await db.commit()
            self.last_completed_session_id = None
            self.last_completed_reason = "cancelled_warmup"
            self.last_completed_duration_sec = None
            self.last_completed_validity = None
            self.last_completed_epochs = 0
            self.last_completed_samples = 0
            snap = self.recording_snapshot()
            await self._emit_status("recording_status", snap)
            await self._emit_status("acquisition_status", self.status_snapshot())
            return snap

        final_duration = (
            float(target)
            if (reason == "completed" and target is not None and sample_count >= target * SAMPLE_RATE_SPS)
            else (sample_duration if sample_count > 0 else elapsed)
        )
        validity = "no_epochs" if sample_count == 0 else evaluate_session_validity(final_duration)

        raw_payload_ref: str | None = None
        if sample_count > 0:
            def _serialize_raw_blob() -> str:
                return json.dumps(
                    {
                        "meta": f"session={session_id},continuous=true,n={sample_count}",
                        "raw_only": True,
                        "h_eog_raw": [round(float(v), 4) for v in h_raw],
                        "v_eog_raw": [round(float(v), 4) for v in v_raw],
                    }
                )

            raw_payload_ref = await asyncio.to_thread(_serialize_raw_blob)

        if db_manager.session_factory is None:
            await db_manager.init()
        assert db_manager.session_factory is not None
        async with db_manager.session_factory() as db:
            acq_session = (
                await db.execute(
                    select(AcquisitionSession).where(AcquisitionSession.id == session_id)
                )
            ).scalar_one_or_none()
            if acq_session is not None:
                if raw_payload_ref is not None:
                    db.add(
                        BiopotentialEpoch(
                            session_id=acq_session.id,
                            epoch_index=0,
                            sample_rate_sps=SAMPLE_RATE_SPS,
                            sample_count=sample_count,
                            snr_db=0.0,
                            baseline_drift_uv=0.0,
                            impedance_ok=lead_off_ok,
                            stage1_noise_ratio=0.0,
                            stage2_artifact_flag=False,
                            raw_payload_ref=raw_payload_ref,
                            denoised_summary={
                                "has_waveform": True,
                                "raw_only": True,
                                "is_continuous_raw": True,
                                "analyzed": False,
                            },
                        )
                    )
                acq_session.ended_at = utc_now()
                acq_session.duration_seconds = round(final_duration, 3)
                acq_session.validity_status = validity
                acq_session.lead_off_ok = lead_off_ok
                await record_audit(
                    db,
                    action="complete_timed_recording",
                    resource_type="acquisition_session",
                    resource_id=acq_session.id,
                    patient_id=acq_session.patient_id,
                    purpose="primary_screening",
                    metadata_json={
                        "reason": reason,
                        "duration_seconds": acq_session.duration_seconds,
                        "recorded_samples": sample_count,
                        "recorded_epochs": logical_epochs,
                        "validity_status": validity,
                    },
                )
                await db.commit()

        self.last_completed_session_id = session_id
        self.last_completed_reason = reason
        self.last_completed_duration_sec = round(final_duration, 3)
        self.last_completed_validity = validity
        self.last_completed_epochs = logical_epochs
        self.last_completed_samples = sample_count

        snap = self.recording_snapshot()
        await self._emit_status("recording_status", snap)
        await self._emit_status("acquisition_status", self.status_snapshot())
        return snap

    async def shutdown(self) -> None:
        if self.is_recording:
            await self.stop_recording(reason="server_shutdown")
        await self.disconnect_usb()


acquisition_manager = AcquisitionManager()
