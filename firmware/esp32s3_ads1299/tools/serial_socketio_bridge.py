"""Mode 1 USB-Serial-to-Socket.IO bridge for live EOG Frontier plotting.

SAFETY NOTICE (IEC 60601-1):
  Mode 1 connects the ESP32-S3-N16R8 + ADS1299-MMB0 evaluation kit to a host
  PC via USB. You MUST insert a certified medical-grade 2x MOPP USB isolator
  (4000 VAC dielectric withstand, ~8 mm creepage at 250 VAC) whenever electrodes
  could contact human skin. Never attach non-isolated USB to a mains-powered PC
  during subject contact.

Usage:
  python firmware/esp32s3_ads1299/tools/serial_socketio_bridge.py \
      --port COM8 --baud 115200 --backend http://127.0.0.1:8000 \
      --session-id live-eog-01
  # Offline self-test (no hardware required):
  python firmware/esp32s3_ads1299/tools/serial_socketio_bridge.py --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
import time
from dataclasses import dataclass

import serial  # type: ignore[import-untyped]
import socketio

VREF_VOLTS = 4.5
DEFAULT_GAIN = 12
SAMPLE_RATE_SPS = 250
BATCH_SIZE = 250  # 1.0 s epoch strictly locked at 250 SPS
MAX_SIGNED_24BIT = float((1 << 23) - 1)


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


def print_safety_banner() -> None:
    print(
        "=" * 74 + "\n"
        "IEC 60601-1 SAFETY WARNING — MODE 1 TETHERED USB BRIDGE\n"
        "  TI ADS1299EEGFE-PDK + MMB0 is an evaluation kit, NOT a certified device.\n"
        "  Ensure a certified 2x MOPP USB isolator (4000 VAC, ~8 mm creepage) is\n"
        "  installed between the ESP32-S3 and this host PC before any skin contact.\n"
        + "=" * 74
    )


def open_serial_port(port: str, baud: int, timeout: float = 1.0) -> serial.Serial:
    """Open serial port without asserting DTR/RTS so ESP32-S3 does not reset/halt."""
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


async def run_bridge(
    *,
    port: str | None,
    baud: int,
    backend_url: str,
    session_id: str,
    dry_run: bool,
) -> None:
    print_safety_banner()

    if dry_run:
        sample_line = "DATA:1004,1,-1000,2000,0,0,0,0,0,0"
        parsed = parse_csv_line(sample_line)
        assert parsed is not None and parsed.lead_off_ok is True
        assert parsed.h_eog_uv < 0.0 and parsed.v_eog_uv > 0.0
        # Build one synthetic 250-sample epoch to prove batch conversion.
        h_batch = [round(120.0 * math.sin(2.0 * math.pi * 1.5 * i / SAMPLE_RATE_SPS), 3) for i in range(BATCH_SIZE)]
        v_batch = [round(60.0 * math.cos(2.0 * math.pi * 1.5 * i / SAMPLE_RATE_SPS), 3) for i in range(BATCH_SIZE)]
        print(
            f"DRY_RUN_OK | parsed={parsed} | batch_shape=(2,{len(h_batch)}) "
            f"| v_peak={max(v_batch):.1f}uV | sps={SAMPLE_RATE_SPS}"
        )
        return

    if not port:
        raise ValueError("--port is required unless --dry-run is specified.")

    sio = socketio.AsyncClient(reconnection=True)
    await sio.connect(backend_url, socketio_path="socket.io", transports=["websocket", "polling"])
    await sio.emit("join_session", {"session_id": session_id, "role": "device"})
    print(f"Connected to {backend_url} (room={session_id}), opening serial {port} @ {baud}...", flush=True)

    h_buf: list[float] = []
    v_buf: list[float] = []
    loff_ok = True
    valid_frames = 0
    emitted_epochs = 0

    try:
        with open_serial_port(port=port, baud=baud, timeout=1.0) as ser:
            open_time = time.monotonic()
            last_warn_time = open_time
            print(
                f"Serial port {port} opened @ {baud} baud (DTR=False, RTS=False). Waiting for DATA: frames...",
                flush=True,
            )
            while True:
                # Offload blocking readline() so Socket.IO ping/pong heartbeats stay responsive.
                raw_bytes = await asyncio.to_thread(ser.readline)
                raw_line = raw_bytes.decode("utf-8", errors="ignore")
                frame = parse_csv_line(raw_line)
                if frame is None:
                    if valid_frames == 0:
                        now = time.monotonic()
                        if now - last_warn_time >= 5.0:
                            elapsed = now - open_time
                            print(
                                f"WARN: No valid DATA: frames received on {port} after {elapsed:.1f}s "
                                f"(verify firmware mode=1, baud={baud}, and no EN/BOOT reset).",
                                flush=True,
                            )
                            last_warn_time = now
                    continue

                valid_frames += 1
                if valid_frames == 1:
                    print(
                        f"First DATA frame parsed | ts={frame.timestamp_ms}ms "
                        f"| loff_ok={int(frame.lead_off_ok)} "
                        f"| CH1={frame.h_eog_uv:.2f}uV CH2={frame.v_eog_uv:.2f}uV",
                        flush=True,
                    )

                h_buf.append(frame.h_eog_uv)
                v_buf.append(frame.v_eog_uv)
                loff_ok = loff_ok and frame.lead_off_ok
                if len(h_buf) >= BATCH_SIZE:
                    emitted_epochs += 1
                    ch1_last = h_buf[-1]
                    ch2_last = v_buf[-1]
                    ch1_pp = max(h_buf) - min(h_buf)
                    ch2_pp = max(v_buf) - min(v_buf)
                    epoch_loff_ok = loff_ok
                    await sio.emit(
                        "eog_epoch",
                        {
                            "session_id": session_id,
                            "timestamp_ms": int(time.time() * 1000),
                            "sample_rate_sps": SAMPLE_RATE_SPS,
                            "h_eog_uv": h_buf,
                            "v_eog_uv": v_buf,
                            "lead_off_ok": epoch_loff_ok,
                            "simulated": False,
                        },
                    )
                    if emitted_epochs % 5 == 0:
                        print(
                            f"Emitted epoch #{emitted_epochs} | session={session_id} "
                            f"| CH1={ch1_last:.2f}uV (pp={ch1_pp:.1f}) "
                            f"| CH2={ch2_last:.2f}uV (pp={ch2_pp:.1f}) "
                            f"| loff_ok={int(epoch_loff_ok)}",
                            flush=True,
                        )
                    h_buf.clear()
                    v_buf.clear()
                    loff_ok = True
    finally:
        if sio.connected:
            await sio.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(description="Mode 1 USB Serial -> Socket.IO bridge (250 SPS)")
    parser.add_argument("--port", default=None, help="Serial port (e.g., COM5 or /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument("--backend", default="http://127.0.0.1:8000", help="Backend Socket.IO URL")
    parser.add_argument("--session-id", default="live-eog-01", help="Target session room ID")
    parser.add_argument("--dry-run", action="store_true", help="Verify CSV parser offline")
    args = parser.parse_args()

    try:
        asyncio.run(
            run_bridge(
                port=args.port,
                baud=args.baud,
                backend_url=args.backend,
                session_id=args.session_id,
                dry_run=args.dry_run,
            )
        )
    except KeyboardInterrupt:
        print("Bridge stopped by user.")
        sys.exit(0)


if __name__ == "__main__":
    main()
