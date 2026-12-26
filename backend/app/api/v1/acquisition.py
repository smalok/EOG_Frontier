"""Direct USB serial acquisition, Mode 2 Wi-Fi coordination, and timed recording APIs."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.realtime.usb_acquisition import (
    ALLOWED_RECORDING_DURATIONS,
    acquisition_manager,
    list_usb_ports,
)

router = APIRouter(prefix="/acquisition", tags=["acquisition"])


class UsbConnectRequest(BaseModel):
    port: str = Field(min_length=1, max_length=128)
    baud: int = Field(default=115200, ge=9600, le=2000000)
    session_id: str = Field(default="live-eog-01", min_length=1, max_length=36)


class AcquisitionModeRequest(BaseModel):
    mode: Literal["mode1_usb", "mode2_wifi"]


class PreviewToggleRequest(BaseModel):
    enabled: bool


class RecordingStartRequest(BaseModel):
    patient_id: str = Field(min_length=1, max_length=36)
    duration_sec: int = Field(ge=30, le=240)
    mode: Literal["mode1_usb", "mode2_wifi"]
    session_id: str | None = Field(default=None, max_length=36)
    warmup_sec: int = Field(default=0, ge=0, le=5)


@router.get("/usb/ports")
async def get_usb_ports() -> dict[str, Any]:
    """List detected host serial ports, flagging likely CP210x / ESP32-S3 adapters."""
    ports = list_usb_ports()
    return {"ports": ports, "count": len(ports)}


@router.post("/usb/connect")
async def connect_usb(payload: UsbConnectRequest) -> dict[str, Any]:
    """Open the ESP32-S3 USB serial port directly inside the backend process."""
    try:
        return await acquisition_manager.connect_usb(
            port=payload.port,
            baud=payload.baud,
            session_id=payload.session_id,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Could not open serial port {payload.port}: {exc}",
        ) from exc


@router.post("/usb/disconnect")
async def disconnect_usb() -> dict[str, Any]:
    """Cleanly close the active USB serial port so PlatformIO or other tools can reuse it."""
    return await acquisition_manager.disconnect_usb()


@router.get("/status")
async def get_acquisition_status() -> dict[str, Any]:
    """Return active transport mode, USB/Wi-Fi connectivity, LAN WS URLs, and recording state."""
    return acquisition_manager.status_snapshot()


@router.post("/mode")
async def set_acquisition_mode(payload: AcquisitionModeRequest) -> dict[str, Any]:
    """Switch cleanly between mode1_usb and mode2_wifi (disconnects USB on Wi-Fi switch)."""
    try:
        return await acquisition_manager.switch_mode(payload.mode)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc


@router.post("/preview")
async def set_preview_mode(payload: PreviewToggleRequest) -> dict[str, Any]:
    """Enable or pause optional live raw oscilloscope preview (OFF by default on connect)."""
    try:
        return await acquisition_manager.set_preview_enabled(payload.enabled)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/recording/start")
async def start_timed_recording(
    payload: RecordingStartRequest,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Start a timed EOG recording session (30s, 60s, 120s, 180s, or 240s)."""
    if payload.duration_sec not in ALLOWED_RECORDING_DURATIONS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"duration_sec must be one of {list(ALLOWED_RECORDING_DURATIONS)}.",
        )
    try:
        rec = await acquisition_manager.start_recording(
            db,
            patient_id=payload.patient_id,
            duration_sec=payload.duration_sec,
            mode=payload.mode,
            preview_session_id=payload.session_id,
            warmup_sec=payload.warmup_sec,
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    return rec


@router.post("/recording/stop")
async def stop_timed_recording() -> dict[str, Any]:
    """Stop an active timed recording session early and finalize its metadata."""
    return await acquisition_manager.stop_recording(reason="stopped_early")
