"""Telemetry drift snapshots and ADS1299 27-byte frame decoder endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ModelDriftMetric
from app.db.session import get_db
from app.schemas.clinical import (
    DecodeFrameRequest,
    DecodeFrameResponse,
    DriftMetricResponse,
)
from app.services.ml_service import ml_service

router = APIRouter(prefix="/telemetry", tags=["telemetry"])


@router.get("/drift", response_model=list[DriftMetricResponse])
async def get_drift_metrics(
    db: AsyncSession = Depends(get_db),
) -> list[DriftMetricResponse]:
    """Return persisted post-deployment drift and SNR monitoring snapshots (empty if none exist)."""
    rows = list(
        (
            await db.execute(
                select(ModelDriftMetric).order_by(ModelDriftMetric.window_end.desc()).limit(20)
            )
        )
        .scalars()
        .all()
    )
    return [DriftMetricResponse.model_validate(r) for r in rows]


@router.post("/decode-frame", response_model=DecodeFrameResponse)
async def decode_ads1299_frame(payload: DecodeFrameRequest) -> DecodeFrameResponse:
    """Validate and decode a hex or base64 27-byte ADS1299 SPI frame."""
    try:
        frame = ml_service.decode_frame(
            hex_frame=payload.hex_frame,
            base64_frame=payload.base64_frame,
            gain=payload.gain,
            sample_rate_sps=payload.sample_rate_sps,
            vref_volts=payload.vref_volts,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc

    return DecodeFrameResponse(
        status_word_hex=f"0x{frame.status_word:06X}",
        lead_off_p_mask=frame.loff_statp,
        lead_off_n_mask=frame.loff_statn,
        lead_off_ok=frame.lead_off_ok,
        raw_counts=frame.channels_raw,
        channels_uv=[round(v, 4) for v in frame.channels_uv],
        h_eog_uv=round(frame.h_eog_uv, 4),
        v_eog_uv=round(frame.v_eog_uv, 4),
        sample_rate_sps=frame.sample_rate_sps,
        byte_length=27,
    )
