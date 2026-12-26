"""FastAPI + python-socketio ASGI entrypoint for EOG Frontier backend."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import socketio
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import db_manager
from app.realtime.socket_server import (
    bind_acquisition_callbacks,
    flush_pending_persistence,
    sio,
)
from app.realtime.udp_discovery import udp_discovery_responder
from app.realtime.usb_acquisition import acquisition_manager

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize structured logging and database connections on startup."""
    settings = get_settings()
    configure_logging(settings.log_level)
    await db_manager.init(settings)
    bind_acquisition_callbacks()
    await udp_discovery_responder.start(
        discovery_port=settings.discovery_port,
        ws_port=settings.ws_server_port,
    )
    logger.info("startup_complete env=%s db_dialect=%s", settings.environment, db_manager.active_dialect)
    try:
        yield
    finally:
        await udp_discovery_responder.stop()
        await acquisition_manager.shutdown()
        await flush_pending_persistence()
        await db_manager.close()
        logger.info("shutdown_complete")


def create_fastapi_app() -> FastAPI:
    """Build the FastAPI application with standardized error responses."""
    settings = get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Production API for EOG Frontier rural telehealth screening. "
            + settings.safety_notice
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        code = getattr(exc, "error_code", None)
        if not code:
            if exc.status_code == status.HTTP_404_NOT_FOUND:
                code = "NOT_FOUND"
            elif exc.status_code == status.HTTP_403_FORBIDDEN:
                code = "FORBIDDEN"
            elif exc.status_code == status.HTTP_409_CONFLICT:
                code = "CONFLICT"
            else:
                code = f"HTTP_{exc.status_code}"
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": str(exc.detail), "code": code},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first_err = exc.errors()[0] if exc.errors() else {"msg": "Invalid request payload."}
        loc = ".".join(str(part) for part in first_err.get("loc", ()))
        msg = f"{loc}: {first_err.get('msg', 'Validation failed')}" if loc else str(first_err.get("msg"))
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": msg, "code": "VALIDATION_ERROR"},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_server_error type=%s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error.", "code": "INTERNAL_ERROR"},
        )

    app.include_router(api_router)
    return app


fastapi_app = create_fastapi_app()
asgi_app = socketio.ASGIApp(sio, fastapi_app)
