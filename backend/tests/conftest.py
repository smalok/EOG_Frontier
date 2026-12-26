"""Pytest fixtures configuring an isolated temporary async SQLite database."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.db.session import db_manager
from app.main import fastapi_app


@pytest.fixture()
def test_db_path(tmp_path: Path) -> Iterator[Path]:
    """Initialize a fresh temporary SQLite async DB per test."""
    db_file = tmp_path / "test_eog.db"
    url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    settings = Settings(
        database_url=url,
        allow_sqlite_fallback=False,
        environment="test",
        model_device="cpu",
    )
    # Run async init before TestClient starts so tables exist without probing Postgres.
    asyncio.run(db_manager.init(settings=settings, override_url=url))
    try:
        yield db_file
    finally:
        asyncio.run(db_manager.close())


@pytest.fixture()
def client(test_db_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Return a TestClient wired directly to fastapi_app using the temp SQLite DB."""
    url = f"sqlite+aiosqlite:///{test_db_path.as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("ALLOW_SQLITE_FALLBACK", "false")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("MODEL_DEVICE", "cpu")

    from app.core.config import get_settings

    get_settings.cache_clear()
    try:
        with TestClient(fastapi_app) as test_client:
            yield test_client
    finally:
        get_settings.cache_clear()
