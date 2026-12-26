"""Async SQLAlchemy engine management defaulting to local SQLite (WAL + FK cascades)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings, get_settings
from app.db.base import Base

logger = logging.getLogger(__name__)


@event.listens_for(Engine, "connect")
def _configure_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
    """Enforce ON DELETE CASCADE foreign keys, WAL concurrency, and busy timeout on SQLite."""
    module_name = type(dbapi_connection).__module__
    if "sqlite" in module_name:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


def _ensure_sqlite_parent_dir(url: str) -> None:
    """Create parent directory for file-backed SQLite URLs before engine init."""
    if not url.startswith("sqlite") or ":memory:" in url:
        return
    # Format: sqlite+aiosqlite:///./data/eog_frontier.db or sqlite+aiosqlite:///C:/...
    if ":///" in url:
        raw_path = url.split(":///", 1)[1].split("?", 1)[0]
        if raw_path:
            Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


class DatabaseManager:
    """Holds active async SQLAlchemy engine and session factory."""

    def __init__(self) -> None:
        self.engine: AsyncEngine | None = None
        self.session_factory: async_sessionmaker[AsyncSession] | None = None
        self.active_dialect: str = "uninitialized"
        self.using_fallback: bool = False

    async def init(self, settings: Settings | None = None, override_url: str | None = None) -> None:
        """Initialize engine and create tables if needed."""
        cfg = settings or get_settings()
        primary_url = override_url or cfg.database_url
        _ensure_sqlite_parent_dir(primary_url)
        try:
            kwargs: dict[str, Any] = {"future": True}
            if not primary_url.startswith("sqlite"):
                kwargs["pool_pre_ping"] = True
            engine = create_async_engine(primary_url, **kwargs)
            async with engine.begin() as conn:
                await conn.execute(text("SELECT 1"))
                await conn.run_sync(Base.metadata.create_all)
            self.engine = engine
            self.session_factory = async_sessionmaker(engine, expire_on_commit=False)
            self.active_dialect = engine.dialect.name
            self.using_fallback = False
            logger.info("db_initialized dialect=%s fallback=false", self.active_dialect)
            return
        except Exception as exc:
            if override_url is not None or not cfg.allow_sqlite_fallback:
                logger.error("db_init_failed url_scheme=%s error=%s", primary_url.split(":")[0], exc)
                raise
            logger.warning(
                "primary_db_unavailable falling_back_to_sqlite reason=%s",
                type(exc).__name__,
            )

        _ensure_sqlite_parent_dir(cfg.sqlite_fallback_url)
        fallback_engine = create_async_engine(cfg.sqlite_fallback_url, future=True)
        async with fallback_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        self.engine = fallback_engine
        self.session_factory = async_sessionmaker(fallback_engine, expire_on_commit=False)
        self.active_dialect = fallback_engine.dialect.name
        self.using_fallback = True
        logger.info("db_initialized dialect=%s fallback=true", self.active_dialect)

    async def close(self) -> None:
        """Dispose active engine connections."""
        if self.engine is not None:
            await self.engine.dispose()
            self.engine = None
            self.session_factory = None
            self.active_dialect = "closed"

    async def get_session(self) -> AsyncIterator[AsyncSession]:
        """Yield an async database session."""
        if self.session_factory is None:
            await self.init()
        assert self.session_factory is not None
        async with self.session_factory() as session:
            yield session


db_manager = DatabaseManager()


async def get_db() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding an async DB session."""
    async for session in db_manager.get_session():
        yield session
