"""SQLAlchemy declarative base and shared helpers."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy.orm import DeclarativeBase


def utc_now() -> datetime:
    """Return timezone-aware current UTC timestamp."""
    return datetime.now(UTC)


def ensure_utc(dt: datetime) -> datetime:
    """Normalize naive (e.g., SQLite round-trip) or offset datetimes to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def new_uuid() -> str:
    """Return a UUID4 string primary key."""
    return str(uuid4())


class Base(DeclarativeBase):
    """Base class for all ORM models."""
