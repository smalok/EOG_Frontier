"""Structured JSON-style logging configuration for the backend."""

from __future__ import annotations

import logging
import sys
from datetime import UTC, datetime


class StructuredFormatter(logging.Formatter):
    """Emit concise structured log lines without leaking sensitive payloads."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.now(UTC).isoformat()
        base = f"{ts} level={record.levelname} logger={record.name} msg={record.getMessage()}"
        if record.exc_info:
            base = f"{base} exc={self.formatException(record.exc_info)}"
        return base


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger once with structured formatting."""
    root = logging.getLogger()
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(resolved_level)

    if root.handlers:
        for handler in root.handlers:
            handler.setLevel(resolved_level)
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(resolved_level)
    handler.setFormatter(StructuredFormatter())
    root.addHandler(handler)
