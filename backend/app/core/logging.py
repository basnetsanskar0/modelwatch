"""Structured JSON-friendly logging with automatic sensitive token redaction."""

from __future__ import annotations

import logging
import re

from app.core.config import get_settings

_SECRET_PATTERN = re.compile(
    r"(api[_-]?key|authorization|bearer|secret|password|token)\s*[:=]\s*([^\s,;\"']+)",
    re.IGNORECASE,
)


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _SECRET_PATTERN.sub(r"\1=***REDACTED***", record.msg)
        return True


def configure_logging() -> logging.Logger:
    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    root = logging.getLogger()
    root.addFilter(RedactingFilter())
    return logging.getLogger("modelwatch")
