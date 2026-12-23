"""API authentication, rate limiting, and sensitive log redaction."""

from __future__ import annotations

import secrets
import time
from collections import defaultdict, deque
from typing import Deque

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import Settings, get_settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

# Simple sliding-window in-memory rate limiter (Redis-backed in distributed setups)
_request_windows: dict[str, Deque[float]] = defaultdict(deque)


def verify_api_key(
    request: Request,
    provided_key: str | None = Security(api_key_header),
    settings: Settings = Depends(get_settings),
) -> str:
    """Validate API key using constant-time comparison."""
    if not settings.require_api_key:
        return "anonymous"

    # Allow Bearer token as alternative header for convenience
    candidate = provided_key
    if not candidate:
        auth = request.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            candidate = auth[7:].strip()

    if not candidate:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": "MISSING_API_KEY",
                "message": "Provide a valid API key via the X-API-Key header.",
            },
        )

    valid_keys = settings.api_key_set
    if not any(secrets.compare_digest(candidate, valid) for valid in valid_keys):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "INVALID_API_KEY",
                "message": "The provided API key is not recognized.",
            },
        )

    return candidate


def enforce_rate_limit(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> None:
    """Enforce configurable per-client request rate limit."""
    limit = settings.rate_limit_per_minute
    if limit <= 0:
        return

    client_ip = request.client.host if request.client else "local"
    now = time.monotonic()
    window = _request_windows[client_ip]
    cutoff = now - 60.0
    while window and window[0] < cutoff:
        window.popleft()

    if len(window) >= limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "code": "RATE_LIMIT_EXCEEDED",
                "message": f"Rate limit of {limit} requests/minute exceeded.",
            },
        )
    window.append(now)


SENSITIVE_KEYS = {"password", "secret", "token", "api_key", "authorization", "ssn", "credit_card"}


def redact_sensitive(data: dict) -> dict:
    """Redact sensitive keys before writing to structured logs."""
    cleaned = {}
    for k, v in data.items():
        if any(s in str(k).lower() for s in SENSITIVE_KEYS):
            cleaned[k] = "***REDACTED***"
        elif isinstance(v, dict):
            cleaned[k] = redact_sensitive(v)
        else:
            cleaned[k] = v
    return cleaned
