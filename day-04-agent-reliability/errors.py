"""Classify failures without exposing raw SDK messages or request data."""
import json
import logging
from dataclasses import dataclass
from email.utils import parsedate_to_datetime

import httpx2
from google.genai.errors import APIError

TRANSIENT = {429, 500, 502, 503, 504}
logger = logging.getLogger("day04")


@dataclass(frozen=True)
class Failure:
    reason: str
    transient: bool = False
    retry_after: float = 0


def retry_after(value: str, now: float) -> float:
    """Accept delta seconds or an HTTP date. Ignore malformed hints."""
    try:
        value = value.strip()
        if value.isdecimal():
            return float(value)
        date = parsedate_to_datetime(value)
        if date.tzinfo is not None:
            return max(0, date.timestamp() - now)
    except (ValueError, TypeError, OverflowError, OSError):
        pass
    return 0


def classify(error: Exception, now: float) -> Failure:
    if isinstance(error, (TimeoutError, httpx2.TimeoutException)):
        return Failure("timeout", True)
    if isinstance(error, APIError) and isinstance(error.code, int):
        headers = getattr(error.response, "headers", {}) or {}
        hint = headers.get("Retry-After") or headers.get("retry-after") or ""
        return Failure(f"HTTP {error.code}", error.code in TRANSIENT, retry_after(hint, now))
    return Failure("unexpected error")


def log_failure(attempt: int, stage: str, reason: str, delay: float | None = None) -> None:
    logger.warning(json.dumps({
        "attempt": attempt, "stage": stage, "error": reason,
        "retry_seconds": delay,
    }))
