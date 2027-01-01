"""Map Gemini and transport exceptions to useful messages without leaking data."""

import re
from typing import Any

from google.genai.errors import APIError

_HTTP_HINTS = {
    400: "Gemini rejected the request. Check its JSON schema and request fields.",
    403: "Gemini denied access. Check API permissions and project settings.",
    404: "Gemini could not find the requested model or endpoint.",
    429: "Gemini rate limit or quota was reached. Retry later or check quota.",
    500: "Gemini reported an internal server error. Retry later.",
}


def _safe_text(value: Any, limit: int = 320) -> str:
    """Keep diagnostic text short and redact common credential formats."""
    if not isinstance(value, str):
        return ""
    text = " ".join(value.split())
    text = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[redacted key]", text)
    text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]+=*", r"\1[redacted]", text)
    text = re.sub(r"(?i)(api[_ -]?key\s*[:=]\s*)[^\s,;]+", r"\1[redacted]", text)
    return text[:limit]


def _provider_reasons(details: Any) -> list[str]:
    """Expose only bounded reason/domain labels, never arbitrary error payloads."""
    if not isinstance(details, dict):
        return []
    error_body = details.get("error")
    candidates = [details, error_body]
    for parent in (details, error_body):
        nested = parent.get("details") if isinstance(parent, dict) else None
        if isinstance(nested, list):
            candidates.extend(nested)
    labels = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        for key in ("reason", "domain"):
            value = item.get(key)
            safe = _safe_text(value, 80)
            if safe and safe not in labels:
                labels.append(safe)
    return labels[:4]


def describe_failure(stage: str, error: Exception) -> str:
    """Return stage, HTTP status, safe provider message, and actionable hint."""
    if isinstance(error, APIError):
        code = int(error.code or 0)
        provider_status = _safe_text(getattr(error, "status", None), 80)
        provider_message = _safe_text(getattr(error, "message", None))
        reasons = _provider_reasons(getattr(error, "details", None))
        parts = [f"{stage} failed (HTTP {code})"]
        if provider_status:
            parts[0] += f" {provider_status}"
        parts.append(_HTTP_HINTS.get(code, "Gemini API request failed.").rstrip("."))
        if provider_message:
            parts.append(f"Provider: {provider_message}")
        if reasons:
            parts.append("Provider reason: " + ", ".join(reasons))
        return ". ".join(parts)

    name = type(error).__name__
    lowered = name.casefold()
    if isinstance(error, (ConnectionError, TimeoutError, OSError)) or any(
        marker in lowered for marker in ("timeout", "connecterror", "networkerror", "readerror", "writeerror")
    ):
        return f"{stage} failed: network or timeout error ({name}). Check the connection and retry."
    return f"{stage} failed ({name}). Check Gemini configuration and retry."
