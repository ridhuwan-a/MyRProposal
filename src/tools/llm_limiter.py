"""Thread-safe per-API-key LLM rate limiter to prevent free-tier RPM/TPM bursts."""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any

_LIMITER_LOCK = threading.Lock()
_LAST_CALL_BY_BUCKET: dict[str, float] = {}


def _is_live_chat_model(llm: Any) -> bool:
    """Return True for real LangChain chat models; False for unit-test mock objects."""
    if llm is None:
        return False
    if hasattr(llm, "_llm_type"):
        return True
    inner = getattr(llm, "_inner", None)
    return inner is not None and hasattr(inner, "_llm_type")


def _extract_key_bucket(llm: Any) -> str:
    """Derive an anonymized SHA-256 bucket ID per provider + API key without storing raw secrets."""
    target = getattr(llm, "_inner", llm)
    provider = getattr(target, "_llm_type", type(target).__name__)
    raw_secret = ""
    for attr in ("google_api_key", "openai_api_key", "anthropic_api_key", "api_key"):
        val = getattr(target, attr, None)
        if val is None:
            continue
        if hasattr(val, "get_secret_value"):
            try:
                raw_secret = str(val.get_secret_value() or "")
            except Exception:
                raw_secret = ""
        elif isinstance(val, str):
            raw_secret = val
        if raw_secret:
            break

    digest = hashlib.sha256(f"{provider}:{raw_secret}".encode("utf-8")).hexdigest()[:16]
    return f"{provider}:{digest}"


def respect_llm_rate_limit(llm: Any, *, min_interval_seconds: float = 1.25) -> None:
    """Pace consecutive calls on the same API key bucket; zero delay on offline mock LLMs."""
    if min_interval_seconds <= 0 or not _is_live_chat_model(llm):
        return

    bucket = _extract_key_bucket(llm)
    sleep_for = 0.0
    with _LIMITER_LOCK:
        now = time.monotonic()
        prev = _LAST_CALL_BY_BUCKET.get(bucket, 0.0)
        elapsed = now - prev
        if prev > 0.0 and elapsed < min_interval_seconds:
            sleep_for = min_interval_seconds - elapsed
            _LAST_CALL_BY_BUCKET[bucket] = now + sleep_for
        else:
            _LAST_CALL_BY_BUCKET[bucket] = now

    if sleep_for > 0.0:
        time.sleep(sleep_for)
