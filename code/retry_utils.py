"""Shared exponential backoff retry utilities (up to 4 retries on HTTP 429 / 503) and Windows-safe atomic JSON writer."""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, TypeVar

import httpx
from google import genai
from google.genai import types

T = TypeVar("T")

MAX_HTTP_RETRIES = 4
DEFAULT_BASE_DELAY = 1.5

_HTTP_402_RE = re.compile(r"(?:^|\b)(?:http\s*402|402\s+resource_exhausted|402\s+payment\s+required)(?:\b|$)", re.I)

_NON_RETRYABLE_PATTERNS = (
    "payment required",
    "prepayment",
    "limit: 0",
    "generaterequestsperday",
    "per day limit exceeded",
    "free-models-per-day",
    "no longer available to new users",
)

_RETRYABLE_PATTERNS = (
    "429",
    "503",
    "504",
    "resource_exhausted",
    "unavailable",
    "too many requests",
    "service unavailable",
    "deadline expired",
    "deadline_exceeded",
    "overloaded",
    "temporarily rate-limited",
)


class ModelQuotaCooldown:
    """Thread-safe tracker placing daily-exhausted or flapping free models on cooldown so pools fail over cleanly."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._until: dict[str, float] = {}

    def is_available(self, model: str) -> bool:
        now = time.monotonic()
        with self._lock:
            exp = self._until.get(model, 0.0)
        return now >= exp

    def mark_cooldown(self, model: str, seconds: float = 90.0) -> None:
        until = time.monotonic() + max(1.0, seconds)
        with self._lock:
            self._until[model] = max(self._until.get(model, 0.0), until)

    def mark_exhausted(self, model: str) -> None:
        self.mark_cooldown(model, seconds=36_000.0)

    def filter_available(self, models: list[str]) -> list[str]:
        avail = [m for m in models if self.is_available(m)]
        return avail if avail else list(models[:1])


MODEL_COOLDOWN = ModelQuotaCooldown()

DEFAULT_MODEL_RPM: dict[str, float] = {
    "gemini-3.5-flash-lite": 13.5,
    "gemini-3.1-flash-lite": 13.5,
    "gemma-4-26b-a4b-it": 13.5,
    "gemini-3.8-flash": 4.2,
    "gemini-3.7-flash": 4.2,
    "gemma-4-31b-it": 4.2,
}


class ModelRateLimiter:
    """Thread-safe per-model RPM pacer reserving future dispatch timestamps without blocking event loops."""

    def __init__(self, rpm_map: dict[str, float] | None = None, default_rpm: float = 10.0) -> None:
        self._lock = threading.Lock()
        self._next_allowed: dict[str, float] = {}
        self._rpm_map = dict(rpm_map) if rpm_map is not None else dict(DEFAULT_MODEL_RPM)
        self._default_rpm = default_rpm

    def interval_for(self, model: str) -> float:
        rpm = self._rpm_map.get(model, self._default_rpm)
        return 60.0 / max(rpm, 0.1)

    async def acquire(self, model: str) -> float:
        interval = self.interval_for(model)
        with self._lock:
            now = time.monotonic()
            prev_next = self._next_allowed.get(model, now)
            reserved = max(now, prev_next)
            self._next_allowed[model] = reserved + interval
        wait_s = max(0.0, reserved - now)
        if wait_s > 0.0:
            await asyncio.sleep(wait_s)
        return wait_s

    def reset(self) -> None:
        with self._lock:
            self._next_allowed.clear()


MODEL_RATE_LIMITER = ModelRateLimiter()


def is_non_retryable_quota_error(message: str, status_code: int | None = None) -> bool:
    """Detect billing / hard daily-quota errors where retrying immediately cannot succeed."""
    if status_code == 402:
        return True
    low = message.lower()
    if _HTTP_402_RE.search(low):
        return True
    return any(tok in low for tok in _NON_RETRYABLE_PATTERNS)


def is_retryable_429_503(exc: BaseException) -> bool:
    """Return True if exc is a transient HTTP 429 / 503 or transport timeout worth retrying."""
    if isinstance(exc, json.JSONDecodeError):
        return False
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    msg = str(exc)
    if is_non_retryable_quota_error(msg, status_code=code if isinstance(code, int) else None):
        return False
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if code in (429, 503):
        return True
    low = msg.lower()
    return any(tok in low for tok in _RETRYABLE_PATTERNS)


async def with_backoff_retries(
    fn: Callable[[], Awaitable[T]],
    *,
    max_retries: int = MAX_HTTP_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY,
    jitter_max: float = 0.4,
) -> T:
    """Execute async callable `fn` with up to `max_retries` exponential backoff retries on 429 / 503."""
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except Exception as exc:
            if attempt >= max_retries or not is_retryable_429_503(exc):
                raise
            delay = base_delay * (2**attempt)
            msg = str(exc)
            m_delay = re.search(
                r"(?:retryDelay['\"]?\s*[:=]\s*['\"]?|retry in )(\d+(?:\.\d+)?)s",
                msg,
                re.I,
            )
            if m_delay:
                try:
                    parsed_d = float(m_delay.group(1))
                    if 0 < parsed_d <= 30.0:
                        delay = max(delay, parsed_d)
                except ValueError:
                    pass
            jitter = random.uniform(0.0, jitter_max) if jitter_max > 0 else 0.0
            await asyncio.sleep(delay + jitter)
    raise RuntimeError("Unreachable retry loop exit")


async def post_with_retries(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    json_payload: dict[str, Any],
    max_retries: int = MAX_HTTP_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY,
    jitter_max: float = 0.3,
) -> httpx.Response:
    """POST JSON with up to `max_retries` exponential backoff retries on HTTP 429 / 503 or transport errors."""
    for attempt in range(max_retries + 1):
        try:
            resp = await client.post(url, headers=headers, json=json_payload)
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt >= max_retries:
                raise
            jitter = random.uniform(0.0, jitter_max) if jitter_max > 0 else 0.0
            await asyncio.sleep(base_delay * (2**attempt) + jitter)
            continue

        if resp.status_code not in (429, 503, 504) or attempt >= max_retries:
            return resp
        if is_non_retryable_quota_error(resp.text, status_code=resp.status_code):
            return resp

        retry_after = resp.headers.get("Retry-After")
        delay = base_delay * (2**attempt)
        if retry_after:
            try:
                parsed_ra = float(retry_after)
                if 0 < parsed_ra <= 30.0:
                    delay = max(delay, parsed_ra)
            except ValueError:
                pass
        jitter = random.uniform(0.0, jitter_max) if jitter_max > 0 else 0.0
        await asyncio.sleep(delay + jitter)

    return resp


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically write JSON with unique temp file and Windows/OneDrive PermissionError retry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    try:
        tmp.write_text(payload, encoding="utf-8", newline="\n")
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.03 * (attempt + 1))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def build_genai_client(api_key: str, timeout_ms: int = 90_000) -> genai.Client:
    """Create a genai.Client with internal SDK retries disabled so outer exponential backoff owns retry count."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
