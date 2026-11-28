"""Rate-limited Bitfinex HTTP client with cross-bucket switch and IP-rotation signaling."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from typing import Any

import httpx

from bfx_lakehouse.catalog import BITFINEX_PUBLIC_API_BASE, RATE_LIMITS, BucketRateSpec


class BucketRateLimitedError(Exception):
    """Raised when an endpoint bucket encounters HTTP 429 / ERR_RATE_LIMIT."""

    def __init__(self, bucket: str, status_code: int, payload: str) -> None:
        self.bucket = bucket
        self.status_code = status_code
        self.payload = payload
        super().__init__(f"Rate limit hit on bucket '{bucket}' (HTTP {status_code}): {payload}")


class RotateIPSignal(Exception):
    """Raised when IP-wide or multi-bucket rate limit occurs; worker should rotate IP."""

    def __init__(self, bucket: str, reason: str) -> None:
        self.bucket = bucket
        self.reason = reason
        super().__init__(f"IP rotation requested after bucket '{bucket}': {reason}")


def _pacing_group(bucket: str) -> str:
    """Group stats1 and funding_stats onto one conservative rate budget."""
    if bucket in {"stats1", "funding_stats"}:
        return "stats_group"
    return bucket


class BitfinexClient:
    """Synchronous HTTP client enforcing per-bucket Bitfinex REST pacing and 429 handling."""

    def __init__(
        self,
        base_url: str = BITFINEX_PUBLIC_API_BASE,
        rate_limits: dict[str, BucketRateSpec] | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout_seconds: float = 20.0,
        max_retries: int = 3,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        jitter_ratio: float = 0.08,
    ) -> None:
        self.rate_limits = rate_limits or RATE_LIMITS
        self.max_retries = max_retries
        self._clock = clock
        self._sleep = sleeper
        self._jitter_ratio = jitter_ratio
        self._last_request_at: dict[str, float] = {}
        self._blocked_groups: set[str] = set()
        self._client = httpx.Client(
            base_url=base_url,
            transport=transport,
            timeout=timeout_seconds,
            headers={"User-Agent": "bfx-vortex-lakehouse/0.1"},
        )

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> BitfinexClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def mark_bucket_blocked(self, bucket: str) -> None:
        """Mark a bucket's pacing group as blocked on the current IP."""
        self._blocked_groups.add(_pacing_group(bucket))

    def is_bucket_blocked(self, bucket: str) -> bool:
        """Return True if the bucket (or its shared pacing group) is marked blocked."""
        return _pacing_group(bucket) in self._blocked_groups

    def _pace(self, bucket: str) -> None:
        group = _pacing_group(bucket)
        spec = self.rate_limits.get(bucket)
        if spec is None or spec.requests_per_min <= 0:
            return
        min_interval = 60.0 / spec.requests_per_min
        now = self._clock()
        last = self._last_request_at.get(group)
        if last is not None:
            wait = (last + min_interval) - now
            if wait > 0:
                jitter = (
                    wait * self._jitter_ratio * random.random()
                    if self._jitter_ratio > 0
                    else 0.0
                )
                self._sleep(wait + jitter)
        self._last_request_at[group] = self._clock()

    @staticmethod
    def _is_rate_limit_response(status_code: int, body_text: str) -> bool:
        if status_code == 429:
            return True
        try:
            parsed = json.loads(body_text)
        except json.JSONDecodeError:
            return status_code >= 400 and body_text.strip().lower() in {
                "err_rate_limit", "ratelimit: error",
            }
        if isinstance(parsed, list) and parsed and parsed[0] == "error":
            code = str(parsed[1]) if len(parsed) > 1 else ""
            msg = str(parsed[2]).lower() if len(parsed) > 2 else ""
            return code == "11010" or "err_rate_limit" in msg or "ratelimit" in msg
        if isinstance(parsed, dict) and parsed.get("error") == "ERR_RATE_LIMIT":
            return True
        return False

    def get_json(self, bucket: str, path: str, params: dict[str, Any] | None = None) -> Any:
        """Execute a rate-paced GET request, switching or requesting IP rotation on 429."""
        group = _pacing_group(bucket)
        if group in self._blocked_groups:
            raise BucketRateLimitedError(bucket, 429, "bucket already marked blocked on this IP")

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._pace(bucket)
            try:
                resp = self._client.get(path, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
                self._sleep(min(8.0, 1.0 * (2**attempt)))
                continue

            text = resp.text
            if self._is_rate_limit_response(resp.status_code, text):
                had_other_blocked = bool(self._blocked_groups - {group})
                self._blocked_groups.add(group)
                if had_other_blocked:
                    raise RotateIPSignal(
                        bucket,
                        f"multi-bucket rate limit (HTTP {resp.status_code}): {text[:200]}",
                    )
                raise BucketRateLimitedError(bucket, resp.status_code, text[:200])

            if resp.status_code >= 500:
                last_exc = httpx.HTTPStatusError(
                    f"Server error {resp.status_code}: {text[:200]}",
                    request=resp.request,
                    response=resp,
                )
                if attempt >= self.max_retries:
                    raise last_exc
                self._sleep(min(8.0, 1.0 * (2**attempt)))
                continue

            resp.raise_for_status()
            try:
                parsed = resp.json()
            except json.JSONDecodeError as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
                self._sleep(min(4.0, 1.0 * (2**attempt)))
                continue
            if isinstance(parsed, list) and parsed and parsed[0] == "error":
                raise httpx.HTTPStatusError(
                    f"Bitfinex API error on {path}: {parsed}",
                    request=resp.request,
                    response=resp,
                )
            return parsed

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Unreachable retry termination")
