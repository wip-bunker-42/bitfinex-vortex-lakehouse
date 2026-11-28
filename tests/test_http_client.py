import httpx
import pytest

from bfx_lakehouse.catalog import BucketRateSpec
from bfx_lakehouse.http_client import BitfinexClient, BucketRateLimitedError, RotateIPSignal


def test_bucket_switch_then_rotate_ip_on_second_bucket_429() -> None:
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        return httpx.Response(429, json=["error", 11010, "ratelimit: error"])

    client = BitfinexClient(transport=httpx.MockTransport(handler), sleeper=lambda _: None)
    with pytest.raises(BucketRateLimitedError):
        client.get_json("stats1", "/v2/stats1/pos.size:1m:tBTCUSD:long/hist", {"limit": 1})
    assert client.is_bucket_blocked("stats1") is True

    # Second distinct bucket also getting 429 triggers RotateIPSignal (IP-wide block)
    with pytest.raises(RotateIPSignal):
        client.get_json("candles", "/v2/candles/trade:1m:tBTCUSD/hist", {"limit": 1})
    assert len(calls) == 2


def test_retries_transient_5xx_then_succeeds() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, json=[[1609459200000, 1.0]])

    client = BitfinexClient(transport=httpx.MockTransport(handler), sleeper=lambda _: None)
    assert client.get_json("candles", "/v2/candles/trade:1m:tBTCUSD/hist") == [
        [1609459200000, 1.0]
    ]
    assert attempts == 3


def test_token_bucket_paces_requests_within_rate_limit() -> None:
    now = 0.0
    slept: list[float] = []

    def clock() -> float:
        return now

    def sleeper(dt: float) -> None:
        nonlocal now
        slept.append(dt)
        now += dt

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[])

    rates = {"candles": BucketRateSpec("candles", requests_per_min=30.0, max_limit=10000)}
    client = BitfinexClient(
        transport=httpx.MockTransport(handler),
        rate_limits=rates,
        clock=clock,
        sleeper=sleeper,
        jitter_ratio=0.0,
    )
    client.get_json("candles", "/v2/candles/trade:1m:tBTCUSD/hist")
    client.get_json("candles", "/v2/candles/trade:1m:tBTCUSD/hist")
    assert len(slept) == 1
    assert slept[0] == pytest.approx(2.0)


def test_200_ok_containing_11010_timestamp_does_not_trigger_rate_limit() -> None:
    payload = [[1611010020000, 35000.0, 35010.0, 35020.0, 34990.0, 1.5]]

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    client = BitfinexClient(transport=httpx.MockTransport(handler), sleeper=lambda _: None)
    assert client.get_json("candles", "/v2/candles/trade:1m:tBTCUSD/hist") == payload
    assert client.is_bucket_blocked("candles") is False


def test_non_rate_limit_error_array_is_not_classified_as_ip_ban() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json=["error", 10020, "request parameters error"])

    client = BitfinexClient(transport=httpx.MockTransport(handler), sleeper=lambda _: None)
    with pytest.raises(httpx.HTTPStatusError):
        client.get_json("candles", "/v2/candles/trade:1m:tBTCUSD/hist")
    assert client.is_bucket_blocked("candles") is False

    # True 11010 error array on 500/429 or 200 IS rate limit
    def handler_rl(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["error", 11010, "ratelimit: error"])

    client2 = BitfinexClient(transport=httpx.MockTransport(handler_rl), sleeper=lambda _: None)
    with pytest.raises(BucketRateLimitedError):
        client2.get_json("candles", "/v2/candles/trade:1m:tBTCUSD/hist")
