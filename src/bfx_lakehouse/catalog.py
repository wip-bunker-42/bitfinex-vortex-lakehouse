"""Canonical Bitfinex symbols, funding currencies, rate limits, and naming helpers."""

from __future__ import annotations

from dataclasses import dataclass

START_2021_MS = 1609459200000  # 2021-01-01T00:00:00Z
BITFINEX_PUBLIC_API_BASE = "https://api-pub.bitfinex.com"


@dataclass(frozen=True, slots=True)
class PairSpec:
    """Canonical specification for a target Bitfinex trading pair."""

    user_name: str
    symbol: str
    slug: str
    base: str
    quote: str
    margin_eligible: bool


@dataclass(frozen=True, slots=True)
class FundingAggSpec:
    """Aggregation profile for 1m Bitfinex funding interest rate candles."""

    slug: str
    key_suffix: str


@dataclass(frozen=True, slots=True)
class BucketRateSpec:
    """Proactive per-IP rate-limit budget for an endpoint family."""

    bucket: str
    requests_per_min: float
    max_limit: int


def symbol_to_slug(symbol: str) -> str:
    """Convert Bitfinex symbol (e.g. tXAUT:UST) to filesystem-safe slug."""
    return symbol.replace(":", "_").replace("/", "_")


TRADING_PAIRS: tuple[PairSpec, ...] = (
    PairSpec("BTCUSD", "tBTCUSD", "tBTCUSD", "BTC", "USD", True),
    PairSpec("BTCUST", "tBTCUST", "tBTCUST", "BTC", "UST", True),
    PairSpec("ETHUSD", "tETHUSD", "tETHUSD", "ETH", "USD", True),
    PairSpec("SOLUST", "tSOLUST", "tSOLUST", "SOL", "UST", True),
    PairSpec("XRPUSD", "tXRPUSD", "tXRPUSD", "XRP", "USD", True),
    PairSpec("XAUT:UST", "tXAUT:UST", "tXAUT_UST", "XAUT", "UST", True),
    PairSpec("ETHUST", "tETHUST", "tETHUST", "ETH", "UST", True),
    PairSpec("USTUSD", "tUSTUSD", "tUSTUSD", "UST", "USD", True),
    PairSpec("ETH/BTC", "tETHBTC", "tETHBTC", "ETH", "BTC", True),
    PairSpec("XMR/USDT", "tXMRUST", "tXMRUST", "XMR", "UST", True),
    PairSpec("UDC/USDT:", "tUDCUST", "tUDCUST", "UDC", "UST", False),
    PairSpec("SOLBTC", "tSOLBTC", "tSOLBTC", "SOL", "BTC", True),
)

TARGET_PAIR_SYMBOLS: frozenset[str] = frozenset(pair.symbol for pair in TRADING_PAIRS)

FUNDING_CURRENCIES: tuple[str, ...] = (
    "fUSD",
    "fUST",
    "fBTC",
    "fETH",
    "fSOL",
    "fXRP",
    "fXAUT",
    "fXMR",
)

FUNDING_AGGREGATIONS: tuple[FundingAggSpec, ...] = (
    FundingAggSpec("a30_p2_p30", "a30:p2:p30"),
    FundingAggSpec("a120_p2_p120", "a120:p2:p120"),
)

PAIR_CREDITS_COMBINATIONS: tuple[tuple[str, str], ...] = tuple(
    (f"f{side_currency}", pair.symbol)
    for pair in TRADING_PAIRS
    if pair.margin_eligible
    for side_currency in (pair.quote, pair.base)
)

HEARTBEAT_CANDLE_SYMBOLS: tuple[str, ...] = (
    "tBTCUSD",
    "tETHUSD",
    "tBTCUST",
    "tETHUST",
    "tXRPUSD",
)

HEARTBEAT_STATS1_KEYS: tuple[str, ...] = (
    "pos.size:1m:tBTCUSD:long",
    "pos.size:1m:tBTCUSD:short",
    "funding.size:1m:fUSD",
    "credits.size:1m:fUSD",
)

RATE_LIMITS: dict[str, BucketRateSpec] = {
    "candles": BucketRateSpec("candles", requests_per_min=26.0, max_limit=10000),
    "stats1": BucketRateSpec("stats1", requests_per_min=12.0, max_limit=10000),
    "funding_stats": BucketRateSpec("funding_stats", requests_per_min=12.0, max_limit=250),
    "liquidations": BucketRateSpec("liquidations", requests_per_min=2.6, max_limit=500),
    "conf": BucketRateSpec("conf", requests_per_min=30.0, max_limit=10000),
}


def is_futures_symbol(symbol: str, futures_set: set[str] | frozenset[str] | None = None) -> bool:
    """Return True if symbol belongs to Bitfinex derivatives/futures contracts."""
    if futures_set and symbol in futures_set:
        return True
    core = symbol[1:] if symbol.startswith("t") else symbol
    parts = core.split(":")
    return any(part.endswith("F0") for part in parts)
