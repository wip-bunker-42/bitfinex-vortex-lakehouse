from bfx_lakehouse.catalog import (
    FUNDING_AGGREGATIONS,
    FUNDING_CURRENCIES,
    PAIR_CREDITS_COMBINATIONS,
    RATE_LIMITS,
    START_2021_MS,
    TRADING_PAIRS,
    is_futures_symbol,
    symbol_to_slug,
)


def test_catalog_counts_and_spot_only_udcust() -> None:
    assert START_2021_MS == 1609459200000
    assert len(TRADING_PAIRS) == 12
    by_sym = {p.symbol: p for p in TRADING_PAIRS}
    assert "tUDCUST" in by_sym
    assert by_sym["tUDCUST"].margin_eligible is False
    assert sum(1 for p in TRADING_PAIRS if p.margin_eligible) == 11
    assert symbol_to_slug("tXAUT:UST") == "tXAUT_UST"
    assert len(FUNDING_CURRENCIES) == 8
    assert len(FUNDING_AGGREGATIONS) == 2
    assert len(PAIR_CREDITS_COMBINATIONS) == 22
    assert all(sym != "tUDCUST" for _, sym in PAIR_CREDITS_COMBINATIONS)


def test_is_futures_symbol_filters_f0_and_futures_set() -> None:
    assert is_futures_symbol("tBTCF0:USTF0") is True
    assert is_futures_symbol("tETHF0:BTCF0") is True
    assert is_futures_symbol("tBTCUSD") is False
    assert is_futures_symbol("tCUSTOM_DERIV", {"tCUSTOM_DERIV"}) is True
    assert RATE_LIMITS["liquidations"].max_limit == 500
    assert RATE_LIMITS["funding_stats"].max_limit == 250
