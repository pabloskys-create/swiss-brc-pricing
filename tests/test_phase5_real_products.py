"""Phase 5: the extracted term sheets, the inputs from past prices and the margin."""

import numpy as np
import pandas as pd
import pytest

from brc_pricing import history, margin, terms
from brc_pricing.product import Market, Product

TERMS, SHARES = terms.load_terms(), terms.load_underlyings()
ISINS = list(TERMS.index)


def isin_checksum_ok(isin: str) -> bool:
    digits = "".join(str(int(ch, 36)) for ch in isin)
    total = 0
    for i, d in enumerate(reversed(digits)):
        v = int(d) * (2 if i % 2 else 1)
        total += v // 10 + v % 10
    return total % 10 == 0


@pytest.mark.parametrize("isin", ISINS)
def test_term_sheet_is_consistent(isin):
    assert terms.audit(TERMS.loc[isin], SHARES[isin]) == []


@pytest.mark.parametrize("isin", ISINS)
def test_isin_check_digits(isin):
    codes = [isin, *SHARES[isin].underlying_isin.dropna()]
    assert all(isin_checksum_ok(c) for c in codes), codes


@pytest.mark.parametrize(
    "column, value",
    [
        ("barrier_pct", 60.0),
        ("coupon_pa_pct", 16.0),
        ("denomination", 5000),
        ("redemption_date", pd.Timestamp("2027-02-01")),
    ],
)
def test_audit_catches_typical_extraction_errors(column, value):
    row = TERMS.loc["CH1512001905"].copy()
    row[column] = value
    assert terms.audit(row, SHARES["CH1512001905"])


def test_every_product_can_be_built_and_priced():
    for isin in ISINS:
        product = terms.to_product(TERMS.loc[isin], len(SHARES[isin]))
        n = product.n_assets
        corr = None if n == 1 else np.full((n, n), 0.5) + 0.5 * np.eye(n)
        market = Market((0.3,) * n, (0.02,) * n, corr=corr)
        assert 0.7 < margin.fair_value(product, market, n=5_000) < 1.15


def test_thirty_360_day_count():
    d = pd.Timestamp
    assert terms.days_30_360(d("2026-02-25"), d("2027-03-01")) == 366  # printed in the Vontobel PDF
    assert terms.days_30_360(d("2026-01-31"), d("2026-02-28")) == 28


def test_break_even_volatility_gives_zero_margin():
    product = Product(1.0, 1.0, ((1.0, 0.06),), 0.7, issue_price=0.99)
    market = Market((0.3,), (0.01,))
    vol = margin.break_even_vol(product, market)
    at_solution = margin.implied_margin(product, market.with_vols((vol,)))
    assert at_solution == pytest.approx(0, abs=1e-4)
    assert margin.margin_vega(product, market) > 0


def test_historical_volatility_recovers_the_true_one_without_looking_ahead():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2015-01-01", periods=5001)
    returns = rng.normal(0, 0.25 / np.sqrt(252), 5000)
    prices = pd.Series(100 * np.exp(np.r_[0, returns.cumsum()]), index=days)
    fixing = days[4500]
    assert history.historical_vol(prices, fixing, 4000) == pytest.approx(0.25, rel=0.03)
    changed = prices.copy()
    changed[changed.index >= fixing] *= 5
    assert history.historical_vol(changed, fixing) == history.historical_vol(prices, fixing)
    with pytest.raises(ValueError):
        history.historical_vol(prices, days[100])


def test_trailing_dividend_yield_ignores_old_and_future_payments():
    paid = pd.Series(
        [9.0, 2.0, 9.0], index=pd.to_datetime(["2024-01-01", "2025-06-01", "2026-06-01"])
    )
    assert history.trailing_dividend_yield(paid, pd.Timestamp("2026-01-01"), 100) == 0.02
