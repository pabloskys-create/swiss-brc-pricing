"""Phase 4: autocallable products and products the issuer may call."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from brc_pricing import backward, monte_carlo
from brc_pricing import black_scholes as bs
from brc_pricing.product import CallDate, Market, Product

MARKET = Market((0.3,), (0.03,), 0.005)


def product(trigger, dates=(0.25, 0.5, 0.75), kind="continuous"):
    return Product(
        1.0,
        1.0,
        tuple((t, 0.02) for t in (0.25, 0.5, 0.75, 1.0)),
        0.7,
        kind,
        calls=tuple(CallDate(t, t, trigger) for t in dates),
    )


@pytest.mark.parametrize("trigger", [1.0, 1.04, None])
def test_simulation_matches_integration(trigger):
    est = monte_carlo.price(product(trigger), MARKET, n=400_000)
    assert est.contains(backward.price(product(trigger), MARKET), n_sigma=4)


def test_autocall_with_one_date_matches_the_bivariate_normal():
    """One trigger date and a final barrier: every probability is a bivariate normal."""
    p = product(1.0, dates=(0.5,), kind="final")
    r, vol, mu = 0.005, 0.3, MARKET.drifts[0]
    # S_T <= b together with S_{0.5} < 1. Under the share measure the drift gains vol^2.
    rho = np.sqrt(0.5)

    def prob(drift):
        a = (0 - drift * 0.5) / (vol * np.sqrt(0.5))
        c = (np.log(0.7) - drift) / vol
        return multivariate_normal.cdf([a, c], mean=[0, 0], cov=[[1, rho], [rho, 1]]), a

    joint, a = prob(mu)
    joint_s, _ = prob(mu + vol**2)
    p_called = 1 - multivariate_normal.cdf([a], mean=[0], cov=[[1]])
    df = lambda t: np.exp(-r * t)  # noqa: E731
    exact = (
        0.02 * (df(0.25) + df(0.5))
        + p_called * df(0.5)
        + (1 - p_called) * (0.02 * (df(0.75) + df(1)) + df(1))
        - (df(1) * joint - np.exp(-0.03) * joint_s)
    )
    assert backward.price(p, MARKET) == pytest.approx(exact, abs=1e-6)


def test_unreachable_trigger_is_a_plain_brc():
    plain = replace(product(1.0), calls=())
    assert backward.price(product(50.0), MARKET) == pytest.approx(backward.price(plain, MARKET))


def test_issuer_call_never_helps_the_investor():
    plain = replace(product(1.0), calls=())
    for vol in (0.1, 0.3, 0.6):
        m = Market((vol,), (0.03,), 0.005)
        assert backward.price(product(None), m) <= backward.price(plain, m) + 1e-10
        assert backward.price(product(None), m) <= backward.price(product(1.0), m) + 1e-10


def test_plain_brc_through_the_same_code_matches_the_formula():
    plain = replace(product(1.0), calls=())
    coupons = sum(0.02 * np.exp(-0.005 * t) for t in (0.25, 0.5, 0.75, 1.0))
    formula = coupons + np.exp(-0.005) - bs.down_in_put_continuous(1, 1, 0.7, 1, 0.005, 0.03, 0.3)
    assert backward.price(plain, MARKET) == pytest.approx(formula, abs=1e-9)
