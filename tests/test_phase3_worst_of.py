"""Phase 3: several correlated shares, where the worst one decides."""

import numpy as np
import pytest
from scipy.stats import norm

from brc_pricing import backward, monte_carlo
from brc_pricing.product import Market, Product
from brc_pricing.simulation import correlated_normals

T, VOLS, B = 1.0, (0.25, 0.40), 0.65


def product(n=2, kind="final"):
    return Product(T, T, ((T, 0.05),), B, kind, n_assets=n)


def market(rho, vols=VOLS):
    n = len(vols)
    corr = np.full((n, n), rho) + (1 - rho) * np.eye(n)
    return Market(vols, (0.02,) * n, 0.01, corr=corr)


def worst_of_two_by_integration(rho):
    """Same payoff without simulation.

    P(both shares end above x) is a one-dimensional integral over the common normal factor.
    The capital repaid follows from integrating that survival probability.
    """
    m = market(rho)
    gx, gw = np.polynomial.legendre.leggauss(200)
    sd = np.asarray(VOLS) * np.sqrt(T)

    def survival(x):
        a = (np.log(x) - m.drifts * T) / sd
        # Integrate the first normal only above its own threshold.
        lo = max(a[0], -8.5)
        v = lo + (8.5 - lo) * (gx + 1) / 2
        wv = (8.5 - lo) / 2 * gw
        inner = norm.cdf((rho * v - a[1]) / np.sqrt(1 - rho**2))
        return float(np.sum(wv * norm.pdf(v) * inner))

    # E[worst; worst <= B] = integral_0^B P(worst > x) dx - B P(worst > B)
    x = B * (gx + 1) / 2
    below = np.sum(B / 2 * gw * np.array([survival(v) for v in np.maximum(x, 1e-9)]))
    p_above = survival(B)
    capital = p_above + below - B * p_above
    return float(np.exp(-0.01 * T) * (0.05 + capital))


def test_cholesky_reproduces_the_correlation():
    corr = np.array([[1, 0.6, 0.2], [0.6, 1, 0.4], [0.2, 0.4, 1]])
    z = correlated_normals(corr, 400_000, np.random.default_rng(0))
    assert np.allclose(np.corrcoef(z.T), corr, atol=0.01)
    assert np.allclose(z.std(axis=0), 1, atol=0.01)


@pytest.mark.parametrize("rho", [-0.3, 0.0, 0.5, 0.9])
def test_two_shares_match_numerical_integration(rho):
    est = monte_carlo.price(product(), market(rho), n=400_000)
    assert est.contains(worst_of_two_by_integration(rho), n_sigma=4)


def test_two_almost_identical_shares_are_like_one():
    one = Market((0.3,), (0.02,), 0.01)
    two = market(1 - 1e-10, (0.3, 0.3))
    est = monte_carlo.price(product(2, "final"), two, n=200_000)
    assert est.contains(backward.price(product(1, "final"), one), n_sigma=4)


def test_less_correlation_and_more_shares_are_worse_for_the_investor():
    v = [monte_carlo.price(product(), market(r), n=200_000).mean for r in (0.9, 0.5, 0.0)]
    assert v[0] > v[1] > v[2]
    three = monte_carlo.price(product(3), market(0.5, (0.25, 0.4, 0.3)), n=200_000).mean
    assert three < v[1]


def test_weekly_steps_are_fine_enough_for_a_continuous_worst_of():
    p, m = product(2, "continuous"), market(0.7)
    weekly = monte_carlo.price(p, m, n=200_000, steps_per_year=52)
    daily = monte_carlo.price(p, m, n=200_000, steps_per_year=252, seed=1)
    assert abs(weekly.mean - daily.mean) < 4 * np.hypot(weekly.stderr, daily.stderr)
