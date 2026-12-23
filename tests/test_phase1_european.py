"""Phase 1: GBM, Monte Carlo and the barrier that is only checked at maturity."""

import numpy as np
import pytest

from brc_pricing import black_scholes as bs
from brc_pricing import monte_carlo
from brc_pricing.product import Market, Product, bond_floor
from brc_pricing.simulation import control_variate, estimate, terminal_prices

S, K, B, T, R, Q, VOL = 100.0, 100.0, 60.0, 1.0, 0.005, 0.03, 0.30
DF = np.exp(-R * T)


def sample(n, seed):
    return terminal_prices(S, T, R, Q, VOL, n, np.random.default_rng(seed))


def test_discounted_share_is_worth_its_price_without_dividends():
    assert estimate(DF * sample(400_000, 1)).contains(S * np.exp(-Q * T), n_sigma=4)


def test_put_call_parity():
    left = bs.call(S, K, T, R, Q, VOL) - bs.put(S, K, T, R, Q, VOL)
    assert left == pytest.approx(S * np.exp(-Q * T) - K * DF)


def test_put_matches_black_scholes():
    payoff = DF * np.maximum(K - sample(400_000, 2), 0)
    assert estimate(payoff).contains(bs.put(S, K, T, R, Q, VOL), n_sigma=4)


def test_vega_matches_finite_difference():
    h = 1e-4
    diff = (bs.put(S, K, T, R, Q, VOL + h) - bs.put(S, K, T, R, Q, VOL - h)) / (2 * h)
    assert bs.put_vega(S, K, T, R, Q, VOL) == pytest.approx(diff, rel=1e-6)


def test_final_barrier_put_matches_formula():
    s_t = sample(400_000, 3)
    assert estimate(DF * (K - s_t) * (s_t <= B)).contains(
        bs.down_in_put_final(S, K, B, T, R, Q, VOL), n_sigma=4
    )


def test_final_barrier_put_limits():
    vanilla = bs.put(S, K, T, R, Q, VOL)
    assert bs.down_in_put_final(S, K, K, T, R, Q, VOL) == pytest.approx(vanilla)
    assert bs.down_in_put_final(S, K, 1.0, T, R, Q, VOL) == pytest.approx(0, abs=1e-9)


def test_error_shrinks_with_the_square_root_of_n():
    def stderr(n):
        return estimate(DF * np.maximum(K - sample(n, 4), 0)).stderr

    assert stderr(10_000) / stderr(1_000_000) == pytest.approx(10, rel=0.05)


def test_confidence_interval_covers_the_truth_95_percent_of_the_time():
    truth = bs.down_in_put_final(S, K, B, T, R, Q, VOL)
    hits = 0
    for seed in range(1000):
        s_t = sample(20_000, seed)
        hits += estimate(DF * (K - s_t) * (s_t <= B)).contains(truth)
    # With 1000 repetitions the observed coverage has a standard error of 0.7 points.
    assert 0.93 <= hits / 1000 <= 0.97


def test_control_variate_keeps_the_mean_and_reduces_the_error():
    s_t = sample(200_000, 5)
    payoff = DF * np.maximum(K - s_t, 0)
    adjusted = control_variate(payoff, DF * s_t, S * np.exp(-Q * T))
    assert estimate(adjusted).contains(bs.put(S, K, T, R, Q, VOL), n_sigma=4)
    assert estimate(adjusted).stderr < 0.6 * estimate(payoff).stderr


def test_brc_is_bond_minus_barrier_put():
    product = Product(T, T, ((T, 0.03),), B / S, "final")
    market = Market((VOL,), (Q,), R)
    exact = bond_floor(product, market) - bs.down_in_put_final(1, 1, B / S, T, R, Q, VOL)
    assert monte_carlo.price(product, market, n=400_000).contains(exact, n_sigma=4)
