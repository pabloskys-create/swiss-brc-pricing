"""Phase 2: barrier watched continuously, discretisation bias and Brownian bridge."""

import numpy as np
import pytest

from brc_pricing import backward, monte_carlo
from brc_pricing import black_scholes as bs
from brc_pricing.product import Market, Product, bond_floor

T, R, Q, VOL, B = 1.0, 0.005, 0.03, 0.30, 0.60
PRODUCT = Product(T, T, ((T, 0.03),), B)
MARKET = Market((VOL,), (Q,), R)


def exact(barrier=B):
    return bond_floor(PRODUCT, MARKET) - bs.down_in_put_continuous(1, 1, barrier, T, R, Q, VOL)


def test_continuous_barrier_put_limits():
    vanilla = bs.put(1, 1, T, R, Q, VOL)
    # With the barrier at the spot, it is touched immediately: ordinary put.
    assert bs.down_in_put_continuous(1, 1, 1.0, T, R, Q, VOL) == pytest.approx(vanilla)
    assert bs.down_in_put_continuous(1, 1, 0.05, T, R, Q, VOL) == pytest.approx(0, abs=1e-9)


def test_continuous_barrier_costs_more_than_final_barrier():
    for vol in (0.1, 0.3, 0.6):
        final = bs.down_in_put_final(1, 1, B, T, R, Q, vol)
        continuous = bs.down_in_put_continuous(1, 1, B, T, R, Q, vol)
        assert final < continuous < bs.put(1, 1, T, R, Q, vol)


@pytest.mark.parametrize("steps", [1, 4, 52])
def test_bridge_is_exact_with_any_number_of_steps(steps):
    est = monte_carlo.price(PRODUCT, MARKET, n=400_000, steps_per_year=steps)
    assert est.contains(exact(), n_sigma=4)


def test_without_bridge_the_brc_looks_too_valuable():
    est = monte_carlo.price(PRODUCT, MARKET, n=400_000, steps_per_year=12, bridge=False)
    assert est.mean - exact() > 8 * est.stderr


def test_discrete_bias_agrees_with_the_shifted_barrier_formula():
    steps = 52
    est = monte_carlo.price(PRODUCT, MARKET, n=400_000, steps_per_year=steps, bridge=False)
    shifted = bs.discrete_barrier_shift(B, VOL, T / steps)
    assert abs(est.mean - exact(shifted)) < 4 * est.stderr + 2e-4


def test_integration_matches_the_closed_formula():
    assert backward.price(PRODUCT, MARKET) == pytest.approx(exact(), abs=1e-9)


@pytest.mark.parametrize("vol", [0.1, 0.2, 0.5, 0.9])
@pytest.mark.parametrize("drift", [(0.0, 0.0), (0.03, 0.0), (0.0, 0.06)])
def test_integration_matches_the_formula_across_markets(vol, drift):
    r, q = drift
    market = Market((vol,), (q,), r)
    product = Product(1.5, 1.5, ((1.5, 0.05),), 0.7)
    formula = bond_floor(product, market) - bs.down_in_put_continuous(1, 1, 0.7, 1.5, r, q, vol)
    assert backward.price(product, market) == pytest.approx(formula, abs=1e-8)
    assert np.isfinite(formula)
