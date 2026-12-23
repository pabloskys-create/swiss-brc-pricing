"""Monte Carlo pricer for BRCs: one or several shares, any barrier, autocall, issuer call.

Two separate steps: simulate the state of the shares on the dates that matter, then turn
those states into money. Early redemption only needs the second step.
"""

from dataclasses import dataclass

import numpy as np

from .product import Market, Product, coupons_pv, value_if_called
from .simulation import Estimate, bridge_hit_probability, correlated_normals, estimate


@dataclass(frozen=True)
class States:
    perf: np.ndarray  # (calls, paths, assets): performances on each call date
    hit: np.ndarray  # (calls, paths): barrier already touched on each call date
    final_perf: np.ndarray  # (paths, assets)
    final_hit: np.ndarray  # (paths,)


def _time_grid(product: Product, steps_per_year: float) -> np.ndarray:
    """All dates that matter, plus intermediate steps no longer than 1 / steps_per_year."""
    key = {0.0, product.maturity, *(c.observed for c in product.calls)}
    if product.barrier_type == "continuous":
        key.add(product.barrier_start)
    key = sorted(key)
    grid = [0.0]
    for a, b in zip(key[:-1], key[1:], strict=True):
        n = max(1, int(np.ceil((b - a) * steps_per_year - 1e-9)))
        grid.extend(a + (b - a) * np.arange(1, n + 1) / n)
        grid[-1] = b
    return np.array(grid)


def simulate(
    product: Product,
    market: Market,
    n: int,
    rng,
    steps_per_year: float = 52,
    bridge: bool = True,
) -> States:
    """Simulate the shares and record whether the barrier has been touched.

    bridge=True corrects for what happens between steps; bridge=False only looks at the steps
    themselves. With one share the correction is exact for any step. With several shares it
    treats their bridges as independent within a step, which is an approximation that
    vanishes as the steps get shorter.
    """
    n += n % 2
    vols, drifts = np.asarray(market.vols), market.drifts
    if len(vols) != product.n_assets:
        raise ValueError(f"product has {product.n_assets} assets, market has {len(vols)}")
    continuous = product.barrier_type == "continuous"
    log_b = np.log(product.barrier)
    grid = _time_grid(product, steps_per_year if continuous else 1e-6)
    call_index = {c.observed: i for i, c in enumerate(product.calls)}

    x = np.zeros((n, product.n_assets))
    hit = np.zeros(n, dtype=bool)
    perf = np.empty((len(product.calls), n, product.n_assets))
    hits = np.zeros((len(product.calls), n), dtype=bool)
    for t0, t1 in zip(grid[:-1], grid[1:], strict=True):
        dt = t1 - t0
        z = correlated_normals(market.corr_matrix, n, rng)
        new = x + drifts * dt + vols * np.sqrt(dt) * z
        if continuous and t0 >= product.barrier_start - 1e-12:
            if bridge:
                p = bridge_hit_probability(x, new, log_b, vols, dt)
                hit |= (rng.random(p.shape) < p).any(axis=1)
            else:
                hit |= (new <= log_b).any(axis=1)
        x = new
        if t1 in call_index:
            perf[call_index[t1]] = np.exp(x)
            hits[call_index[t1]] = hit
    if not continuous:
        hit = (x <= log_b).any(axis=1)
    return States(perf, hits, np.exp(x), hit)


def _value_at_maturity(product: Product, market: Market, st: States) -> np.ndarray:
    """Total present value of each path if it is never redeemed early."""
    worst = st.final_perf.min(axis=1)
    capital = np.where(st.final_hit, np.minimum(1.0, worst / product.strike), 1.0)
    return coupons_pv(product, market) + market.discount(product.redemption) * capital


def _autocall(product: Product, market: Market, st: States) -> np.ndarray:
    value = _value_at_maturity(product, market, st)
    # From last date to first, so the earliest trigger is the one that stays.
    for i in reversed(range(len(product.calls))):
        called = st.perf[i].min(axis=1) >= product.calls[i].trigger
        value = np.where(called, value_if_called(product, market, product.calls[i]), value)
    return value


def _features(perf: np.ndarray, hit: np.ndarray) -> np.ndarray:
    """Polynomials of the shares, sorted from worst to best, separately by barrier state."""
    p = np.minimum(np.sort(perf, axis=1), 3.0)
    w = p[:, 0]
    cols = [np.ones_like(w), w, w**2, w**3, np.maximum(w - 1.0, 0.0), np.minimum(w, 1.0) ** 4]
    for j in range(1, p.shape[1]):
        cols += [p[:, j], p[:, j] * w, p[:, j] ** 2]
    base = np.column_stack(cols)
    return np.concatenate([base * hit[:, None], base * ~hit[:, None]], axis=1)


def _issuer_call(product: Product, market: Market, fit: States, use: States) -> np.ndarray:
    """Longstaff-Schwartz: the issuer redeems when continuing would cost it more.

    The rule is learnt on the paths `fit` and applied to the independent paths `use`. As the
    learnt rule is never better than the ideal one, the value for the investor is, on
    average, slightly too high rather than too low.
    """
    v_fit, v_use = (_value_at_maturity(product, market, s) for s in (fit, use))
    for i in reversed(range(len(product.calls))):
        stop = value_if_called(product, market, product.calls[i])
        beta, *_ = np.linalg.lstsq(_features(fit.perf[i], fit.hit[i]), v_fit, rcond=None)
        v_fit = np.where(_features(fit.perf[i], fit.hit[i]) @ beta > stop, stop, v_fit)
        v_use = np.where(_features(use.perf[i], use.hit[i]) @ beta > stop, stop, v_use)
    return v_use


def price(
    product: Product,
    market: Market,
    n: int = 100_000,
    seed: int = 0,
    steps_per_year: float = 52,
    bridge: bool = True,
) -> Estimate:
    """Fair value as a fraction of the denomination, with its standard error."""
    rng_use, rng_fit = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    states = simulate(product, market, n, rng_use, steps_per_year, bridge)
    if product.issuer_callable:
        fit = simulate(product, market, n, rng_fit, steps_per_year, bridge)
        values = _issuer_call(product, market, fit, states)
    else:
        values = _autocall(product, market, states)
    return estimate(values, antithetic=True)
