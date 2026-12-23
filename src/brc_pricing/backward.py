"""Pricer without random numbers for products on ONE share.

It starts at maturity, where the payoff is known, and goes back one call date at a time by
integrating against the exact transition density of the share. It gives a second, independent
answer for autocallable and callable products, which have no simple closed formula.
"""

import numpy as np

from .product import Market, Product, bond_floor, coupons_pv, value_if_called


def _nodes(lo: float, hi: float, breaks: list[float], width: float):
    """Gauss-Legendre nodes and weights on [lo, hi], split at the points where values jump."""
    gx, gw = np.polynomial.legendre.leggauss(8)
    edges = sorted({lo, hi, *(b for b in breaks if lo < b < hi)})
    xs, ws = [], []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        cuts = np.linspace(a, b, max(1, int(np.ceil((b - a) / width))) + 1)
        half = np.diff(cuts) / 2
        mid = (cuts[1:] + cuts[:-1]) / 2
        xs.append((mid[:, None] + half[:, None] * gx).ravel())
        ws.append((half[:, None] * gw).ravel())
    return np.concatenate(xs), np.concatenate(ws)


def price(product: Product, market: Market) -> float:
    if product.n_assets != 1:
        raise ValueError("this method only works with one share")
    if product.barrier_type == "continuous" and product.barrier_start > 0:
        raise ValueError("a delayed barrier start is not supported here")
    vol, mu = market.vols[0], market.drifts[0]
    log_b = np.log(product.barrier)
    continuous = product.barrier_type == "continuous"
    dates = [0.0, *(c.observed for c in product.calls), product.maturity]
    gaps = np.diff(dates)

    reach = abs(mu) * product.maturity + 8 * vol * np.sqrt(product.maturity)
    breaks = [0.0, log_b, np.log(product.strike)]
    breaks += [np.log(c.trigger) for c in product.calls if c.trigger]
    y, w = _nodes(-reach, reach, breaks, 0.5 * vol * np.sqrt(gaps.min()))
    alive = y > log_b  # nodes a path can reach without having touched the barrier

    df = market.discount(product.redemption)
    coupons = coupons_pv(product, market)
    v_hit = coupons + df * np.minimum(1.0, np.exp(y) / product.strike)
    v_free = np.full_like(y, bond_floor(product, market))
    if not continuous:
        v_free = np.where(alive, v_free, v_hit)

    def step_back(x, dt):
        """Expected values dt earlier, at log-prices x, for both barrier states."""
        sd = vol * np.sqrt(dt)
        x = x[:, None]
        dens = np.exp(-0.5 * ((y - x - mu * dt) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)) * w
        if not continuous:
            free = dens @ v_free
            return free, free
        # Reflection principle: density of the paths that end at y and never touch the barrier.
        mirror = np.exp(
            -0.5 * ((y - 2 * log_b + x - mu * dt) / sd) ** 2 - 2 * mu * (x - log_b) / vol**2
        )
        mirror *= w / (sd * np.sqrt(2 * np.pi))
        untouched = np.where(alive & (x > log_b), dens - mirror, 0.0)
        return dens @ v_hit, untouched @ v_free + (dens - untouched) @ v_hit

    for i in reversed(range(len(product.calls))):
        call = product.calls[i]
        v_hit, v_free = step_back(y, gaps[i + 1])
        stop = value_if_called(product, market, call)
        if call.trigger is None:  # the issuer picks what is cheaper for itself
            v_hit, v_free = np.minimum(v_hit, stop), np.minimum(v_free, stop)
        else:
            called = y >= np.log(call.trigger)
            v_hit, v_free = np.where(called, stop, v_hit), np.where(called, stop, v_free)
    return float(step_back(np.zeros(1), gaps[0])[1][0])
