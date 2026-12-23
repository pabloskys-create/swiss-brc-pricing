"""From fair value to implied margin, break-even volatility and vega."""

from scipy.optimize import brentq

from . import backward, monte_carlo
from .product import Market, Product

MC_PATHS = 100_000


def fair_value(product: Product, market: Market, n: int = MC_PATHS, seed: int = 0) -> float:
    """Numerical integration when it applies (one share), Monte Carlo otherwise."""
    if product.n_assets == 1 and product.barrier_start == 0:
        return backward.price(product, market)
    return monte_carlo.price(product, market, n=n, seed=seed).mean


def implied_margin(product: Product, market: Market, **kw) -> float:
    """Issue price minus fair value. It includes costs and model error: not a net profit."""
    return product.issue_price - fair_value(product, market, **kw)


def flat_vol_market(market: Market, vol: float) -> Market:
    return market.with_vols([vol] * len(market.vols))


def break_even_vol(
    product: Product, market: Market, target: float = 0.0, lo=0.05, hi=1.5, **kw
) -> float:
    """Volatility, equal for all shares, at which the margin equals `target` (zero by default).

    It needs no volatility data. Above it the issue price exceeds the model value.
    The seed is fixed, so the function being solved has no noise between evaluations.
    """
    return brentq(
        lambda v: implied_margin(product, flat_vol_market(market, v), **kw) - target,
        lo,
        hi,
        xtol=1e-4,
    )


def margin_vega(product: Product, market: Market, bump: float = 0.01, **kw) -> float:
    """Change in the margin when every volatility rises by one point (0.01)."""
    up = market.with_vols([v + bump for v in market.vols])
    down = market.with_vols([v - bump for v in market.vols])
    diff = implied_margin(product, up, **kw) - implied_margin(product, down, **kw)
    return diff / (2 * bump) * 0.01
