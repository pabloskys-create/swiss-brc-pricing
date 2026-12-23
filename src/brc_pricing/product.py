"""Description of a product and of the market it is priced in.

Everything is a fraction of the denomination, and share prices are performances relative to
the initial fixing (1.0 = initial level). Times are in years: the share clock starts at the
initial fixing and the money clock at the day the investor pays.
"""

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class CallDate:
    """A date on which the product can end early.

    trigger = 1.04 means automatic redemption if every share is at or above 104%.
    trigger = None means the issuer decides (callable product).
    """

    observed: float
    paid: float
    trigger: float | None = None


@dataclass(frozen=True)
class Product:
    maturity: float  # final fixing, share clock
    redemption: float  # final payment, money clock
    coupons: tuple[tuple[float, float], ...]  # (payment time, amount)
    barrier: float
    barrier_type: str = "continuous"  # or "final"
    barrier_start: float = 0.0
    strike: float = 1.0
    calls: tuple[CallDate, ...] = ()
    n_assets: int = 1
    issue_price: float = 1.0

    def __post_init__(self):
        if self.barrier_type not in ("continuous", "final"):
            raise ValueError(f"unknown barrier type: {self.barrier_type}")
        if not 0 < self.barrier <= self.strike:
            raise ValueError("this library needs 0 < barrier <= strike")
        if len({c.trigger is None for c in self.calls}) > 1:
            raise ValueError("mixing autocall and issuer call dates is not supported")

    @property
    def issuer_callable(self) -> bool:
        return bool(self.calls) and self.calls[0].trigger is None


@dataclass(frozen=True)
class Market:
    vols: tuple[float, ...]
    dividends: tuple[float, ...]
    rate: float = 0.0  # risk-free rate of the product currency
    spread: float = 0.0  # issuer credit spread, used only for discounting
    corr: np.ndarray | None = None
    # Risk-free rate of each share's own currency. Only differs from `rate` in quanto products.
    asset_rates: tuple[float, ...] | None = field(default=None)

    def __post_init__(self):
        n = len(self.vols)
        if len(self.dividends) != n:
            raise ValueError("one dividend yield per asset is needed")
        if self.corr is None and n > 1:
            raise ValueError("several assets need a correlation matrix")

    @property
    def corr_matrix(self) -> np.ndarray:
        return np.eye(1) if self.corr is None else np.asarray(self.corr, dtype=float)

    @property
    def drifts(self) -> np.ndarray:
        """Risk-neutral drift of each log-price. The real expected return never appears."""
        rates = self.asset_rates or (self.rate,) * len(self.vols)
        vols = np.asarray(self.vols)
        return np.asarray(rates) - np.asarray(self.dividends) - 0.5 * vols**2

    def discount(self, t) -> float:
        return np.exp(-(self.rate + self.spread) * t)

    def with_vols(self, vols) -> "Market":
        return replace(self, vols=tuple(vols))


def coupons_pv(product: Product, market: Market, until: float = np.inf) -> float:
    """Present value of the coupons paid up to `until` (included)."""
    return sum(c * market.discount(t) for t, c in product.coupons if t <= until + 1e-9)


def value_if_called(product: Product, market: Market, call: CallDate) -> float:
    """Total present value received if the product ends at this call date."""
    return coupons_pv(product, market, call.paid) + market.discount(call.paid)


def bond_floor(product: Product, market: Market) -> float:
    """Coupons + capital if the barrier risk did not exist and nobody called the product."""
    return coupons_pv(product, market) + market.discount(product.redemption)
