"""Load the extracted term sheets, audit them and turn them into priceable products."""

from pathlib import Path

import pandas as pd

from .product import CallDate, Product

DATA = Path(__file__).resolve().parents[2] / "data"
DATE_COLUMNS = ["initial_fixing", "payment_date", "final_fixing", "redemption_date"]


def load_terms(folder: Path = DATA) -> pd.DataFrame:
    terms = pd.read_csv(
        folder / "brc_terms.csv", parse_dates=[*DATE_COLUMNS, "barrier_start", "retrieved"]
    )
    return terms.set_index("isin")


def load_underlyings(folder: Path = DATA) -> dict[str, pd.DataFrame]:
    """One small table of shares per product, keyed by ISIN."""
    shares = pd.read_csv(folder / "brc_underlyings.csv")
    return {isin: group.reset_index(drop=True) for isin, group in shares.groupby("isin")}


def _pairs(text) -> list[tuple[str, str]]:
    """'a:b;c:d' -> [(a, b), (c, d)]; empty cells give an empty list."""
    if pd.isna(text) or not text:
        return []
    return [tuple(item.split(":")) for item in text.split(";")]


def coupons(row) -> list[tuple[pd.Timestamp, float]]:
    return [(pd.Timestamp(d), float(a)) for d, a in _pairs(row.coupon_schedule)]


def call_dates(row) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    return [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in _pairs(row.call_schedule)]


def days_30_360(a: pd.Timestamp, b: pd.Timestamp) -> int:
    d1, d2 = min(a.day, 30), b.day
    if d2 == 31 and d1 == 30:
        d2 = 30
    return 360 * (b.year - a.year) + 30 * (b.month - a.month) + d2 - d1


def years(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return (b - a).days / 365


def audit(row, shares: pd.DataFrame) -> list[str]:
    """Check that the numbers of one term sheet agree with each other.

    A term sheet states the same facts in several ways (percentages, levels, ratios, dates).
    An extraction error almost always breaks one of these identities.
    """
    problems = []

    def check(name, got, want, tol):
        if abs(got - want) > tol:
            problems.append(f"{name}: {got:.6g} vs {want:.6g}")

    for u in shares.itertuples():
        check(
            f"{u.underlying} strike", u.strike_level / u.initial_level, row.strike_pct / 100, 1e-3
        )
        check(
            f"{u.underlying} barrier",
            u.barrier_level / u.initial_level,
            row.barrier_pct / 100,
            1e-3,
        )
        if pd.notna(u.ratio):
            check(f"{u.underlying} ratio", u.ratio * u.strike_level, row.denomination, 0.1)
    accrued = days_30_360(row.payment_date, row.redemption_date) / 360
    total = sum(a for _, a in coupons(row))
    check("total coupon", total, row.coupon_pa_pct * accrued, 0.011)
    if pd.notna(row.interest_component_pa_pct) and pd.notna(row.premium_component_pa_pct):
        parts = row.interest_component_pa_pct + row.premium_component_pa_pct
        check("tax components", parts, row.coupon_pa_pct, 1e-6)
    dates = [row.initial_fixing, row.payment_date, row.final_fixing, row.redemption_date]
    if dates != sorted(dates):
        problems.append("dates out of order")
    paid = {d for d, _ in coupons(row)}
    for observed, redeemed in call_dates(row):
        if not row.initial_fixing < observed < redeemed < row.redemption_date:
            problems.append(f"call date out of order: {observed.date()}")
        if redeemed not in paid:
            problems.append(f"early redemption without a coupon date: {redeemed.date()}")
    return problems


def to_product(row, n_assets: int) -> Product:
    trigger = row.trigger_pct / 100 if row.early_redemption == "autocall" else None
    start = 0.0
    if row.barrier_type == "continuous":
        start = max(0.0, years(row.initial_fixing, row.barrier_start))
    return Product(
        maturity=years(row.initial_fixing, row.final_fixing),
        redemption=years(row.payment_date, row.redemption_date),
        coupons=tuple((years(row.payment_date, d), a / 100) for d, a in coupons(row)),
        barrier=row.barrier_pct / 100,
        barrier_type=row.barrier_type,
        barrier_start=start,
        strike=row.strike_pct / 100,
        calls=tuple(
            CallDate(years(row.initial_fixing, o), years(row.payment_date, p), trigger)
            for o, p in call_dates(row)
        ),
        n_assets=n_assets,
        issue_price=row.issue_price_pct / 100,
    )
