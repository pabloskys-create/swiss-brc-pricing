"""Price the real products and write tables and figures to results/ and the README.

python scripts/run_analysis.py
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from brc_pricing import margin, terms
from brc_pricing.plotting import BLUE, GRID, INK, MUTED
from brc_pricing.product import Market

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Assumptions, used only where there is no data. The README states and justifies them.
CHF_RATE = 0.0
EUR_RATE = 0.0192
BASE_DIVIDEND, DIVIDEND_RANGE = 0.02, (0.0, 0.04)
BASE_CORR, CORR_RANGE = 0.5, (0.3, 0.7)
SPREAD_RANGE = (0.0, 0.01)
VOL_SHOCK = 0.05
VOL_GRID = np.array([0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50])


def constant_corr(n, rho):
    return None if n == 1 else np.full((n, n), rho) + (1 - rho) * np.eye(n)


class Case:
    """One product with whatever market data is available for it."""

    def __init__(self, isin, row, shares, inputs, correlations):
        self.isin, self.row, self.shares = isin, row, shares
        self.n = len(shares)
        self.product = terms.to_product(row, self.n)
        self.rates = tuple(EUR_RATE if c == "EUR" else CHF_RATE for c in shares.quote_currency)
        known = inputs[inputs["isin"] == isin].set_index("underlying").reindex(shares.underlying)
        self.vols = known.hist_vol.to_numpy(dtype=float)
        self.dividends = known.div_yield.to_numpy(dtype=float)
        self.corr = self._known_corr(correlations)

    def _known_corr(self, correlations):
        pairs = correlations[correlations["isin"] == self.isin]
        if self.n == 1 or len(pairs) < self.n * (self.n - 1) / 2:
            return None
        names = list(self.shares.underlying)
        corr = np.eye(self.n)
        for p in pairs.itertuples():
            i, j = names.index(p.a), names.index(p.b)
            corr[i, j] = corr[j, i] = p.corr
        return corr

    @property
    def has_market_data(self):
        return not np.isnan(self.vols).any() and (self.n == 1 or self.corr is not None)

    def market(self, vol=None, rho=BASE_CORR, dividend=BASE_DIVIDEND, spread=0.0, use_corr=True):
        """Known data where it exists, the given assumption where it does not."""
        vols = self.vols if vol is None else np.full(self.n, vol)
        corr = self.corr if use_corr and self.corr is not None else constant_corr(self.n, rho)
        return Market(
            vols=tuple(vols),
            dividends=tuple(np.where(np.isnan(self.dividends), dividend, self.dividends)),
            rate=CHF_RATE,
            spread=spread,
            corr=corr,
            asset_rates=self.rates,
        )

    @property
    def max_fee(self):
        """Highest distribution fee over the life of the product, as a fraction."""
        return self.row.max_distribution_fee_pa_pct / 100 * self.product.redemption


def break_even_table(cases) -> pd.DataFrame:
    rows = []
    for c in cases:
        low = c.market(0.3, CORR_RANGE[0], DIVIDEND_RANGE[1], SPREAD_RANGE[1])
        high = c.market(0.3, CORR_RANGE[1], DIVIDEND_RANGE[0], SPREAD_RANGE[0])
        base = c.market(0.3)
        fee = c.max_fee
        rows.append(
            {
                "isin": c.isin,
                "issuer": c.row.issuer,
                "product": c.row.product_name,
                "years": round(c.product.redemption, 2),
                "break_even_vol": margin.break_even_vol(c.product, base),
                "low": margin.break_even_vol(c.product, low),
                "high": margin.break_even_vol(c.product, high),
                "max_distribution_fee": fee,
                "vol_covering_fee": np.nan
                if np.isnan(fee)
                else margin.break_even_vol(c.product, base, target=fee),
            }
        )
        print("break-even", c.isin, f"{rows[-1]['break_even_vol']:.1%}")
    return pd.DataFrame(rows)


def grid_table(cases) -> pd.DataFrame:
    rows = []
    for c in cases:
        rhos = (BASE_CORR,) if c.n == 1 else (CORR_RANGE[0], BASE_CORR, CORR_RANGE[1])
        for rho in rhos:
            for vol in VOL_GRID:
                m = margin.implied_margin(c.product, c.market(vol, rho, use_corr=False))
                rows.append({"isin": c.isin, "corr": rho if c.n > 1 else np.nan,
                             "vol": vol, "margin": m})  # fmt: skip
    return pd.DataFrame(rows)


def estimate_table(cases) -> pd.DataFrame:
    rows = []
    for c in cases:
        if not c.has_market_data:
            continue
        base = c.market()
        shocked = [base.with_vols(c.vols + s) for s in (-VOL_SHOCK, VOL_SHOCK)]
        mid = margin.implied_margin(c.product, base)
        rows.append(
            {
                "isin": c.isin,
                "product": c.row.product_name,
                "hist_vols": " / ".join(f"{v:.1%}" for v in c.vols),
                "margin": mid,
                "margin_vol_minus_5": margin.implied_margin(c.product, shocked[0]),
                "margin_vol_plus_5": margin.implied_margin(c.product, shocked[1]),
                "margin_pa": mid / c.product.redemption,
                "vega_per_vol_point": margin.margin_vega(c.product, base),
                "margin_with_1pct_credit_spread": margin.implied_margin(
                    c.product, c.market(spread=0.01)
                ),
                "max_distribution_fee": c.max_fee,
            }
        )
    return pd.DataFrame(rows)


def plot_grid(cases, grid, break_even, path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey=True)
    for ax, c in zip(axes.flat, cases, strict=True):
        g = grid[grid["isin"] == c.isin]
        mid = g if c.n == 1 else g[g["corr"] == BASE_CORR]
        if c.n > 1:
            lo, hi = (g[g["corr"] == r].margin.to_numpy() * 100 for r in CORR_RANGE)
            ax.fill_between(VOL_GRID * 100, lo, hi, color=BLUE, alpha=0.18, lw=0)
        ax.plot(VOL_GRID * 100, mid.margin * 100, color=BLUE, lw=2)
        ax.axhline(0, color=INK, lw=0.8)
        be = break_even.set_index("isin").break_even_vol[c.isin] * 100
        ax.plot(be, 0, "o", ms=8, color=BLUE, mec="white", mew=2, zorder=5)
        ax.annotate(f"break-even {be:.0f}%", (be, 0), xytext=(8, -14),
                    textcoords="offset points", color=INK)  # fmt: skip
        issuer = c.row.issuer.split(",")[0].replace(" Finance (Guernsey) Limited", "")
        ax.set_title(f"{issuer}\n{c.row.product_name}", loc="left", fontsize=8.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Volatility assumed for every share (%)", color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("Implied margin (% of nominal)", color=MUTED)
    fig.text(0.01, 0.005, "Band: correlation between 0.3 and 0.7 (products on several shares). "
             "Model values, not investment advice.", color=MUTED, fontsize=8)  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def markdown(break_even, estimates) -> str:
    def pct(x):
        return "n/a" if pd.isna(x) else f"{x:.1%}"

    lines = [
        "**Break-even volatility** (no volatility data needed): the volatility at which the "
        "issue price equals the model value.",
        "",
        "| Product | Issuer | Break-even vol. | Range over assumptions | Max. distribution fee "
        "(whole life) | Vol. that also covers that fee |",
        "|---|---|---|---|---|---|",
    ]
    for r in break_even.itertuples():
        lines.append(
            f"| {r.product} | {r.issuer.split(',')[0]} | **{pct(r.break_even_vol)}** | "
            f"{pct(r.low)} to {pct(r.high)} | {pct(r.max_distribution_fee)} | "
            f"{pct(r.vol_covering_fee)} |"
        )
    lines += [
        "",
        "**Implied margin with historical volatility**, for the products with sourced data:",
        "",
        "| Product | Hist. vol. | Margin | If vol. is 5 points lower / higher | Margin p.a. | "
        "Per vol. point | With a 1% credit spread |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in estimates.itertuples():
        lines.append(
            f"| {r.product} | {r.hist_vols} | **{pct(r.margin)}** | "
            f"{pct(r.margin_vol_minus_5)} / {pct(r.margin_vol_plus_5)} | {pct(r.margin_pa)} | "
            f"{r.vega_per_vol_point * 100:+.2f} pp | {pct(r.margin_with_1pct_credit_spread)} |"
        )
    return "\n".join(lines)


def update_readme(text: str):
    readme = ROOT / "README.md"
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    content = readme.read_text(encoding="utf-8")
    if start not in content or end not in content:
        return
    head, rest = content.split(start, 1)
    tail = rest.split(end, 1)[1]
    readme.write_text(f"{head}{start}\n{text}\n{end}{tail}", encoding="utf-8", newline="\n")


def main():
    RESULTS.mkdir(exist_ok=True)
    products, shares = terms.load_terms(), terms.load_underlyings()
    inputs = pd.read_csv(terms.DATA / "market_inputs.csv")
    corr_file = terms.DATA / "correlations.csv"
    correlations = (
        pd.read_csv(corr_file)
        if corr_file.exists()
        else pd.DataFrame(columns=["isin", "a", "b", "corr"])
    )
    cases = []
    for isin, row in products.iterrows():
        problems = terms.audit(row, shares[isin])
        if problems:
            raise SystemExit(f"{isin}: {problems}")
        cases.append(Case(isin, row, shares[isin], inputs, correlations))

    break_even, grid, estimates = break_even_table(cases), grid_table(cases), estimate_table(cases)
    for name, table in (("break_even", break_even), ("margin_by_vol", grid),
                        ("margin_estimates", estimates)):  # fmt: skip
        table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.5f", lineterminator="\n")
    plot_grid(cases, grid, break_even, RESULTS / "margin_by_vol.png")
    text = markdown(break_even, estimates)
    update_readme(text)
    print(text)


if __name__ == "__main__":
    main()
