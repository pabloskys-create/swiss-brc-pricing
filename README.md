# swiss-brc-pricing

**How much does the issuer keep?** An open valuation of Swiss barrier reverse convertibles (BRCs).

> **Not investment advice.** This is a student project for learning and research. Its values
> are model estimates that depend on the assumptions below. Nothing here is a
> recommendation to buy or sell any product, or a statement about any issuer's actual profit.

## The question

A BRC pays a high coupon, but the investor may lose capital if the underlying share falls below
a barrier. In economic terms, the investor buys a bond and sells a down-and-in put:

```
BRC = zero-coupon bond + coupons - down-and-in put
implied margin = issue price - model fair value
```

This project estimates that fair value by Monte Carlo and compares it with the issue price of
real Swiss products.

## Status

There are no results yet.

| Phase | Content | Status |
|---|---|---|
| 0 | Repo structure and environment | done |
| 1 | BRC on one underlying: GBM, Monte Carlo, validation against closed forms | next |
| 2 | American vs. European barrier, Brownian bridge correction | planned |
| 3 | Worst-of on several correlated underlyings | planned |
| 4 | Autocallable | planned |
| 5 | Real term sheets: fair value, implied margin, volatility sensitivity | planned |
| 6 | Results and methodology write-up | planned |

## Known limitations

- **Volatility.** Good implied volatility data for Swiss shares is paid. The plan is to use
  historical volatility and report a range. This is likely to be the largest source of error.
- **Constant volatility.** The model (GBM) has no skew, no jumps and no volatility clustering.
  All three matter for a put with a low barrier.
- **Dividends.** Future dividends are unknown and are approximated by a continuous yield.
- **Interest rates.** A flat rate stands in for the SARON curve.
- **Issuer credit risk.** A BRC is unsecured debt of the issuer. It will be approximated with a
  fixed credit spread.
- **Meaning of the margin.** The implied margin includes the issuer's hedging, structuring and
  distribution costs as well as model error. It is not the issuer's net profit.

## Setup

Requires Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

## Layout

```
src/brc_pricing/   pricing library
tests/             validation against known results, and repo rules
notebooks/         explanations and figures
data/              extracted parameters (issuer PDFs stay local, see data/README.md)
```
