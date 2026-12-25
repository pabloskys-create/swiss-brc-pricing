# swiss-brc-pricing

**How much does the issuer keep?** An open valuation of Swiss barrier reverse convertibles (BRCs).

> **Not investment advice.** This is a student project for learning and research. Its values
> are model estimates that depend on the assumptions below. Nothing here is a
> recommendation to buy or sell any product, or a statement about any issuer's actual profit.

## The question

A BRC pays a high coupon, but the investor may lose capital if the underlying share falls below
a barrier. In economic terms, the investor buys a bond and sells a down-and-in put:

```
BRC            = zero-coupon bond + coupons - down-and-in put
implied margin = issue price - model fair value
```

This project extracts the terms of real Swiss products from public term sheets, prices them by Monte
Carlo and compares the result with the issue price.

## Results

Six products from five issuers, issued between July 2025 and June 2026.

- **Historical volatility cannot settle the margin.** The estimates go from -2.1% to 7.2% of nominal and five
  of the six are positive. Leaving out the three most extreme days of each share turns four of those five
  negative.
- **The break-even volatility is the firmer result.** It still depends on the model, but not on a volatility
  estimate. It goes from 22.9% to 30.6%.
- **The coupon alone says little.** Two Sandoz products from different issuers pay 6% and 10.1% a year, and
  both break even at a volatility of 27.1%.

<!-- results:start -->
**Break-even volatility** (no volatility data needed): the volatility at which the issue price equals the model value.

| Product | Issuer | Break-even vol. | Range over assumptions | Max. distribution fee (whole life) | Vol. that also covers that fee |
|---|---|---|---|---|---|
| 6.00% p.a. BRC on Sandoz | Bank Vontobel AG | **27.1%** | 25.4% to 27.1% | n/a | n/a |
| 8.86% p.a. Callable BRC on Temenos | Leonteq Securities AG | **25.6%** | 23.9% to 25.6% | 1.0% | 27.6% |
| 12.75% p.a. Callable BRC on Alstom / Siemens / Stadler | UBS AG | **30.6%** | 29.8% to 30.6% | 0.0% | 30.6% |
| 10.10% p.a. Autocallable BRC on Sandoz | Bank Julius Baer & Co. Ltd. | **27.1%** | 25.5% to 27.1% | 1.0% | 29.3% |
| 5.74% p.a. Last Look BRC on Cembra / Geberit / Lonza | Zürcher Kantonalbank Finance (Guernsey) Limited | **22.9%** | 21.8% to 22.9% | 0.0% | 22.9% |
| 7.96% p.a. Autocallable BRC on ABB / Bucher / SIG | Zürcher Kantonalbank Finance (Guernsey) Limited | **23.7%** | 22.9% to 23.7% | 1.2% | 24.8% |

**Implied margin with historical volatility**, for the products with sourced data:

| Product | Hist. vol. | Margin | If vol. is 5 points lower / higher | Margin p.a. | Per vol. point | With a 1% credit spread |
|---|---|---|---|---|---|---|
| 6.00% p.a. BRC on Sandoz | 30.7% | **2.1%** | -0.8% / 4.9% | 2.1% | +0.58 pp | 3.1% |
| 8.86% p.a. Callable BRC on Temenos | 40.0% | **7.2%** | 4.7% / 9.6% | 4.8% | +0.49 pp | 8.2% |
| 12.75% p.a. Callable BRC on Alstom / Siemens / Stadler | 44.0% / 33.6% / 33.7% | **5.8%** | 1.7% / 10.0% | 5.8% | +0.82 pp | 6.6% |
| 10.10% p.a. Autocallable BRC on Sandoz | 29.8% | **1.2%** | -1.1% / 3.1% | 0.8% | +0.42 pp | 2.0% |
| 5.74% p.a. Last Look BRC on Cembra / Geberit / Lonza | 20.7% / 19.4% / 21.3% | **-2.1%** | -5.0% / 2.5% | -2.1% | +0.79 pp | -1.1% |
| 7.96% p.a. Autocallable BRC on ABB / Bucher / SIG | 28.1% / 22.8% / 28.3% | **3.4%** | -1.8% / 8.7% | 3.4% | +1.08 pp | 4.2% |
<!-- results:end -->

![Implied margin by volatility](results/margin_by_vol.png)

How to read this:

- **The investor sells volatility, and the break-even shows at what price.** If the volatility that
  belongs in the price is above the break-even, the product was issued above its model value.
- **The margin is a range.** For the two Sandoz products, five volatility points are enough to change
  its sign. A single number would hide that.
- The range over assumptions comes from an issuer credit spread between 0% and 1%.
- **A negative margin does not mean that the issuer gave money away.** It suggests that historical volatility
  was below the volatility the issuer used.

For context, published studies find that products of this kind are sold above their model value:
[Wallmeier (2011)](https://core.ac.uk/download/20654219.pdf) reports typical premiums of about 2% to 6%
in the primary market. Six products chosen by availability are not a sample, so this project does not
compare or rank issuers.

## Method

| Step | How |
|---|---|
| Share price | Geometric Brownian motion under the risk-neutral measure |
| Barrier at maturity | Exact simulation of the final price; closed formula |
| Continuous barrier | Weekly steps with Brownian bridge correction |
| Worst-of | Correlated normals with Cholesky |
| Autocall | Trigger checked on each observation date |
| Issuer call | Longstaff–Schwartz, with the rule learnt on separate paths |
| One share | Also priced without simulation, by integrating backwards from maturity |

### Validation

Every piece is compared with something known (`pytest`):

| Piece | Checked against |
|---|---|
| European put, barrier put at maturity | Black–Scholes and its barrier version |
| Confidence intervals | They contain the true value 95% of the time over 1,000 repetitions |
| Continuous barrier | Reiner–Rubinstein formula, for several volatilities, rates and dividends |
| Discretisation bias | Broadie–Glasserman–Kou shifted barrier |
| Worst-of on two shares | Numerical integration of the bivariate normal |
| Autocall | Bivariate normal formula with one date; backward integration with three |
| Issuer call | Backward integration |
| Extracted terms | Internal consistency of each term sheet and ISIN check digits |
| Initial share levels | Yahoo closing prices: 8 of 12 are the same, the other 4 were fixed in the morning (see Limitations) |

## Data and assumptions

| Input | Value | Source |
|---|---|---|
| Product terms | `data/brc_terms.csv` | Public term sheets, linked one by one |
| Volatility, correlation, dividends | `data/market_inputs.csv`, `data/correlations.csv` | Yahoo Finance: 250 daily returns before each initial fixing, dividends of the previous 12 months |
| CHF rate | 0% | SNB policy rate, [0% since June 2025](https://www.snb.ch/en/). The Vontobel term sheet also gives an implied return of 0.00% for its bond part |
| EUR rate (quanto product) | 1.92% | Interest component of a [EUR product of February 2026](https://data.payoff.ch/termsheets/CH1523732233_en_20260306_011127.pdf), as a proxy |
| Issuer credit spread | 0% | **Assumption**, varied from 0% to 1% |

`scripts/update_market_inputs.py` downloads the prices and rebuilds the two market files. The figure uses the
same volatility for every share and correlations of 0.3, 0.5 and 0.7, to show the shape of the margin.

## Limitations

- **Volatility is the largest source of error.** Issuers use implied volatility, which is paid data.
  Historical volatility is a substitute and can be several points away.
- **No skew.** Options with low strikes usually trade at a higher implied volatility than the average. A
  put with a 60–70% barrier is exposed to exactly that, so the margins here are probably too low.
- **No jumps and no volatility clustering.** GBM underestimates sudden large falls.
- **A few days can decide the result.** Temenos moved more than 15% on three days of the year before its
  product was fixed. With them the volatility is 40%, without them 23%, and the break-even lies in between.
  More generally, leaving out the three largest daily moves of each share turns four of the five positive
  margins negative.
- **Fixing prices.** The initial levels match the closing price for most shares. Lonza differs by 2.2%, Sandoz
  (Vontobel) by 1.0% and Cembra and Geberit by up to 0.2%. Their term sheets explain it: the levels were fixed
  in the morning (at 09:40 for the ZKB product and at 08:53 for Vontobel), not at the close.
- **Dividends** are unknown in advance and approximated by a constant yield.
- **Interest rates** are flat at zero instead of a SARON curve.
- **Issuer credit risk.** A BRC is unsecured debt. Each 1% of credit spread adds up to about one point per
  year to the margin, and part of that is fair compensation for the risk, not profit.
- **Quanto.** The UBS product pays in CHF on two shares quoted in EUR. The correlation between those shares
  and the exchange rate is taken as zero.
- **Issuer call.** The issuer is assumed to call whenever the model says it is cheaper. Real decisions also
  depend on its hedging and funding.
- **Meaning of the margin.** It includes hedging, structuring and distribution costs as well as model
  error. It is not the issuer's net profit.
- **Extraction.** The terms were first read by an LLM. The author then compared the main values of all six
  products with their PDFs, and three of them were also checked against the full text (see `data/README.md`).

## Setup

Requires Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
python scripts/run_analysis.py   # about two minutes; rewrites results/ and the tables above
```

To estimate volatilities from downloaded prices first:

```bash
pip install -e ".[data]"
python scripts/update_market_inputs.py
```

## Layout

```
src/brc_pricing/
  black_scholes.py   closed formulas
  simulation.py      random paths, confidence intervals, Brownian bridge
  product.py         what a product and a market are
  monte_carlo.py     pricer for any product
  backward.py        second pricer for one share, without simulation
  margin.py          fair value, margin, break-even volatility, vega
  terms.py           loads and audits the term sheets
  history.py         volatility, correlation and dividends from past prices
notebooks/           one per phase, with explanations and figures
scripts/             download of prices and full analysis
tests/               validation against known results, and repo rules
data/                extracted parameters (issuer PDFs stay local, see data/README.md)
results/             tables and figure produced by the analysis
```

## How this project was built

I chose the question and the scope, set the phases and the validation each one had to pass, and ran the tests
and the analysis on my own machine. The code, tests and notebooks were written with Claude
(Anthropic), which also read the term sheets.

## Author

Pablo Carmona Martínez, Data Science and Engineering student at Universidad de Murcia (Erasmus at THI
Ingolstadt).
