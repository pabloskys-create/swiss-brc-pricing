# data/

| Path | In git? | Content |
|---|---|---|
| `term_sheets/` | no | Issuer PDFs, kept locally only |
| `prices/` | no | Share prices downloaded by `scripts/update_market_inputs.py` |
| `brc_terms.csv` | yes | One row per product: terms extracted from the issuer's document, with its URL |
| `brc_underlyings.csv` | yes | One row per share of each product: initial, strike and barrier levels |
| `market_inputs.csv` | yes | Volatility and dividend yield estimates, with their source |
| `correlations.csv` | yes | Correlations between the shares of a product (created by the script) |

`.gitignore` works as an allow-list here: anything new in this folder stays local
unless it is explicitly added. `tests/test_repo_rules.py` checks this.

## How the terms were extracted

An LLM read the public documents on 23 December 2026 and the values were typed into the CSV
files. The author then compared the main values of the six products with the PDFs. For `CH1512001905`,
`CH1559730325` and `CH1446520277`, the stored values were also searched for in the full text of the
document, and all of them were found. `brc_pricing.terms.audit` checks
that each sheet agrees with itself: levels against percentages, ratios against strikes, coupons
against the 30/360 day count, tax components against the coupon, and the order of the dates.

Points of interpretation:

- An empty cell means that the document does not state the value.
- `CH1512001905`: the issue price is 99%. The document contradicts itself on distribution fees: "Costs and
  Charges" says that the issue price does not include them, and the legal notice at the end says that
  commissions are included. The first statement is used here. It does not change the margin, which is
  measured against the 99%.
- `CH1526275529`: the barrier is observed from the payment date, not from the initial fixing. The
  document gives an "expiration date", which is used as the final fixing.
- `CH1559730325`: the document does not give the amount of each coupon. They were computed with
  the 30/360 day count and add up to the printed total (15.234%).
- `CH1446520277`: the four 2.00% coupons add up to 8.00%, the accrued amount of 7.9558% p.a. over
  362 days.
- `yahoo_ticker` is not in the documents. It was added to download prices.
