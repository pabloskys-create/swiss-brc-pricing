"""Download share prices and estimate volatility, dividend yield and correlation.

    pip install -e ".[data]"
    python scripts/update_market_inputs.py

Prices are saved in data/prices/ (not in git). Only the derived estimates are written to
data/market_inputs.csv and data/correlations.csv, replacing what was there.
"""

import pandas as pd

from brc_pricing import history, terms

WINDOW = 250


def download(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    import yfinance as yf

    frame = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False, actions=True)
    if frame.empty:
        raise ValueError(f"no data for {ticker}")
    frame.index = pd.to_datetime(frame.index.date)
    return frame[["Close", "Adj Close", "Dividends"]]


def main():
    products, shares = terms.load_terms(), terms.load_underlyings()
    folder = terms.DATA / "prices"
    folder.mkdir(exist_ok=True)
    rows, correlations = [], []
    for isin, row in products.iterrows():
        fixing, adjusted = row.initial_fixing, {}
        for u in shares[isin].itertuples():
            start, end = fixing - pd.DateOffset(months=15), fixing + pd.Timedelta(days=7)
            data = download(u.yahoo_ticker, start, end)
            data.to_csv(folder / f"{isin}_{u.yahoo_ticker}.csv")
            adjusted[u.underlying] = data["Adj Close"]
            close = data["Close"].get(fixing, float("nan"))
            rows.append(
                {
                    "isin": isin,
                    "underlying": u.underlying,
                    "hist_vol": round(history.historical_vol(data["Adj Close"], fixing, WINDOW), 4),
                    "div_yield": round(
                        history.trailing_dividend_yield(data["Dividends"], fixing, u.initial_level),
                        4,
                    ),
                    "vol_window": WINDOW,
                    "as_of": fixing.date(),
                    "fixing_close": round(close, 4),
                    "source": "Yahoo Finance, daily prices before the initial fixing",
                }
            )
            gap = close / u.initial_level - 1
            flag = "  <-- check this one" if not abs(gap) < 0.02 else ""
            print(f"{isin} {u.underlying:13} vol {rows[-1]['hist_vol']:.1%}  "
                  f"close vs term sheet {gap:+.2%}{flag}")  # fmt: skip
        if len(adjusted) > 1:
            corr = history.historical_corr(pd.DataFrame(adjusted), fixing, WINDOW)
            names = list(corr.columns)
            correlations += [
                {"isin": isin, "a": a, "b": b, "corr": round(corr.loc[a, b], 4)}
                for i, a in enumerate(names)
                for b in names[i + 1 :]
            ]
    pd.DataFrame(rows).to_csv(terms.DATA / "market_inputs.csv", index=False)
    pd.DataFrame(correlations).to_csv(terms.DATA / "correlations.csv", index=False)


if __name__ == "__main__":
    main()
