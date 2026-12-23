"""Inputs estimated from past prices. Only data from before the fixing date is used."""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def log_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    return np.log(prices.dropna()).diff().dropna()


def historical_vol(prices: pd.Series, before: pd.Timestamp, window: int = 250) -> float:
    """Annualised volatility of the last `window` daily returns before the given date."""
    returns = log_returns(prices[prices.index < before]).tail(window)
    if len(returns) < window:
        raise ValueError(f"only {len(returns)} returns before {before.date()}, need {window}")
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def historical_corr(prices: pd.DataFrame, before: pd.Timestamp, window: int = 250) -> pd.DataFrame:
    """Correlation of daily returns on the days when every share traded."""
    returns = log_returns(prices[prices.index < before]).tail(window)
    if len(returns) < window:
        raise ValueError(f"only {len(returns)} common returns before {before.date()}")
    return returns.corr()


def trailing_dividend_yield(dividends: pd.Series, before: pd.Timestamp, level: float) -> float:
    """Dividends of the previous 12 months over the initial level: a proxy for the future."""
    start = before - pd.DateOffset(years=1)
    recent = dividends[(dividends.index >= start) & (dividends.index < before)]
    return float(recent.sum() / level)
