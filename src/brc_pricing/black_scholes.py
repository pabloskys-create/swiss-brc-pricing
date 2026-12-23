"""Closed-form prices. They are the yardstick every simulation is checked against.

Notation: s = spot, k = strike, b = barrier, t = years, r = risk-free rate,
q = dividend yield, vol = annual volatility. All rates are continuously compounded.
"""

import numpy as np
from scipy.stats import norm


def _d1_d2(s, x, t, r, q, vol):
    """d1 and d2 with level x (strike or barrier) inside the logarithm."""
    sd = vol * np.sqrt(t)
    d1 = (np.log(s / x) + (r - q + 0.5 * vol**2) * t) / sd
    return d1, d1 - sd


def call(s, k, t, r, q, vol):
    d1, d2 = _d1_d2(s, k, t, r, q, vol)
    return s * np.exp(-q * t) * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2)


def put(s, k, t, r, q, vol):
    d1, d2 = _d1_d2(s, k, t, r, q, vol)
    return k * np.exp(-r * t) * norm.cdf(-d2) - s * np.exp(-q * t) * norm.cdf(-d1)


def put_vega(s, k, t, r, q, vol):
    """Change in the put price per unit of volatility (divide by 100 for one vol point)."""
    d1, _ = _d1_d2(s, k, t, r, q, vol)
    return s * np.exp(-q * t) * norm.pdf(d1) * np.sqrt(t)


def down_in_put_final(s, k, b, t, r, q, vol):
    """Down-and-in put whose barrier is only checked at maturity (b <= k).

    It pays k - S_T when S_T <= b. This is Black-Scholes with b instead of k in d1, d2.
    """
    d1, d2 = _d1_d2(s, b, t, r, q, vol)
    return k * np.exp(-r * t) * norm.cdf(-d2) - s * np.exp(-q * t) * norm.cdf(-d1)


def down_in_put_continuous(s, k, b, t, r, q, vol):
    """Down-and-in put whose barrier is watched at every instant (b <= k, b <= s).

    Reiner-Rubinstein formula (see Hull, chapter on exotic options).
    """
    sd = vol * np.sqrt(t)
    lam = (r - q + 0.5 * vol**2) / vol**2
    x1 = np.log(s / b) / sd + lam * sd
    y = np.log(b**2 / (s * k)) / sd + lam * sd
    y1 = np.log(b / s) / sd + lam * sd
    df_r, df_q = np.exp(-r * t), np.exp(-q * t)
    return (
        -s * df_q * norm.cdf(-x1)
        + k * df_r * norm.cdf(-x1 + sd)
        + s * df_q * (b / s) ** (2 * lam) * (norm.cdf(y) - norm.cdf(y1))
        - k * df_r * (b / s) ** (2 * lam - 2) * (norm.cdf(y - sd) - norm.cdf(y1 - sd))
    )


def discrete_barrier_shift(b, vol, dt):
    """Broadie-Glasserman-Kou: a down barrier checked every dt behaves like a continuous
    one placed slightly lower. 0.5826 = -zeta(1/2) / sqrt(2 pi)."""
    return b * np.exp(-0.5826 * vol * np.sqrt(dt))
