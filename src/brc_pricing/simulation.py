"""Random paths of one or several shares under geometric Brownian motion (GBM)."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Estimate:
    """A Monte Carlo result with its standard error."""

    mean: float
    stderr: float

    @property
    def ci95(self) -> tuple[float, float]:
        return self.mean - 1.96 * self.stderr, self.mean + 1.96 * self.stderr

    def contains(self, value: float, n_sigma: float = 1.96) -> bool:
        return abs(value - self.mean) <= n_sigma * self.stderr


def estimate(samples: np.ndarray, antithetic: bool = False) -> Estimate:
    """Mean and standard error.

    With antithetic paths the second half mirrors the first, so samples i and i + n/2 are
    not independent. Averaging each pair first gives n/2 independent values.
    """
    samples = np.asarray(samples, dtype=float)
    if antithetic:
        half = len(samples) // 2
        samples = 0.5 * (samples[:half] + samples[half:])
    return Estimate(samples.mean(), samples.std(ddof=1) / np.sqrt(len(samples)))


def control_variate(samples: np.ndarray, control: np.ndarray, control_mean: float) -> np.ndarray:
    """Remove from `samples` the part of the noise explained by a control with known mean."""
    cov = np.cov(samples, control)
    return samples - cov[0, 1] / cov[1, 1] * (control - control_mean)


def terminal_prices(s0, t, r, q, vol, n, rng) -> np.ndarray:
    """S_T sampled exactly from its lognormal distribution. No time steps are needed."""
    z = rng.standard_normal(n)
    return s0 * np.exp((r - q - 0.5 * vol**2) * t + vol * np.sqrt(t) * z)


def correlated_normals(corr: np.ndarray, n: int, rng, antithetic: bool = True) -> np.ndarray:
    """n draws of standard normals with the given correlation matrix, shape (n, assets).

    Cholesky: if corr = L L^T and z has independent entries, then L z has correlation corr.
    """
    chol = np.linalg.cholesky(np.asarray(corr, dtype=float))
    if antithetic:
        half = rng.standard_normal((n // 2, len(chol)))
        z = np.concatenate([half, -half])
    else:
        z = rng.standard_normal((n, len(chol)))
    return z @ chol.T


def bridge_hit_probability(x0, x1, log_barrier, vol, dt):
    """Probability that a log-price going from x0 to x1 in dt touched the barrier in between.

    Both ends can be above the barrier and the path may still have crossed it. For a
    Brownian bridge that probability is known exactly, and it does not depend on the drift.
    """
    up0 = np.maximum(x0 - log_barrier, 0.0)
    up1 = np.maximum(x1 - log_barrier, 0.0)
    return np.exp(-2.0 * up0 * up1 / (vol**2 * dt))
