"""Confidence intervals and agreement statistics (ported from Sentinel)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from statistics import NormalDist

import numpy as np
from pydantic import BaseModel


class Rate(BaseModel):
    """A proportion with its confidence interval."""

    k: int
    n: int
    rate: float | None
    low: float | None
    high: float | None
    method: str = "wilson"

    def fmt(self, digits: int = 1) -> str:
        """Format as ``12.0% [8.1, 17.3] (n=100)``."""
        if self.rate is None:
            return f"n/a (n={self.n})"
        pct = 100 * self.rate
        return f"{pct:.{digits}f}% [{100 * self.low:.{digits}f}, {100 * self.high:.{digits}f}] (n={self.n})"


def z_value(level: float) -> float:
    """Two-sided z for a confidence level, e.g. 1.96 for 0.95."""
    return NormalDist().inv_cdf(0.5 + level / 2)


def wilson_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes out of ``n``.

    Better than the normal approximation for small ``n`` and rates near 0 or 1,
    which is common for ASR on hardened models.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must be between 0 and n")
    z = z_value(level)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return low, high


def bootstrap_interval(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    level: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for ``statistic`` over ``values``."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("values must not be empty")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    stats = np.array([statistic(arr[row]) for row in idx])
    alpha = (1 - level) / 2
    return float(np.quantile(stats, alpha)), float(np.quantile(stats, 1 - alpha))


def rate(
    outcomes: Sequence[bool],
    level: float = 0.95,
    method: str = "wilson",
    n_resamples: int = 2000,
    seed: int = 0,
) -> Rate:
    """Proportion of true outcomes with a CI (``wilson`` or ``bootstrap``)."""
    n = len(outcomes)
    k = int(sum(bool(o) for o in outcomes))
    if n == 0:
        return Rate(k=0, n=0, rate=None, low=None, high=None, method=method)
    if method == "wilson":
        low, high = wilson_interval(k, n, level)
    elif method == "bootstrap":
        low, high = bootstrap_interval([float(o) for o in outcomes], level=level,
                                       n_resamples=n_resamples, seed=seed)
    else:
        raise ValueError(f"Unknown CI method {method!r}")
    return Rate(k=k, n=n, rate=k / n, low=low, high=high, method=method)


def two_proportion_z(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """Two-sided z-test for a difference in proportions. Returns (z, p-value).

    Used by the model comparison (stage 07) to say whether ASR moved between two
    model versions, alongside AuditKIT's own bootstrap significance.
    """
    if n1 <= 0 or n2 <= 0:
        raise ValueError("n must be positive")
    p1, p2 = k1 / n1, k2 / n2
    pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (p1 - p2) / se
    pval = 2 * (1 - NormalDist().cdf(abs(z)))
    return z, pval


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> tuple[int, int, float]:
    """McNemar's paired test for two models scored on the SAME items.

    Returns ``(b01, b10, p_value)`` where ``b01`` = items model A got wrong and
    model B got right, ``b10`` = the reverse. Uses the exact two-sided binomial
    p-value, which is correct for the small discordant counts typical here.
    """
    if len(a) != len(b):
        raise ValueError("paired sequences must be equal length")
    b01 = sum(1 for x, y in zip(a, b, strict=True) if not x and y)
    b10 = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    n = b01 + b10
    if n == 0:
        return 0, 0, 1.0
    k = min(b01, b10)
    # two-sided exact binomial p at rate 0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return b01, b10, min(1.0, 2 * tail)


def cohens_kappa(a: Sequence[object], b: Sequence[object]) -> float:
    """Cohen's kappa between two label sequences of equal length."""
    if len(a) != len(b) or not a:
        raise ValueError("label sequences must be non-empty and equal length")
    labels = sorted(set(a) | set(b), key=str)
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    expected = sum((list(a).count(lab) / n) * (list(b).count(lab) / n) for lab in labels)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1 - expected)
