"""Small exact statistics for counts read from run files. Pure Python.

- `wilson_ci`: confidence interval for a rate counted once per unit (k of n).
- `mcnemar_exact`: paired comparison of two yes/no outcomes on the same units.

Moved here on 2026-12-07 from scripts/ci_headline.py and scripts/probe_types.py, which
each carried their own copy; the formulas are unchanged.
"""
from __future__ import annotations

import math


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for `successes` out of `n` (z=1.96: 95%).

    Unlike the textbook p +/- z * sqrt(p(1-p)/n), it stays sensible at 0/100 or 1/100:
    0 successes gives [0, z^2 / (n + z^2)], not [0, 0]. With n == 0 there is nothing to
    estimate and both ends are NaN."""
    if n < 0 or not 0 <= successes <= max(n, 0):
        raise ValueError(f"need 0 <= successes <= n, got successes={successes}, n={n}")
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts: `b` units where only
    the first outcome is yes, `c` where only the second is.

    If the two outcomes were equally likely, each discordant unit would fall on either
    side with probability 1/2, so the smaller count is Binomial(b + c, 1/2). The p-value
    is twice that lower tail, capped at 1. With no discordant units there is no evidence
    of a difference: p = 1.0."""
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts must be >= 0, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(p, 1.0)
