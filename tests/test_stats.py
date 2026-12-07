"""wilson_ci and mcnemar_exact against values worked out independently.

The literal expected values were cross-checked on 2026-12-07 against scipy 1.x, which is
not a dependency of this project:
  scipy.stats.binomtest(k, n).proportion_ci(0.95, method="wilson")   (uses z = 1.959964...)
  scipy.stats.binomtest(min(b, c), b + c, 0.5).pvalue
The tests themselves need only the standard library: the Wilson bounds are also checked
against their defining equation, and the McNemar values are small enough to do by hand.
"""
import math

import pytest

from retractbench.stats import mcnemar_exact, wilson_ci

Z975 = 1.959963984540054   # the 97.5% point of the normal distribution, as scipy uses


@pytest.mark.parametrize("k, n, lo, hi", [
    (0, 100, 0.0, 0.036993498),
    (1, 100, 0.001767432, 0.054486196),
    (45, 100, 0.356145380, 0.547553970),
    (8, 19, 0.231418913, 0.637240965),
    (7, 10, 0.396778147, 0.892208733),
    (19, 19, 0.831820776, 1.0),
])
def test_wilson_matches_scipy_values(k, n, lo, hi):
    got = wilson_ci(k, n, z=Z975)
    assert got == pytest.approx((lo, hi), abs=1e-8)


@pytest.mark.parametrize("k, n", [(1, 100), (45, 100), (8, 19), (3, 7), (50, 50), (0, 12)])
@pytest.mark.parametrize("z", [1.96, 2.5758])
def test_wilson_bounds_solve_the_score_equation(k, n, z):
    """The Wilson limits are the two rates p at which the observed rate is exactly z
    standard errors away: (k/n - p)^2 = z^2 * p * (1 - p) / n."""
    for p in wilson_ci(k, n, z):
        if 0.0 < p < 1.0:   # an end clipped at 0 or 1 is not a root
            assert (k / n - p) ** 2 == pytest.approx(z * z * p * (1 - p) / n, rel=1e-9, abs=1e-15)
    lo, hi = wilson_ci(k, n, z)
    assert 0.0 <= lo <= k / n <= hi <= 1.0


def test_wilson_default_is_z_1_96_and_zero_successes_has_a_closed_form():
    lo, hi = wilson_ci(0, 100)
    assert lo == 0.0
    assert hi == pytest.approx(1.96 ** 2 / (100 + 1.96 ** 2), abs=1e-12)   # 3.8416 / 103.8416
    assert wilson_ci(100, 100) == pytest.approx((1 - hi, 1.0), abs=1e-12)  # mirror image


def test_wilson_with_no_observations_is_nan():
    lo, hi = wilson_ci(0, 0)
    assert math.isnan(lo) and math.isnan(hi)


@pytest.mark.parametrize("k, n", [(-1, 10), (11, 10), (1, 0), (0, -1)])
def test_wilson_refuses_impossible_counts(k, n):
    with pytest.raises(ValueError):
        wilson_ci(k, n)


@pytest.mark.parametrize("b, c, p", [
    (0, 5, 0.0625),          # 2 * 1 / 2^5
    (3, 7, 0.34375),         # 2 * (1 + 10 + 45 + 120) / 2^10 = 352 / 1024
    (2, 9, 0.0654296875),    # 2 * (1 + 11 + 55) / 2^11 = 134 / 2048
    (5, 5, 1.0),             # twice the lower tail exceeds 1: capped
    (1, 0, 1.0),             # one discordant pair says nothing: 2 * 1 / 2
    (48, 1, 100 / 2 ** 49),  # 2 * (1 + 49) / 2^49 = 1.776e-13, the write-up's paired ES value
])
def test_mcnemar_hand_checked_values(b, c, p):
    assert mcnemar_exact(b, c) == pytest.approx(p, rel=1e-12)
    assert mcnemar_exact(c, b) == pytest.approx(p, rel=1e-12)   # two-sided: order doesn't matter


def test_mcnemar_without_discordant_pairs_is_one():
    assert mcnemar_exact(0, 0) == 1.0


def test_mcnemar_refuses_negative_counts():
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 3)
