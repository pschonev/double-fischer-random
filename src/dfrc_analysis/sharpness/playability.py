import math
import statistics
from collections.abc import Sequence
from typing import Literal

from dfrc_analysis.utils import generalized_mean

Shape = Literal["linear", "logistic"]

LOGISTIC_HALF_RANGE = 5.0
BISECTION_STEPS = 60
CAP_EPSILON = 1e-9
MIN_SUGGEST_TOTALS = 3


def _sigma(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def ramp(x: float, good: float, cap: float, shape: Shape) -> float:
    """Map x to 1 at or below good and 0 at or above cap, linearly or logistically."""
    t = min(max((x - good) / (cap - good), 0.0), 1.0)
    if shape == "linear":
        return 1.0 - t
    low = _sigma(-LOGISTIC_HALF_RANGE)
    high = _sigma(LOGISTIC_HALF_RANGE)
    steep = _sigma(2 * LOGISTIC_HALF_RANGE * (t - 0.5))
    return 1.0 - (steep - low) / (high - low)


def balance_score(
    eval_cp: int | None, mate: int | None, threshold: int
) -> float | None:
    """Logistic balance of a root eval, as in analysis/eval.py."""
    if mate is not None:
        return 1.0
    if eval_cp is None:
        return None
    return ramp(abs(eval_cp), 0.0, float(threshold), "logistic")


def quadratic_balance(eval_cp: int | None, mate: int | None, zero_at: int) -> float | None:
    """1 - (eval / zero_at)^2, 0 beyond zero_at: flat near 0.00, 0.75 at half of zero_at."""
    if mate is not None:
        return 0.0
    if eval_cp is None:
        return None
    return max(0.0, 1.0 - (eval_cp / zero_at) ** 2)


def forgiveness(
    total: float | None, good: float, cap: float, shape: Shape
) -> float | None:
    """Rescale raw sharpness to [0, 1], where 1 is fully forgiving."""
    if total is None:
        return None
    return ramp(total, good, cap, shape)


def playability(balance: float | None, forgiveness: float | None) -> float | None:
    """Harmonic mean of balance and forgiveness, as in db/build_models.py."""
    if balance is None:
        return None
    if forgiveness is None:
        return 0.0
    return float(generalized_mean(balance, forgiveness, p=-1))


def suggest_cap(
    totals: Sequence[float],
    good: float,
    shape: Shape,
    target: float = 0.5,
) -> float | None:
    """Find the cap at which the median forgiveness equals target, or None."""
    if len(totals) < MIN_SUGGEST_TOTALS:
        return None

    def median_at(cap: float) -> float:
        return statistics.median(ramp(x, good, cap, shape) for x in totals)

    low = good + CAP_EPSILON
    high = good + max(totals) * 10 + 1
    if not median_at(low) <= target <= median_at(high):
        return None
    for _ in range(BISECTION_STEPS):
        mid = (low + high) / 2
        if median_at(mid) < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2
