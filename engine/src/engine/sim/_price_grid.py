"""R12 price-grid rounding for executable order levels."""

from fractions import Fraction
from math import ceil, floor, isfinite
from typing import Literal

from engine.sim.config import Direction

type OrderLevelRole = Literal["entry", "stop", "target"]

_GRID_EPSILON_TICKS = Fraction(1, 10**7)
# At this precision even the grid point rounds to zero in binary64.
_BINARY64_DECIMAL_UNDERFLOW = 324


def round_order_level(
    level: float, *, digits: int, direction: Direction, role: OrderLevelRole
) -> float:
    """Return an R12 price in quote units on the grid of 10**-digits.

    Keep canonical ticks unchanged and snap other levels within 1e-7 of a
    tick. Otherwise round long entries and targets up and long stops down,
    reversing the rule for shorts. Raise ValueError for a nonfinite level or
    invalid decimal precision.
    """
    if not isfinite(level):
        raise ValueError(f"level must be finite, got {level!r}")
    level = float(level)
    if type(digits) is not int or digits < 0:
        raise ValueError(f"digits must be a nonnegative integer, got {digits!r}")
    if digits >= _BINARY64_DECIMAL_UNDERFLOW:
        # Moving by at most one tick cannot change any finite binary64 price.
        return level
    if round(level, digits) == level:
        return level

    scale = 10**digits
    ticks = Fraction(level) * scale
    nearest: int = round(ticks)
    if abs(ticks - nearest) <= _GRID_EPSILON_TICKS:
        index = nearest
    elif (direction == "long") != (role == "stop"):
        index = ceil(ticks)
    else:
        index = floor(ticks)
    return float(round(index / scale, digits))
