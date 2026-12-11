"""Exact multiple-testing adjustments independent of trial and card formats."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class HolmAdjustment:
    """A one-based Holm rank, adjusted probability and rejection decision."""

    rank: int
    adjusted_p: Fraction
    reject: bool


def _check_probability(name: str, value: Fraction) -> None:
    if not isinstance(value, Fraction) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a Fraction in [0, 1]: {value!r}")


def exact_holm(
    p_values: Sequence[Fraction], alpha: Fraction
) -> tuple[HolmAdjustment, ...]:
    """Return exact Holm results in input order, with ties ranked in that order.

    Reject at adjusted p <= alpha. Raise ValueError unless every p and alpha
    are Fractions in [0, 1] and p_values is a sequence.
    """
    if not isinstance(p_values, Sequence):
        raise ValueError(f"p_values must be a sequence: {p_values!r}")
    _check_probability("alpha", alpha)
    for index, p_value in enumerate(p_values):
        _check_probability(f"p_values[{index}]", p_value)

    adjusted = Fraction(0)
    ranked = sorted(enumerate(p_values), key=lambda item: item[1])
    results = {}
    for rank, (index, p_value) in enumerate(ranked, start=1):
        adjusted = max(adjusted, min(Fraction(1), (len(ranked) - rank + 1) * p_value))
        results[index] = HolmAdjustment(rank, adjusted, adjusted <= alpha)
    return tuple(results[index] for index in range(len(ranked)))
