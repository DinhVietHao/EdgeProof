"""Exact Holm arithmetic, input order and probability validation."""

from fractions import Fraction
from typing import cast

import pytest
from engine.multiple_testing import HolmAdjustment, exact_holm


def test_exact_holm_preserves_input_order_and_ranks_ties_by_input_order() -> None:
    assert exact_holm(
        (Fraction(1), Fraction(1, 50), Fraction(1, 50), Fraction(1, 100)),
        Fraction(1, 20),
    ) == (
        HolmAdjustment(4, Fraction(1), False),
        HolmAdjustment(2, Fraction(3, 50), False),
        HolmAdjustment(3, Fraction(3, 50), False),
        HolmAdjustment(1, Fraction(1, 25), True),
    )


def test_exact_holm_caps_at_one_and_accepts_empty_family() -> None:
    assert exact_holm((Fraction(2, 3), Fraction(3, 4)), Fraction(1)) == (
        HolmAdjustment(1, Fraction(1), True),
        HolmAdjustment(2, Fraction(1), True),
    )
    assert exact_holm((), Fraction(0)) == ()


@pytest.mark.parametrize("increment", [Fraction(0), Fraction(1, 10**30)])
def test_exact_holm_rejects_at_alpha_and_distinguishes_an_exact_step_above(
    increment: Fraction,
) -> None:
    alpha = Fraction(1, 20)
    result = exact_holm((alpha / 2 + increment, Fraction(1)), alpha)[0]
    assert result.adjusted_p == alpha + 2 * increment
    assert result.reject is (increment == 0)


@pytest.mark.parametrize("value", [True, 0, 0.5, None, Fraction(-1, 4), Fraction(5, 4)])
def test_exact_holm_rejects_nonprobabilities_for_p_and_alpha(value: object) -> None:
    probability = cast(Fraction, value)
    with pytest.raises(ValueError, match=r"p_values\[0\]"):
        exact_holm((probability,), Fraction(1, 20))
    with pytest.raises(ValueError, match="alpha"):
        exact_holm((Fraction(0),), probability)
