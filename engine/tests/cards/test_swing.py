import numpy as np
import pytest
from engine.cards import Pivot, swing_series


@pytest.mark.parametrize("sign", [1, -1], ids=["up_then_down", "down_then_up"])
def test_swing_starts_undefined_and_requires_strict_three_bar_breaks(sign: int) -> None:
    highs = [8, 9, 10, 10, 11, 11, 10, 10]
    lows = [4, 5, 6, 4, 4, 4, 3, 3]
    if sign == -1:
        highs, lows = [-low for low in lows], [-high for high in highs]
    result = swing_series(highs, lows, [0] * len(highs))
    assert result.state.dtype == np.int8
    assert result.outside_unchanged.dtype == np.bool_
    assert result.state.tolist() == [0, 0, 0, 0, sign, sign, -sign, -sign]
    expected = (Pivot(11 * sign, 4, 6),)
    assert (result.pivot_highs if sign == 1 else result.pivot_lows) == expected
    assert not (result.pivot_lows if sign == 1 else result.pivot_highs)


@pytest.mark.parametrize(
    ("close", "state", "unchanged"),
    [(5, 1, False), (4, -1, True), (3, -1, True)],
    ids=["flips", "equal_close", "wrong_direction"],
)
@pytest.mark.parametrize("sign", [1, -1], ids=["up_flip", "down_flip"])
def test_swing_outside_bar_uses_close_and_includes_turn_in_pivot(
    close: int, state: int, unchanged: bool, sign: int
) -> None:
    highs, lows = [9, 9, 9, 8, 10], [3, 3, 3, 2, 1]
    if sign == -1:
        highs, lows = [-low for low in lows], [-high for high in highs]
    result = swing_series(highs, lows, [4 * sign] * 4 + [close * sign])
    assert result.state.tolist() == [0, 0, 0, -sign, state * sign]
    assert result.outside_unchanged.tolist() == [False] * 4 + [unchanged]
    pivots = result.pivot_lows if sign == 1 else result.pivot_highs
    assert pivots == (() if unchanged else (Pivot(1 * sign, 4, 4),))


@pytest.mark.parametrize(("close", "state"), [(5, 1), (3, -1), (4, 0)])
def test_swing_first_outside_bar_initializes_from_close(close: int, state: int) -> None:
    result = swing_series([9, 9, 9, 10], [2, 2, 2, 1], [4, 4, 4, close])
    assert result.state.tolist() == [0, 0, 0, state]
    assert result.outside_unchanged.tolist() == [False, False, False, state == 0]
    assert result.pivot_lows == result.pivot_highs == ()


def test_swing_uses_the_leg_start_and_only_three_previous_bars() -> None:
    result = swing_series([15, 10, 10, 10, 9, 9, 11], [4, 4, 4, 2, 3, 3, 3], [6] * 7)
    assert result.state.tolist() == [0, 0, 0, -1, -1, -1, 1]
    assert result.pivot_lows == (Pivot(2, 3, 6),)
