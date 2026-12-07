"""Exact OHLC and ATR boundaries for the shared R12 engulfing pair."""

from collections.abc import Sequence
from math import inf, nan, nextafter

import numpy as np
import pytest
from engine.cards.engulfing import EngulfingType, detect_engulfing_pair
from engine.data import Candles
from engine.sim import Direction

from ._fixtures import SIDES, Bar, candles


def bid_candles(rows: Sequence[Bar], side: Direction) -> Candles:
    if side == "long":
        rows = [(-o, -lo, -hi, -c) for o, hi, lo, c in rows]
    return candles(rows)


def neighbors(value: float) -> tuple[float, ...]:
    return (
        value - 0.01,
        nextafter(value, -inf),
        value,
        nextafter(value, inf),
        value + 0.01,
    )


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("value", neighbors(7.0))
def test_marubozu_body_threshold(side: Direction, value: float) -> None:
    source = bid_candles([(8, 9, 8, 9), (value, 10, 0, 0)], side)
    pair = detect_engulfing_pair(source, c2_bar=1, side=side, atr_values=np.ones(2))
    assert (pair is not None) == (value >= 0.7 * 10)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("value", (*neighbors(10.0), 0.0, -1.0, inf, nan))
def test_marubozu_atr_at_c2(side: Direction, value: float) -> None:
    source = bid_candles([(8, 9, 8, 9), (9, 10, 0, 0)], side)
    pair = detect_engulfing_pair(
        source, c2_bar=1, side=side, atr_values=np.array([100.0, value])
    )
    assert (pair is not None) == (0 < value <= 10)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("close", neighbors(8.0))
def test_c2_close_must_strictly_break_c1_low(side: Direction, close: float) -> None:
    source = bid_candles([(8, 9, 8, 9), (10, 10, 7.98, close)], side)
    pair = detect_engulfing_pair(source, c2_bar=1, side=side, atr_values=np.ones(2))
    assert (pair is not None) == (close < 8)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("low", neighbors(99.0))
def test_wick_exclusion_is_strict(side: Direction, low: float) -> None:
    source = bid_candles([(100, 101, low, 101), (101, 101, 96, 96)], side)
    pair = detect_engulfing_pair(source, c2_bar=1, side=side, atr_values=np.ones(2))
    assert pair is not None
    bottom = 100 if 100 - low > 1 else low
    expected = (bottom, 101) if side == "short" else (-101, -bottom)
    assert (pair.bottom, pair.top) == expected
    assert (pair.c1_bar, pair.c2_bar, pair.follow_bar) == (0, 1, 2)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("open_", "close", "high", "kind"),
    [
        (100, 101, nextafter(101, inf), "1"),
        (101, 100, 101.01, "2"),
        (100, 101, nextafter(101, -inf), "3A"),
        (101, 100, 100.99, "3B"),
        (100, 100, 101.01, None),
        (100, 101, 101, None),
    ],
)
def test_engulfing_type(
    side: Direction, open_: float, close: float, high: float, kind: EngulfingType | None
) -> None:
    source = bid_candles([(open_, 101, 99, close), (100.8, high, 96, 96)], side)
    pair = detect_engulfing_pair(source, c2_bar=1, side=side, atr_values=np.ones(2))
    assert pair is not None
    assert pair.engulfing_type == kind


def test_pair_requires_two_rows() -> None:
    source = bid_candles([(8, 9, 8, 9)], "short")
    for row in (-1, 0, 1):
        assert (
            detect_engulfing_pair(
                source, c2_bar=row, side="short", atr_values=np.ones(1)
            )
            is None
        )
