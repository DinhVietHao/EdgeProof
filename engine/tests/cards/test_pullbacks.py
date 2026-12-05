from datetime import timedelta

import pytest
from engine.cards import batch1_signals, swing_series
from engine.clock import build_h4, raw_to_et
from engine.sim import Direction

from ._fixtures import BASE, SIDES, UP_BAR, Bar, candles

_PULLBACK: tuple[Bar, ...] = (
    (11, 13, 10, 11),
    (10, 12, 7, 8),
    (6, 10, 5, 9),
)


@pytest.mark.parametrize("side", SIDES)
def test_h044a_p3_signals_overlapping_patterns_in_newest_first_order(
    side: Direction,
) -> None:
    result = batch1_signals(
        candles((*BASE, UP_BAR, *_PULLBACK, (5, 9, 4, 8), (3, 3.5, 2, 3.5)), side)
    )
    p3, overlapping = result.signals["H-044A"]
    key = int(side == "short")
    assert (p3.side, p3.signal_index, p3.anchor_index, p3.setup_ids) == (
        side,
        17,
        14,
        (34 + key,),
    )
    assert (overlapping.side, overlapping.signal_index, overlapping.anchor_index) == (
        side,
        18,
        15,
    )
    assert overlapping.setup_ids == (36 + key, 34 + key)
    assert result.h1_swing.state[17] == (-1 if side == "long" else 1)


@pytest.mark.parametrize("side", SIDES)
def test_h044a_exact_half_wick_can_signal_but_zero_range_cannot(
    side: Direction,
) -> None:
    result = batch1_signals(
        candles((*BASE, UP_BAR, *_PULLBACK[:2], (10, 11, 5, 8), (7, 7, 7, 7)), side)
    )
    (signal,) = result.signals["H-044A"]
    assert signal.signal_index == 17


@pytest.mark.parametrize("side", SIDES)
def test_h044a_rejects_undefined_anchor_even_if_signal_bar_turns_to_side(
    side: Direction,
) -> None:
    result = batch1_signals(
        candles((*BASE, (10, 11, 8, 10), *_PULLBACK[:2], (6, 16, 5, 14)), side)
    )
    assert not result.signals["H-044A"]


def test_h044a_drops_opposite_side_conflicts() -> None:
    result = batch1_signals(
        candles((*BASE, UP_BAR, *_PULLBACK, (7, 9, 6, 8), (8, 12, 7, 9), (8, 14, 7, 9)))
    )
    assert result.both_side_conflicts["H-044A"] == 1
    assert all(signal.signal_index != 20 for signal in result.signals["H-044A"])
    assert not any(
        count for card, count in result.both_side_conflicts.items() if card != "H-044A"
    )


_H4_PIVOT: tuple[Bar, ...] = (
    *((10, 20, 10, 10),) * 12,
    (10, 18, 3, 10),
    (9, 18, 6, 10),
    (11, 21, 7, 15),
    (9, 18, 9, 9),
    (8, 18, 7, 9),
    (4, 18, 3, 5),
    (5, 20, 4, 10),
    (10, 22, 4, 15),
)


@pytest.mark.parametrize("side", SIDES)
def test_h044b_confirming_h4_close_is_visible_at_equal_h1_close_and_equality_passes(
    side: Direction,
) -> None:
    data = candles(_H4_PIVOT, side)
    h4 = build_h4(data)
    assert h4.last_closed_h4[18:20] == (3, 4)
    assert h4.h4[4].scheduled_close == raw_to_et(data.ts[19]) + timedelta(hours=1)
    swing = swing_series(
        [bar.high for bar in h4.h4],
        [bar.low for bar in h4.h4],
        [bar.close for bar in h4.h4],
    )
    pivots = swing.pivot_lows if side == "long" else swing.pivot_highs
    assert len(pivots) == 1 and pivots[0].confirm_index == 4
    assert pivots[0].price == (3 if side == "long" else 97)
    result = batch1_signals(data)
    (signal,) = result.signals["H-044B"]
    assert (
        signal.side,
        signal.signal_index,
        signal.anchor_index,
        signal.setup_ids,
    ) == (side, 19, 14, (34 + int(side == "short"),))
    assert not batch1_signals(candles(_H4_PIVOT[:-1], side)).signals["H-044B"]


@pytest.mark.parametrize("side", SIDES)
def test_h044b_skips_pattern_whose_minimum_strictly_breaks_confirmed_pivot(
    side: Direction,
) -> None:
    result = batch1_signals(
        candles(
            (
                *_H4_PIVOT,
                (10, 18, 10, 11),
                (9, 18, 8, 10),
                (3, 18, 2, 11),
                (5, 19, 4, 13),
            ),
            side,
        )
    )
    candidate = 44 + int(side == "short")
    assert [
        s.signal_index for s in result.signals["H-044B"] if candidate in s.setup_ids
    ] == []
    assert result.h1_swing.state[19] == (1 if side == "long" else -1)


@pytest.mark.parametrize("side", SIDES)
def test_h044b_growing_bars_join_then_first_nonjoin_locks_limit(
    side: Direction,
) -> None:
    result = batch1_signals(
        candles(
            (
                *_H4_PIVOT,
                (11, 18, 10, 12),
                (10, 18, 9, 12),
                (9, 18, 7, 12),
                (8, 18, 4, 12),
                (11, 18, 4, 10),
                (6, 10, 0, 9),
            ),
            side,
        )
    )
    candidate = 44 + int(side == "short")
    matches = [
        s.signal_index for s in result.signals["H-044B"] if candidate in s.setup_ids
    ]
    assert matches == [25]


@pytest.mark.parametrize("side", SIDES)
def test_h044b_join_moves_limit_and_wrong_anchor_cannot_pass(
    side: Direction,
) -> None:
    bars: tuple[Bar, ...] = (
        *_H4_PIVOT,
        (11, 18, 10, 12),
        (10, 18, 9, 12),
        (9, 18, 7, 12),
        (8, 18, 4, 12),
        (5, 6, 4, 6),
    )
    result = batch1_signals(candles(bars, side))
    key = int(side == "short")
    assert any(
        44 + key in s.setup_ids
        for s in result.signals["H-044B"]
        if s.signal_index == 24
    )
    bars = (*_H4_PIVOT[:14], (11, 18, 7, 15), *_H4_PIVOT[15:])
    assert not batch1_signals(candles(bars, side)).signals["H-044B"]
