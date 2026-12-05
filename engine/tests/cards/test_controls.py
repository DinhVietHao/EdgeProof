"""Card control predicates, including timing, price boundaries and mirrors."""

from collections.abc import Sequence
from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
from engine.cards import CardSignal, SwingSeries, Zone
from engine.cards._controls import (
    _active_zone_bars,
    _anchor_lag,
    _congestion_controls,
    _ControlBars,
    _eligible_bar,
    _pullback_controls,
    _trend_controls,
    _zone_control,
    _zone_controls,
)
from engine.cards._types import _Prices, _SideBars
from engine.clock import build_h4, raw_to_et
from engine.sim import Direction

from ._fixtures import SIDES, Bar, candles

_INSIDE: Bar = (9, 11, 7, 9)
_FORMATION: Bar = (8, 10, 5, 6)
_ABOVE: Bar = (12, 13, 11, 12)
_BELOW: Bar = (7, 8, 6, 7)
_PIN: Bar = (14, 15, 10, 14)
_PULLBACK_START: tuple[Bar, ...] = (_INSIDE, (11, 14, 10, 11), (10, 13, 9, 9))
_H4_CONTROL: tuple[Bar, ...] = (
    *((10, 20, 10, 10),) * 12,
    (10, 18, 3, 10),
    (9, 18, 6, 10),
    (11, 21, 7, 15),
    (9, 18, 9, 9),
    (8, 18, 6, 9),
    (4, 18, 3, 5),
    (5, 20, 4, 10),
    (10, 22, 4, 15),
    _INSIDE,
)


def _side_bars(
    rows: Sequence[Bar],
    side: Direction,
    *,
    states: Sequence[int] | None = None,
    volatility: Sequence[float] | None = None,
) -> _SideBars:
    sign = 1 if side == "long" else -1
    state = np.asarray(states if states is not None else [1] * len(rows), dtype=np.int8)
    swing = SwingSeries(sign * state, np.zeros(len(rows), dtype=np.bool_), (), ())
    atr = (
        np.ones(len(rows))
        if volatility is None
        else np.asarray(volatility, dtype=float)
    )
    return _SideBars(side, _Prices.for_side(candles(rows, side), side), swing, atr)


@pytest.mark.parametrize("side", SIDES)
def test_h041_reads_two_bars_back_regardless_of_signal_colour(side: Direction) -> None:
    data = _side_bars(
        (_INSIDE, _INSIDE, _INSIDE, (10, 11, 7, 8), _INSIDE),
        side,
        states=(0, 1, -1, 1, 1),
    )
    (signal,) = _congestion_controls(data)
    assert (signal.signal_index, signal.anchor_index, signal.side) == (3, 1, side)
    expected = (11.02, 6.98) if side == "long" else (88.98, 93.02)
    assert (signal.entry_bid, signal.sl_bid) == pytest.approx(expected)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("inside_count", [2, 3])
def test_h041_excludes_the_bar_after_a_breakout_of_at_least_three_inside_bars(
    side: Direction, inside_count: int
) -> None:
    rows = (_INSIDE,) * (inside_count + 1) + (_FORMATION, _INSIDE, _INSIDE)
    controls = {s.signal_index for s in _congestion_controls(_side_bars(rows, side))}
    assert (inside_count + 2 in controls) == (inside_count == 2)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("bad_atr", [float("nan"), float("inf"), 0.0, -1.0])
def test_common_eligibility_requires_next_bar_positive_range_and_finite_positive_atr(
    side: Direction, bad_atr: float
) -> None:
    rows = (_INSIDE, _INSIDE, (9, 9, 9, 9), _INSIDE, _INSIDE)
    bars = _side_bars(rows, side, volatility=(1, bad_atr, 1, 1, 1))
    assert [i for i in range(len(rows)) if _eligible_bar(bars, i)] == [0, 3]
    assert [s.signal_index for s in _congestion_controls(bars)] == [3]


@pytest.mark.parametrize("side", SIDES)
def test_h042_unbroken_zone_is_active_through_fix_plus_50(side: Direction) -> None:
    data = candles((_INSIDE,) * 4 + (_FORMATION,) + (_INSIDE,) * 53, side)
    zones = dict(_active_zone_bars(_Prices.for_side(data, "long")))
    assert not zones[3]
    assert zones[4][0].fixed_index == 4
    assert zones[54][0].breakout_index is None
    assert not zones[55]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("flipped", [False, True])
def test_h042_broken_life_uses_latest_breakout_inclusive_of_50(
    side: Direction, flipped: bool
) -> None:
    tail = (_BELOW,) * 53 if flipped else (_ABOVE,) * 53
    data = candles((_INSIDE,) * 4 + (_FORMATION, _ABOVE) + tail, side)
    zones = dict(_active_zone_bars(_Prices.for_side(data, "long")))
    anchor = 6 if flipped else 5
    assert zones[anchor + 50][0].flipped == flipped
    assert zones[anchor + 50][0].breakout_index == anchor
    assert not zones[anchor + 51]


@pytest.mark.parametrize("side", SIDES)
def test_h042_zone_dies_on_second_invalidation(side: Direction) -> None:
    rows = (_INSIDE,) * 4 + (_FORMATION, _ABOVE, _BELOW, _ABOVE, _ABOVE)
    data = candles(rows, side)
    zones = dict(_active_zone_bars(_Prices.for_side(data, "long")))
    assert zones[6][0].flipped
    assert not zones[7]


@pytest.mark.parametrize("side", SIDES)
def test_h042_anchor_lag_rounds_half_up_for_placed_orders_by_side(
    side: Direction,
) -> None:
    flipped = CardSignal("H-042", side, 23, 20, 10, 8, (1,), ("flipped",))
    normal = replace(flipped, signal_index=24, tags=())
    other_side: Direction = "short" if side == "long" else "long"
    opposite = replace(normal, side=other_side, anchor_index=24)
    assert _anchor_lag((flipped, normal, opposite), side) == 4
    assert _anchor_lag((opposite,), other_side) == 1
    assert _anchor_lag((opposite,), side) is None


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("bounds", "eligible"),
    [((7, 9), True), ((11, 12), True), ((9, 11), False), ((8, 9.1), False)],
)
def test_h042_requires_at_least_one_atr_from_every_zone(
    side: Direction, bounds: tuple[float, float], eligible: bool
) -> None:
    data = _side_bars((_INSIDE, _PIN, _INSIDE), side)
    bottom, top = bounds if side == "long" else (100 - bounds[1], 100 - bounds[0])
    closer = Zone(1, bottom, top, 1, (), None, None, False)
    far = replace(closer, zone_id=0, bottom=50, top=51)
    signal = _zone_control(data, 1, (far, closer), 1)
    assert (signal is not None) == eligible
    if signal is not None:
        assert (signal.side, signal.anchor_index, signal.setup_ids, signal.tags) == (
            side,
            0,
            (),
            ("pin_bar",),
        )


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("bar", "tag"),
    [
        ((10, 14, 10, 13.5), "engulfing"),
        ((9, 13, 9, 11.25), "piercing"),
        (_PIN, "pin_bar"),
    ],
)
def test_h042_control_requires_a_named_retest_candle(
    side: Direction, bar: Bar, tag: str
) -> None:
    prior: Bar = (12, 13, 10, 10)
    data = _side_bars(
        (_INSIDE, prior, bar, _INSIDE, _INSIDE), side, states=(0, 1, 1, 1, 1)
    )
    signal = _zone_control(data, 2, (), 1)
    assert signal is not None and tag in signal.tags
    assert _zone_control(data, 2, (), 2) is None
    assert _zone_control(data, 2, (), None) is None
    assert _zone_control(data, 3, (), 1) is None


def test_h042_pool_omits_a_side_with_no_placements() -> None:
    rows = (_INSIDE, _PIN, _INSIDE)
    pools = _zone_controls(
        _side_bars(rows, "long"), _side_bars(rows, "short"), (1, None)
    )
    assert [signal.signal_index for signal in pools.long] == [1]
    assert not pools.short


@pytest.mark.parametrize("side", SIDES)
def test_h043_anchor_lag_rounds_even_count_median_half_up(side: Direction) -> None:
    first = CardSignal("H-043", side, 10, 8, 10, 8, (), ())
    second = replace(first, signal_index=20, anchor_index=17)
    other_side: Direction = "short" if side == "long" else "long"
    opposite = replace(first, side=other_side, anchor_index=5)
    assert _anchor_lag((first, second, opposite), side) == 3
    assert _anchor_lag((first, second, opposite), other_side) == 5


@pytest.mark.parametrize("side", SIDES)
def test_h043_shared_lag_floors_a_same_bar_placement_at_one(side: Direction) -> None:
    # Use a synthetic same-bar anchor to exercise the shared lower bound.
    signal = CardSignal("H-043", side, 10, 10, 10, 8, (), ())
    assert _anchor_lag((signal,), side) == 1


@pytest.mark.parametrize("side", SIDES)
def test_h043_three_bar_lag_changes_the_control_pool_side(side: Direction) -> None:
    rows = (_INSIDE,) * 5
    data = candles(rows, side)
    bars = _side_bars(rows, side, states=(1, 0, -1, 0, 0))
    controls = _ControlBars.from_candles(data, bars.swing, bars.atr, build_h4(data))
    three_back = controls.pools("H-043", (3, 3))
    one_back = controls.pools("H-043", (1, 1))
    current = [s for s in three_back.long + three_back.short if s.signal_index == 3]
    former = [s for s in one_back.long + one_back.short if s.signal_index == 3]
    other_side = "short" if side == "long" else "long"
    assert [(s.side, s.anchor_index) for s in current] == [(side, 0)]
    assert [(s.side, s.anchor_index) for s in former] == [(other_side, 2)]


@pytest.mark.parametrize("side", SIDES)
def test_h043_excludes_undefined_state_at_the_lagged_anchor(side: Direction) -> None:
    data = _side_bars((_INSIDE,) * 6, side, states=(0, 1, 1, 1, 1, 1))
    controls = tuple(_trend_controls(data, 3))
    assert [(s.signal_index, s.anchor_index) for s in controls] == [(4, 1)]


@pytest.mark.parametrize("side", SIDES)
def test_h043_excludes_trend_signal_bars_and_allows_exact_half_body(
    side: Direction,
) -> None:
    rows = (_INSIDE, _INSIDE, _INSIDE, (8, 12, 8, 11), (10, 13, 9, 12), _INSIDE)
    data = _side_bars(rows, side, states=(1, 1, 0, 0, 0, 1))
    (signal,) = _trend_controls(data, 3)
    assert (signal.signal_index, signal.anchor_index, signal.side) == (4, 1, side)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("previous", "prior_atr", "eligible"),
    [
        ((12, 12, 8, 9), 8, False),
        ((12, 12, 8, 9), 8.1, True),
        ((12, 12, 8, 10), 8, True),
    ],
)
def test_h043_prior_countertrend_width_threshold_and_no_extension_requirement(
    side: Direction, previous: Bar, prior_atr: float, eligible: bool
) -> None:
    rows = ((12, 12, 8, 9), _INSIDE, previous, (10, 11, 9, 10), _INSIDE)
    data = _side_bars(
        rows, side, states=(1, 0, -1, 0, 0), volatility=(1, 1, prior_atr, 1, 1)
    )
    controls = tuple(_trend_controls(data, 3))
    assert bool(controls) == eligible


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("low", "a_tags", "b_tags"),
    [
        (7.0, ("growing",), None),
        (8.0, (), ()),
        (8.5, None, ("shrinking",)),
        (9.0, None, None),
    ],
)
def test_h044_equal_extensions_qualify_for_both_and_strict_overlaps_are_tagged(
    side: Direction,
    low: float,
    a_tags: tuple[str, ...] | None,
    b_tags: tuple[str, ...] | None,
) -> None:
    rows = (*_PULLBACK_START, (9, 13, low, 12), (10, 13, 10, 12), _INSIDE)
    data = _side_bars(rows, side)
    pivots = np.full(len(rows), low if side == "long" else low - 100)
    a = {s.signal_index: s for s in _pullback_controls(data, "H-044A", pivots)}
    b = {s.signal_index: s for s in _pullback_controls(data, "H-044B", pivots)}
    assert (a[3].tags if 3 in a else None) == a_tags
    assert (b[4].tags if 4 in b else None) == b_tags
    assert 3 not in b
    if a_tags is not None:
        assert a[3].anchor_index == 0


@pytest.mark.parametrize("side", SIDES)
def test_h044a_kills_before_signal_does_not_revive_and_checks_anchor(
    side: Direction,
) -> None:
    rows = (*_PULLBACK_START, (10, 12, 8, 10), (6, 7, 5, 7), (9, 13, 8, 12), _INSIDE)
    # p3 is a doji with exactly half its range in the lower wick.
    pivots = np.full(len(rows), np.nan)
    controls = tuple(_pullback_controls(_side_bars(rows, side), "H-044A", pivots))
    pattern = 6 + int(side == "short")
    assert [s.signal_index for s in controls if pattern in s.setup_ids] == [3]
    wrong = _side_bars(rows, side, states=(0, 1, 1, 1, 1, 1, 1))
    assert all(
        pattern not in s.setup_ids for s in _pullback_controls(wrong, "H-044A", pivots)
    )


@pytest.mark.parametrize("side", SIDES)
def test_h044b_only_uses_h4_pivot_at_its_confirming_close_and_keeps_equality(
    side: Direction,
) -> None:
    data = candles(_H4_CONTROL, side)
    h4 = build_h4(data)
    assert h4.h4[4].scheduled_close == raw_to_et(data.ts[19]) + timedelta(hours=1)
    bars = _side_bars(_H4_CONTROL, side)
    controls = _ControlBars.from_candles(data, bars.swing, bars.atr, h4).pools(
        "H-044B", (None, None)
    )
    pool = controls.long if side == "long" else controls.short
    pattern = 34 + int(side == "short")
    assert [s.signal_index for s in pool if pattern in s.setup_ids] == [19]


@pytest.mark.parametrize("side", SIDES)
def test_h044b_rejects_minimum_below_h4_pivot_and_never_joins(side: Direction) -> None:
    rows = (*_PULLBACK_START, (9, 13, 8, 12), (7, 13, 6, 12), _INSIDE)
    data = _side_bars(rows, side)
    # The last extension is larger, but is outside the fixed pattern.
    pivot = 8 if side == "long" else -92
    controls = tuple(
        _pullback_controls(data, "H-044B", np.full(len(rows), float(pivot)))
    )
    assert [(s.signal_index, s.setup_ids) for s in controls] == [
        (4, (6 + int(side == "short"),))
    ]
    assert not tuple(
        _pullback_controls(data, "H-044B", np.full(len(rows), pivot + 0.1))
    )


@pytest.mark.parametrize("side", SIDES)
def test_h044a_control_patterns_are_newest_first(side: Direction) -> None:
    rows = (*_PULLBACK_START, (9, 13, 8, 12), (8, 13, 7, 12), _INSIDE)
    data = _side_bars(rows, side)
    signals = tuple(_pullback_controls(data, "H-044A", np.full(len(rows), np.nan)))
    side_bit = int(side == "short")
    assert signals[-1].setup_ids == (8 + side_bit, 6 + side_bit)
    assert signals[-1].anchor_index == 1
