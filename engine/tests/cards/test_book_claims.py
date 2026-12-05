"""Synthetic batch-1 book-claim cases and control draws."""

from collections.abc import Sequence
from dataclasses import FrozenInstanceError
from typing import cast

import numpy as np
import pytest
from engine.cards import (
    BookClaimCounts,
    BookClaimPopulation,
    Zone,
    batch1_signals,
    card_book_claim,
    card_costs,
    card_sim_config,
    run_card,
)
from engine.cards._book_claims import (
    _Band,
    _claim_status,
    _counts,
    _Outcome,
    _two_proportion_z,
    _zone_draw,
    _zone_events,
    _zone_outcome,
)
from engine.cards._swing import SwingSeries
from engine.cards._types import _Prices, _SideBars
from engine.clock import build_h4
from engine.indicators import atr
from engine.sim import Direction
from numpy.random import Generator, default_rng

from ._fixtures import BASE, SIDES, UP_BAR, Bar, candles
from .test_failures import _CONGESTION, _RUN
from .test_pullbacks import _PULLBACK
from .test_zones import _BROKEN, _MERGE

_EMPTY = BookClaimCounts()


def _on_side(population: BookClaimPopulation, side: Direction) -> BookClaimCounts:
    return population.long if side == "long" else population.short


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("inside_bars", [2, 3], ids=["control", "card"])
@pytest.mark.parametrize(
    ("following", "expected"),
    [
        (((8, 11, 7, 10),), BookClaimCounts(1, 1)),
        (((10, 11, 7, 8),), BookClaimCounts(1)),
        (((8, 11, 7, 8),), BookClaimCounts(1)),
        ((), BookClaimCounts(excluded_past_end=1)),
    ],
    ids=["success", "failure", "doji", "past_end"],
)
def test_h041_uses_breakout_direction_even_when_gap_bar_colour_is_opposite(
    side: Direction,
    inside_bars: int,
    following: tuple[Bar, ...],
    expected: BookClaimCounts,
) -> None:
    # The gap bar closes strictly below the prior low and has a bullish body.
    data = candles(
        ((10, 14, 9, 10), *_CONGESTION[:inside_bars], (7, 11, 7, 8), *following),
        side,
    )
    result = card_book_claim("H-041", data, root_seed=2026)
    observed = result.primary if inside_bars == 3 else result.control
    other = result.control if inside_bars == 3 else result.primary
    assert _on_side(observed, side) == expected
    assert observed.pooled == expected
    assert other.pooled == _EMPTY


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("tail", "expected"),
    [
        (((13, 15, 12, 14),) * 50, BookClaimCounts(1, 1)),
        (
            ((12, 12, 11, 12),) * 3 + ((13, 15, 12, 14),) * 47,
            BookClaimCounts(1),
        ),
        (((15, 16, 13, 15),) * 50, _EMPTY),
        (((13, 15, 12, 14),) * 49, BookClaimCounts(excluded_past_end=1)),
        (
            ((15, 16, 13, 15),) * 49 + ((13, 15, 12, 14),),
            BookClaimCounts(excluded_past_end=1),
        ),
        (((8, 9, 7, 8),) * 52, _EMPTY),
    ],
    ids=[
        "success",
        "first_touch_only",
        "no_touch",
        "life_past_end",
        "touch_past_end",
        "flipped",
    ],
)
def test_h042_card_uses_one_first_touch_in_fixed_life(
    side: Direction, tail: tuple[Bar, ...], expected: BookClaimCounts
) -> None:
    result = card_book_claim("H-042", candles((*_BROKEN, *tail), side), root_seed=2026)
    assert _on_side(result.primary, side) == expected
    assert result.primary.pooled == expected
    control = result.control.pooled
    assert (
        control.cases
        + control.no_touch_draws
        + control.excluded_past_end
        + control.dropped_draws
    ) == 10 * expected.cases


@pytest.mark.parametrize("side", SIDES)
def test_h042_card_first_touch_gap_fails_before_recovery(
    side: Direction, monkeypatch: pytest.MonkeyPatch
) -> None:
    zones = batch1_signals(candles(_BROKEN, side)).zones
    # Keep the breakout generation eligible so the gap tests its outcome,
    # independent of the live-zone flip that a gap would otherwise cause.
    monkeypatch.setattr(
        "engine.cards._book_claims._retests", lambda *_: (zones, (), ())
    )
    gap = (8, 9, 7, 8)
    recovery = (14, 15, 13, 14)
    data = candles((*_BROKEN, gap, *(recovery,) * 49), side)
    result = card_book_claim("H-042", data, root_seed=2026)
    assert result.primary.pooled == _on_side(result.primary, side) == BookClaimCounts(1)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("trailing_bars", "expected"),
    [(2, BookClaimCounts(1, 1)), (1, BookClaimCounts(excluded_past_end=1))],
    ids=["ends_on_last_bar", "ends_one_past_last_bar"],
)
def test_h042_card_counts_touch_window_at_end_of_data(
    side: Direction, trailing_bars: int, expected: BookClaimCounts
) -> None:
    clear = (15, 16, 13, 15)
    touch = (12, 12, 11, 12)
    data = candles((*_BROKEN, *(clear,) * 48, touch, *(clear,) * trailing_bars), side)
    result = card_book_claim("H-042", data, root_seed=2026)
    assert result.primary.pooled == _on_side(result.primary, side) == expected


@pytest.mark.parametrize("side", SIDES)
def test_h042_merged_generation_counts_separately(side: Direction) -> None:
    data = candles(
        (
            *_BROKEN,
            *_MERGE,
            (15, 16, 14, 15),
            (15, 16, 12, 15),
            *((15, 16, 14.5, 15),) * 55,
        ),
        side,
    )
    result = card_book_claim("H-042", data, root_seed=2026)
    assert (
        result.primary.pooled == _on_side(result.primary, side) == BookClaimCounts(2, 2)
    )


def _control_fixture(
    rows: Sequence[Bar], side: Direction = "long", states: Sequence[int] | None = None
) -> _SideBars:
    data = candles(rows, side)
    prices = _Prices.for_side(data, side)
    swing = SwingSeries(
        np.asarray(states if states is not None else [0] * len(rows), dtype=np.int8),
        np.zeros(len(rows), dtype=bool),
        (),
        (),
    )
    return _SideBars(side, prices, swing, np.ones(len(rows)))


@pytest.mark.parametrize("side", SIDES)
def test_h042_gap_through_bottom_fails_before_later_recovery(side: Direction) -> None:
    rows = (
        (10, 11, 9, 10),
        (8, 8, 7, 8),
        (5, 5, 4, 5),
        (9, 10, 7, 9),
        *((10, 11, 9, 10),) * 47,
    )
    bars = _control_fixture(rows, side)
    band = _Band(6, 8) if side == "long" else _Band(-94, -92)
    assert _zone_outcome(bars.prices, band, 0) == "failure"


class _RepeatedIndex:
    def __init__(self, index: int) -> None:
        self.index = index
        self.calls = 0

    def integers(self, upper: int) -> int:
        assert 0 <= self.index < upper
        self.calls += 1
        return self.index


_DRAW_BAR: Bar = (10, 11, 9, 10)
_DRAW_TOUCH: Bar = (9, 10, 8, 9)


@pytest.mark.parametrize("side", SIDES)
def test_h042_control_first_touch_gap_fails_before_recovery(side: Direction) -> None:
    # The draw band is [6, 8] in the buy fixture, so the first touch gaps below it.
    gap = (5, 5, 4, 5)
    bars = _control_fixture((_DRAW_BAR, gap, *(_DRAW_BAR,) * 49), side)
    rng = _RepeatedIndex(0)
    outcome = _zone_draw(bars, (2, 2), 0, cast(Generator, rng), {})
    assert rng.calls == 1
    assert _counts([outcome]) == BookClaimCounts(1)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("trailing_bars", "expected"),
    [(2, BookClaimCounts(1, 1)), (1, BookClaimCounts(excluded_past_end=1))],
    ids=["ends_on_last_bar", "ends_one_past_last_bar"],
)
def test_h042_control_counts_touch_window_at_end_of_data(
    side: Direction, trailing_bars: int, expected: BookClaimCounts
) -> None:
    rows = (*(_DRAW_BAR,) * 49, _DRAW_TOUCH, *(_DRAW_BAR,) * trailing_bars)
    bars = _control_fixture(rows, side)
    rng = _RepeatedIndex(0)
    outcome = _zone_draw(bars, (2, 2), 0, cast(Generator, rng), {})
    assert rng.calls == 1
    assert _counts([outcome]) == expected


@pytest.mark.parametrize(
    ("base_state", "requested", "expected"),
    [(0, 0, "success"), (1, 1, "success"), (-1, -1, "success"), (1, 0, "dropped")],
)
def test_h042_control_matches_state_after_draw_bar_including_undefined(
    base_state: int, requested: int, expected: _Outcome
) -> None:
    rows = (_DRAW_BAR, _DRAW_TOUCH, *(_DRAW_BAR,) * 49)
    bars = _control_fixture(rows, states=(base_state, -1, *(1,) * 49))
    rng = _RepeatedIndex(0)
    assert _zone_draw(bars, (2, 2), requested, cast(Generator, rng), {}) == expected
    assert rng.calls == (1 if expected == "success" else 100)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("zone_bottom", "expected"),
    [(9, "success"), (8.999, "dropped"), (7.99, "dropped")],
    ids=["one_atr", "below_one_atr", "overlap"],
)
def test_h042_control_gap_is_from_band_edge(
    side: Direction, zone_bottom: float, expected: _Outcome
) -> None:
    bars = _control_fixture((_DRAW_BAR, _DRAW_TOUCH, *(_DRAW_BAR,) * 49), side)
    bottom, top = (zone_bottom, 10) if side == "long" else (90, 100 - zone_bottom)
    active = {0: (Zone(0, bottom, top, 0, (), None, None, False),)}
    rng = _RepeatedIndex(0)
    assert _zone_draw(bars, (2, 2), 0, cast(Generator, rng), active) == expected
    assert rng.calls == (1 if expected == "success" else 100)


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (((10, 11, 8, 10), *(_DRAW_BAR,) * 50), "dropped"),
        ((_DRAW_BAR,) * 51, "no_touch"),
        ((*(_DRAW_BAR,) * 50, _DRAW_TOUCH), "excluded"),
    ],
    ids=["already_touches", "no_touch", "touch_window_past_end"],
)
def test_h042_control_requires_strict_clearance_and_reports_unused_draws(
    rows: tuple[Bar, ...], expected: _Outcome
) -> None:
    bars = _control_fixture(rows)
    rng = _RepeatedIndex(0)
    assert _zone_draw(bars, (2, 2), 0, cast(Generator, rng), {}) == expected
    assert rng.calls == (100 if expected == "dropped" else 1)


def test_h042_event_order_is_breakout_then_buy_before_sell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    zones = (
        Zone(0, 8, 9, 2, (), 10, "short", False),
        Zone(1, 6, 7, 3, (), 11, "long", False),
        Zone(2, 4, 5, 4, (), 10, "long", False),
    )
    monkeypatch.setattr(
        "engine.cards._book_claims._retests", lambda *_: (zones, (), ())
    )
    long = _control_fixture((_DRAW_BAR,) * 12)
    short = _control_fixture((_DRAW_BAR,) * 12, "short")
    events = _zone_events(long, short)
    assert [(event.breakout, event.bars.side) for event in events] == [
        (10, "long"),
        (10, "short"),
        (11, "long"),
    ]


def test_h042_seed_children_follow_event_order_and_replay() -> None:
    size = 300
    synthetic = default_rng(312)
    close = 100 + np.cumsum(synthetic.integers(-5, 6, size))
    open_ = close + synthetic.integers(-3, 4, size)
    high = np.maximum(open_, close) + synthetic.integers(0, 5, size)
    low = np.minimum(open_, close) - synthetic.integers(0, 5, size)
    data = candles(np.column_stack((open_, high, low, close)).astype(float))

    result = card_book_claim("H-042", data, root_seed=2026)
    assert result == card_book_claim("H-042", data, root_seed=2026)
    assert result.control == BookClaimPopulation(
        BookClaimCounts(4, 4, dropped_draws=44, no_touch_draws=2),
        BookClaimCounts(34, 34, dropped_draws=2, no_touch_draws=4),
    )
    changed = card_book_claim("H-042", data, root_seed=2027)
    assert result.primary == changed.primary
    assert result.control != changed.control


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("length", "first", "expected"),
    [
        (5, (9, 11, 7, 9), BookClaimCounts(1, 1)),
        (5, (8, 10, 5, 8), BookClaimCounts(1)),
        (5, (8, 11, 5, 8), BookClaimCounts(1, s5=1)),
        (5, (8, 10, 6, 8), BookClaimCounts(1)),
        (4, (9, 11, 7, 9), BookClaimCounts(excluded_past_end=1)),
    ],
    ids=["above_first", "below_first", "s5", "neither", "past_end"],
)
def test_h043_strict_first_hit_after_failure_bar(
    side: Direction, length: int, first: Bar, expected: BookClaimCounts
) -> None:
    reversal = (7, 10, 6, 10)
    data = candles(
        (*BASE, UP_BAR, *_RUN, reversal, first, *((8, 10, 6, 8),) * (length - 1)),
        side,
    )
    result = card_book_claim("H-043", data, root_seed=2026)
    assert result.primary.pooled == _on_side(result.primary, side) == expected
    assert result.reversal_split is not None
    assert result.reversal_split.full_reversal == result.primary
    assert result.reversal_split.other.pooled == _EMPTY


@pytest.mark.parametrize("side", SIDES)
def test_h043_includes_busy_signal_but_lag_uses_placed_orders(side: Direction) -> None:
    data = candles(
        (
            *BASE,
            UP_BAR,
            *_RUN,
            (7, 10, 6, 10),
            (10, 14, 9, 12),
            (13, 14, 11, 11),
            (12, 13, 9, 9),
            (10, 11, 7, 7),
            (8, 10, 6.5, 8),
            *((10, 10, 7, 10),) * 6,
        ),
        side,
    )
    detected = batch1_signals(data)
    config = card_sim_config(card_costs(data, build_h4(data).session_dates))
    run = run_card(
        "H-043", data, detected, atr(data.high, data.low, data.close), config
    )
    assert (run.counters.placed, run.counters.skipped_busy) == (1, 1)
    assert [(s.signal_index, s.anchor_index) for s in detected.signals["H-043"]] == [
        (17, 14),
        (22, 18),
    ]
    result = card_book_claim("H-043", data, root_seed=2026)
    assert _on_side(result.primary, side) == BookClaimCounts(2, 1)
    # Only L=3 gives two controls, at bars 18 and 23, on this sequence.
    assert _on_side(result.control, side) == BookClaimCounts(2)
    assert result.reversal_split is not None
    assert _on_side(result.reversal_split.full_reversal, side) == BookClaimCounts(1, 1)
    assert _on_side(result.reversal_split.other, side) == BookClaimCounts(1)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("length", "first", "expected"),
    [
        (10, (8, 14, 6, 8), BookClaimCounts(1, 1)),
        (10, (8, 13, 3, 8), BookClaimCounts(1)),
        (10, (8, 14, 3, 8), BookClaimCounts(1, s5=1)),
        (10, (8, 13, 5, 8), BookClaimCounts(1)),
        (9, (8, 14, 6, 8), BookClaimCounts(excluded_past_end=1)),
    ],
    ids=["above_first", "below_first", "s5", "neither", "past_end"],
)
def test_h044a_strict_first_hit_uses_p1_high_and_p3_low(
    side: Direction, length: int, first: Bar, expected: BookClaimCounts
) -> None:
    data = candles(
        (*BASE, UP_BAR, *_PULLBACK, first, *((8, 13, 5, 8),) * (length - 1)), side
    )
    result = card_book_claim("H-044A", data, root_seed=2026)
    assert _on_side(result.primary, side) == expected


@pytest.mark.parametrize("side", SIDES)
def test_h044a_counts_pattern_that_never_signals(side: Direction) -> None:
    data = candles(
        (*BASE, UP_BAR, *_PULLBACK[:2], (10, 11, 5, 6), *((3, 4, 3, 3),) * 10),
        side,
    )
    assert not batch1_signals(data).signals["H-044A"]
    result = card_book_claim("H-044A", data, root_seed=2026)
    assert _on_side(result.primary, side) == BookClaimCounts(1)


@pytest.mark.parametrize("side", SIDES)
def test_h044a_counts_overlapping_patterns_separately(side: Direction) -> None:
    data = candles(
        (*BASE, UP_BAR, *_PULLBACK, (5, 9, 4, 8), *((8, 13, 5, 8),) * 10), side
    )
    result = card_book_claim("H-044A", data, root_seed=2026)
    assert _on_side(result.primary, side) == BookClaimCounts(2, 1)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("p3_low", [4, 3], ids=["equal_extensions", "growing"])
def test_h044a_control_counts_equal_or_growing_pattern_without_signal(
    side: Direction, p3_low: float
) -> None:
    data = candles(
        (*BASE, UP_BAR, *_PULLBACK[:2], (6, 10, p3_low, 9), *((8, 14, 6, 8),) * 10),
        side,
    )
    result = card_book_claim("H-044A", data, root_seed=2026)
    assert result.primary.pooled == _EMPTY
    assert _on_side(result.control, side) == BookClaimCounts(1, 1)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("p3_low", [5, 4], ids=["card", "control"])
def test_h044a_limit_equality_allows_later_strict_target_hit(
    side: Direction, p3_low: float
) -> None:
    p3 = (6, 10, p3_low, 9)
    limit_touch = (8, 12, p3_low, 8)
    target_hit = (8, 14, p3_low + 1, 8)
    window = (limit_touch, target_hit, *((8, 13, 6, 8),) * 8)
    data = candles((*BASE, UP_BAR, *_PULLBACK[:2], p3, *window), side)
    result = card_book_claim("H-044A", data, root_seed=2026)
    observed = result.primary if p3_low == 5 else result.control
    other = result.control if p3_low == 5 else result.primary
    assert observed.pooled == _on_side(observed, side) == BookClaimCounts(1, 1)
    assert other.pooled == _EMPTY


def test_claim_requires_a_strictly_larger_pooled_share() -> None:
    primary = BookClaimPopulation(BookClaimCounts(10, 5), BookClaimCounts(20, 10))
    control = BookClaimPopulation(BookClaimCounts(20, 5), BookClaimCounts(20, 15))
    assert primary.long.share == 0.5
    assert control.long.share == 0.25
    assert primary.pooled.share == control.pooled.share == 0.5
    assert _claim_status(primary.pooled, control.pooled) == "fail"


def test_claim_threshold_accepts_30_cases_and_rejects_29_in_either_population() -> None:
    primary = BookClaimCounts(30, 16)
    control = BookClaimCounts(30, 15)
    assert _claim_status(primary, control) == "pass"
    assert _claim_status(BookClaimCounts(29, 16), control) == "inconclusive"
    assert _claim_status(primary, BookClaimCounts(29, 15)) == "inconclusive"


def test_claim_comparison_uses_integers_when_float_shares_round_equal() -> None:
    cases = 2**56
    primary = BookClaimCounts(cases, cases // 2 + 1)
    control = BookClaimCounts(cases, cases // 2)
    assert primary.share == control.share
    assert _claim_status(primary, control) == "pass"


def test_reported_z_uses_pooled_variance_and_upper_tail() -> None:
    # 15/20 versus 10/20 gives pooled p=0.625 and variance=0.0234375.
    z, p = _two_proportion_z(BookClaimCounts(20, 15), BookClaimCounts(20, 10))
    assert z == pytest.approx(1.632993161855452)
    assert p == pytest.approx(0.0512352174298747)


@pytest.mark.parametrize(("first", "second"), [(0, 0), (30, 30), (None, 1), (1, None)])
def test_reported_z_is_absent_for_empty_or_degenerate_populations(
    first: int | None, second: int | None
) -> None:
    primary = _EMPTY if first is None else BookClaimCounts(30, first)
    control = _EMPTY if second is None else BookClaimCounts(30, second)
    assert _two_proportion_z(primary, control) == (None, None)


def test_h044b_returns_frozen_report_only_result_without_candle_computation() -> None:
    result = card_book_claim("H-044B", candles(()), root_seed=2026)
    assert result.status == "report_only"
    assert result.primary.pooled == result.control.pooled == _EMPTY
    assert (result.z, result.p, result.reversal_split) == (None, None, None)
    with pytest.raises(FrozenInstanceError):
        setattr(result, "status", "pass")
