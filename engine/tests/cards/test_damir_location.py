"""H-055L closed-D1 location boundaries and H1 execution integration."""

from dataclasses import replace
from datetime import date, datetime, timedelta
from math import inf, nan, nextafter
from typing import Final

import numpy as np
import pytest
from engine.cards import damir_box, damir_retest
from engine.cards._damir_daily import _build_daily, _DailyInput
from engine.cards._damir_location import _LocationIndex
from engine.cards._damir_retest_evidence import (
    DamirLocationReason,
    DamirSourceWindow,
    RetestReason,
)
from engine.cards._swing import Pivot, SwingSeries
from engine.cards.damir_box import DamirBox, DamirBoxCandidate, DamirBoxDetection
from engine.cards.damir_retest import run_damir_retest
from engine.data import Candles
from engine.indicators import FloatArray

from engine import clock

from .test_damir_box import _closes, _three_intervals
from .test_damir_daily import _at_16, _source, _weekdays
from .test_damir_retest import _ACTIVE, _ARM, _BREAK, _config, _rows

_L: Final = "H-055L@R12"
_H1: Final = "H-055@R12"
_LAST = 260
_START = _LAST - 249
_PREFIX_H1 = 253
_FORM_H1 = _PREFIX_H1 + 18


@pytest.fixture
def daily() -> _DailyInput:
    return _build_daily(_source(_at_16(_weekdays(date(2024, 1, 3), _LAST + 2))))


def _box(form: int) -> DamirBox:
    pivots = (
        Pivot(12, 1, 2),
        Pivot(10, 2, 3),
        Pivot(12, 3, 4),
        Pivot(10, 4, form),
    )
    return DamirBox(DamirBoxCandidate(0, "rally", pivots, "admitted"), 1, 10, 12)


def _swings(
    count: int, highs: tuple[Pivot, ...], lows: tuple[Pivot, ...]
) -> SwingSeries:
    return SwingSeries(np.zeros(count, np.int8), np.zeros(count, np.bool_), lows, highs)


def _index(
    daily: _DailyInput,
    *,
    highs: tuple[Pivot, ...] = (),
    lows: tuple[Pivot, ...] = (),
    atr: float = 2.0,
) -> _LocationIndex:
    count = len(daily.candles.ts)
    return _LocationIndex.build(daily, np.full(count, atr), _swings(count, highs, lows))


def test_r22_real_h1_formation_close_includes_same_close_d1_pivot() -> None:
    opens = _at_16(_weekdays(date(2024, 1, 3), _LAST + 2))
    opens.insert(_LAST, opens[_LAST] - timedelta(hours=1))
    daily = _build_daily(_source(opens))
    index = _index(daily, highs=(Pivot(11, _LAST - 1, _LAST),))
    before = index.query(_box(_LAST))
    at_close = index.query(_box(_LAST + 1))
    assert (before.last_closed_bar, before.reason, before.witness) == (
        _LAST - 1,
        "no_pivot",
        None,
    )
    assert at_close.last_closed_bar == _LAST and at_close.passed


def test_r22_d1_close_one_minute_after_formation_is_excluded(
    daily: _DailyInput,
) -> None:
    # Actual H1 closes are whole hours. Exercise the scheduled-close join at
    # minute resolution using the same clock primitive as build_d1_w1.
    closes = daily.candles.ts.tolist()
    end = closes[_LAST]
    query = (end - timedelta(minutes=1), end)
    lookup = clock._last_closed(query, closes)
    minute_lookup = replace(daily, last_closed_d1=(_LAST - 1,) * 5 + lookup)
    index = _index(minute_lookup, lows=(Pivot(11, _LAST - 1, _LAST),))
    assert index.query(_box(5)).last_closed_bar == _LAST - 1
    assert index.query(_box(5)).reason == "no_pivot"
    assert index.query(_box(6)).last_closed_bar == _LAST
    assert index.query(_box(6)).passed


def test_r22_no_closed_d1_has_distinct_reason() -> None:
    opens = [datetime(2025, 1, 6, hour) for hour in range(9, 15)]
    daily = _build_daily(_source(opens))
    result = _index(daily).query(_box(5))
    assert result.last_closed_bar == -1
    assert result.reason == "no_closed_d1" and not result.passed
    assert (result.atr, result.start_bar, result.witness) == (None, None, None)


@pytest.mark.parametrize(
    ("end", "reason", "start"),
    ((248, "short_history", None), (249, "passed", 0)),
)
def test_r22_requires_249_index_for_full_250_rows(
    daily: _DailyInput, end: int, reason: DamirLocationReason, start: int | None
) -> None:
    result = _index(daily, highs=(Pivot(11, 3, 4),)).query(_box(end))
    assert (result.last_closed_bar, result.start_bar, result.reason) == (
        end,
        start,
        reason,
    )
    assert result.atr == 2


@pytest.mark.parametrize("atr", (0.0, -1.0, nan, inf))
def test_r22_requires_finite_positive_d1_atr(daily: _DailyInput, atr: float) -> None:
    result = _index(daily, lows=(Pivot(11, 10, 12),), atr=atr).query(_box(_LAST))
    assert (result.reason, result.start_bar, result.atr) == (
        "atr_unavailable",
        _START,
        None,
    )
    assert result.witness is None and not result.passed


def test_r22_uses_atr_on_end_row_and_never_a_later_or_earlier_row(
    daily: _DailyInput,
) -> None:
    index = _index(daily, highs=(Pivot(13, 10, _START),))
    values = np.full(len(daily.candles.ts), 4.0)
    values[_LAST] = 1.0
    result = replace(index, atr_values=values).query(_box(_LAST))
    assert result.atr == 1.0
    assert result.witness is not None and result.witness.distance == 1.0
    assert result.reason == "outside_threshold"


def test_r22_confirmation_at_first_row_counts_and_extreme_may_precede_it(
    daily: _DailyInput,
) -> None:
    early = Pivot(11, 4, _START - 1)
    eligible = Pivot(13, 5, _START)
    future = Pivot(11, _LAST, _LAST + 1)
    index = _index(daily, lows=(early, eligible, future))
    result = index.query(_box(_LAST))
    assert result.start_bar == _START and result.passed
    assert result.witness is not None and result.witness.kind == "low"
    assert result.witness.pivot == eligible
    assert result.first_h1_index == 5


def test_r22_no_pivot_when_only_outside_confirmations_exist(daily: _DailyInput) -> None:
    early = Pivot(11, 4, _START - 1)
    future = Pivot(11, _LAST, _LAST + 1)
    result = _index(daily, highs=(early, future)).query(_box(_LAST))
    assert result.reason == "no_pivot" and result.witness is None
    assert result.first_h1_index == _START and not result.passed


@pytest.mark.parametrize(
    ("price", "distance", "passed"),
    (
        (11.0, 0.0, True),
        (10.0, 0.0, True),
        (12.0, 0.0, True),
        (9.0, 1.0, True),
        (13.0, 1.0, True),
        (nextafter(13.0, inf), nextafter(13.0, inf) - 12.0, False),
        (nextafter(9.0, -inf), 10.0 - nextafter(9.0, -inf), False),
    ),
)
def test_r22_raw_interval_distance_and_exact_half_atr(
    daily: _DailyInput, price: float, distance: float, passed: bool
) -> None:
    pivot = Pivot(price, _LAST - 1, _LAST)
    result = _index(daily, highs=(pivot,)).query(_box(_LAST))
    assert result.witness is not None and result.witness.pivot == pivot
    assert result.witness.distance == distance and result.passed is passed
    assert result.reason == ("passed" if passed else "outside_threshold")


def test_r22_minimum_distance_then_earliest_confirmation_then_stable_id(
    daily: _DailyInput,
) -> None:
    far = Pivot(14, _START, _START + 1)
    first_high = Pivot(12.5, _START, _START + 2)
    second_high = Pivot(9.5, _START + 1, _START + 2)
    same_close_low = Pivot(9.5, _START, _START + 2)
    later_low = Pivot(12.5, _LAST - 1, _LAST)
    result = _index(
        daily, highs=(far, first_high, second_high), lows=(same_close_low, later_low)
    ).query(_box(_LAST))
    assert result.witness is not None
    assert (result.witness.distance, result.witness.pivot_id, result.witness.pivot) == (
        0.5,
        1,
        first_high,
    )
    nearer_low = replace(later_low, price=11.5)
    better = _index(daily, highs=(first_high,), lows=(nearer_low,)).query(_box(_LAST))
    assert better.witness is not None and better.witness.pivot == nearer_low


def test_r22_failed_location_does_not_release_an_admitted_blocker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = _three_intervals(monkeypatch)
    source = _closes([10] * 9, form_close=10)
    primary = run_damir_retest(source, hypothesis=_H1)
    located = run_damir_retest(source, hypothesis=_L)
    assert primary.detection == located.detection == expected
    assert located.detection.candidates[5].status == "overlap_suppressed"
    assert [record.box.candidate.setup_id for record in located.records] == [0, 9]
    assert all(record.reason == "location_failed" for record in located.records)
    assert all(record.box.end_bar is None for record in located.records)


def _l_fixture(
    monkeypatch: pytest.MonkeyPatch, witness_price: float, leg_atr: float
) -> Candles:
    tail = _rows()
    tail[_ACTIVE] = (10, 13, 5, 11.5)
    tail[_ACTIVE + 1] = (9.5, 10, 9, 9.5)
    rows = [(10.0, 11.0, 9.0, 10.0)] * _PREFIX_H1 + tail
    days = _weekdays(date(2024, 1, 3), len(rows) + 6)
    del days[8:15]
    opens = _at_16(days)
    opens.insert(0, opens[0] - timedelta(hours=1))
    source = _source(opens, rows)
    pivots = (
        Pivot(12, _PREFIX_H1 + 14, _PREFIX_H1 + 15),
        Pivot(10, _PREFIX_H1 + 15, _PREFIX_H1 + 16),
        Pivot(12, _PREFIX_H1 + 16, _PREFIX_H1 + 17),
        Pivot(10, _PREFIX_H1 + 17, _FORM_H1),
    )
    candidate = DamirBoxCandidate(7, "rally", pivots, "admitted")
    first = _PREFIX_H1 + _BREAK
    box = DamirBox(candidate, 1, 10, 12, first, "down")

    def atr(high: FloatArray, *_: FloatArray) -> FloatArray:
        if high.size < len(rows):
            return np.full(high.size, 2.0)
        values = np.ones(high.size)
        values[box.origin_bar] = leg_atr
        return values

    def swings(high: FloatArray, *_: FloatArray) -> SwingSeries:
        if high.size < len(rows):
            witness = Pivot(witness_price, 6, _FORM_H1 - 1)
            return _swings(high.size, (witness,), ())
        start = Pivot(12, first - 2, first)
        end = Pivot(8, first + 1, _PREFIX_H1 + _ARM)
        return _swings(high.size, (start,), (end,))

    monkeypatch.setattr(damir_box, "atr", atr)
    monkeypatch.setattr(damir_box, "swing_series", swings)
    monkeypatch.setattr(
        damir_retest,
        "detect_damir_boxes",
        lambda *_, **__: DamirBoxDetection("first_break", (box,), (candidate,), 1, 1),
    )
    return source


@pytest.mark.parametrize(
    ("price", "leg_atr", "reason", "leg_free"),
    (
        (13.0, 1.0, "armed", True),
        (13.0, 1.5, "leg_size", True),
        (nextafter(13.0, inf), 1.0, "location_failed", False),
        (nextafter(13.0, inf), 1.5, "location_failed", False),
    ),
)
def test_r22_r25_r26_l_keeps_location_when_leg_size_is_waived_and_reuses_retest(
    monkeypatch: pytest.MonkeyPatch,
    price: float,
    leg_atr: float,
    reason: RetestReason,
    leg_free: bool,
) -> None:
    source = _l_fixture(monkeypatch, price, leg_atr)
    primary = run_damir_retest(source, hypothesis=_H1, config=_config())
    located = run_damir_retest(source, hypothesis=_L, config=_config())
    (record,) = located.records
    assert (record.reason, record.leg_in_free_eligible) == (reason, leg_free)
    expected_pass = reason != "location_failed"
    assert located.detection == primary.detection
    assert record.location.passed is expected_pass
    assert record.location.atr == 2.0
    assert record.location.last_closed_bar == _FORM_H1 - 1
    assert (
        record.location.witness is not None and record.location.witness.kind == "high"
    )
    assert record.gap_start_bar == record.location.first_h1_index == 7
    assert record.gap_span and located.gap_excluded.setups == ()
    assert isinstance(record.window, DamirSourceWindow)
    assert [touch.bar for touch in record.window.touches] == [
        _PREFIX_H1 + _ACTIVE,
        _PREFIX_H1 + _ACTIVE + 1,
    ]
    if expected_pass:
        assert located.sim == primary.sim
    else:
        assert record.decision_bar == _FORM_H1
        assert (record.intent, record.order) == (None, None)
        assert located.sim.events == ()
