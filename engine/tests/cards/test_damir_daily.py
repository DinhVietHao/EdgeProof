"""Closed D1 aggregation, execution, and original H1 outage evidence."""

from collections.abc import Sequence
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from math import nan
from typing import Final
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from engine.cards._damir_daily import _build_daily, _daily_timeline
from engine.cards._damir_retest_evidence import DamirSourceWindow
from engine.cards.damir_box import detect_damir_boxes
from engine.cards.damir_retest import DamirD1Run, run_damir_retest
from engine.data import Candles
from engine.sim import SimConfig
from numpy.typing import NDArray

from engine import clock

from ._fixtures import Bar, candles
from .test_damir_box import _REAL_ROWS
from .test_damir_retest import (
    _ACTIVE,
    _ARM,
    _BREAK,
    _END,
    _case_source,
    _CaseInputs,
    _config,
    _rows,
)

_D1: Final = "H-055D1@R12"
_ET = ZoneInfo("America/New_York")
_ATHENS = ZoneInfo("Europe/Athens")
_SETTLEMENT_OPEN = time(16)
_PAD: Bar = (10, 11, 9, 10)


def _weekdays(start: date, count: int) -> list[date]:
    days: list[date] = []
    while len(days) < count:
        if start.weekday() < 5:
            days.append(start)
        start += timedelta(days=1)
    return days


def _raw_labels(opens: Sequence[datetime]) -> NDArray[np.datetime64]:
    return np.array(
        [
            stamp.replace(tzinfo=_ET).astimezone(_ATHENS).replace(tzinfo=None)
            for stamp in opens
        ],
        dtype="datetime64[m]",
    )


def _at_16(days: Sequence[date]) -> list[datetime]:
    return [datetime.combine(day, _SETTLEMENT_OPEN) for day in days]


def _source(opens: Sequence[datetime], rows: Sequence[Bar] | None = None) -> Candles:
    return replace(
        candles(rows if rows is not None else [_PAD] * len(opens)),
        ts=_raw_labels(opens),
        volume_kind="tick",
        source_sha256="test-d1-source",
    )


def _d1_fixture(
    monkeypatch: pytest.MonkeyPatch,
    rows: Sequence[Bar],
    opens: Sequence[datetime],
    *,
    reflected: bool = False,
) -> Candles:
    return replace(
        _case_source(monkeypatch, rows, _CaseInputs(reflected=reflected)),
        ts=_raw_labels(opens),
    )


def _run_fixture(
    monkeypatch: pytest.MonkeyPatch,
    rows: Sequence[Bar],
    days: Sequence[date],
    config: SimConfig | None = None,
) -> DamirD1Run:
    return run_damir_retest(
        _d1_fixture(monkeypatch, rows, _at_16(days)),
        hypothesis=_D1,
        config=config,
    )


def test_r21_et_boundary_volume_source_spans_and_closed_partials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opens = [
        datetime(2025, 1, 2, 16),
        datetime(2025, 1, 2, 17),
        datetime(2025, 1, 3, 15),
        datetime(2025, 1, 5, 18),
        datetime(2025, 1, 6, 14),
    ]
    rows: tuple[Bar, ...] = (
        (10, 11, 9, 10),
        (20, 22, 19, 21),
        (21, 25, 18, 24),
        (30, 31, 29, 30),
        (30, 32, 28, 31),
    )
    source = replace(
        _source(opens, rows), volume=np.array([1.0, 2.0, 7.0, 10.0, 100.0])
    )
    convert = Mock(wraps=clock.raw_to_et)
    monkeypatch.setattr(clock, "raw_to_et", convert)
    run = run_damir_retest(source, hypothesis=_D1)
    assert [entry.args[0] for entry in convert.call_args_list] == list(source.ts)
    assert [bar.period_start for bar in run.d1_bars] == [
        date(2025, 1, 2),
        date(2025, 1, 3),
    ]
    assert [
        (bar.first_h1_index, bar.last_h1_index, bar.n_h1) for bar in run.d1_bars
    ] == [(0, 0, 1), (1, 2, 2)]
    day = run.candles
    assert day.ts.tolist() == [datetime(2025, 1, 2, 17), datetime(2025, 1, 3, 17)]
    assert day.open.tolist() == [10, 20]
    assert day.high.tolist() == [11, 25]
    assert day.low.tolist() == [9, 18]
    assert day.close.tolist() == [10, 24]
    assert day.volume.tolist() == [1, 9]
    assert (day.volume_kind, day.source_sha256, day.timezone) == (
        "tick",
        source.source_sha256,
        _ET.key,
    )
    for column in (day.ts, day.open, day.high, day.low, day.close, day.volume):
        with pytest.raises(ValueError, match="WRITEABLE"):
            column.setflags(write=True)


def test_r21_close_equal_to_final_h1_close_is_kept() -> None:
    source = _source([datetime(2025, 1, 5, 18), datetime(2025, 1, 6, 16)])
    (closed,) = run_damir_retest(source, hypothesis=_D1).d1_bars
    assert closed.period_start == date(2025, 1, 6)
    assert (closed.first_h1_index, closed.last_h1_index, closed.n_h1) == (0, 1, 2)
    partial = _source([datetime(2025, 1, 5, 18), datetime(2025, 1, 6, 15)])
    run = run_damir_retest(partial, hypothesis=_D1)
    assert run.d1_bars == () and len(run.sim.balance) == 0


@pytest.mark.parametrize(
    ("labels", "error"),
    (
        (("2025-01-06T18:01",), "whole hour"),
        (("2025-01-06T18:00", "2025-01-06T18:00"), "row 1"),
        (("2025-01-06T18:00", "2025-01-06T17:00"), "row 1"),
        (("NaT",), "row 0"),
        (("2025-01-04T00:00",), "closed market"),
    ),
)
def test_r21_rejects_invalid_raw_h1_clock(labels: tuple[str, ...], error: str) -> None:
    source = replace(
        candles([_PAD] * len(labels)), ts=np.array(labels, dtype="datetime64[m]")
    )
    with pytest.raises(ValueError, match=error):
        run_damir_retest(source, hypothesis=_D1)


def test_r21_empty_input_and_raw_ohlc_validation_before_aggregation() -> None:
    empty = run_damir_retest(candles([]), hypothesis=_D1)
    assert not empty.records and not empty.d1_bars and not empty.sim.events
    source = _source([datetime(2025, 1, 6, 14), datetime(2025, 1, 6, 16)])
    invalid = replace(source, high=np.array([9.0, 11.0]))
    with pytest.raises(ValueError, match="row 0: invalid OHLC"):
        run_damir_retest(invalid, hypothesis=_D1)
    with pytest.raises(ValueError, match="row 0: invalid OHLC"):
        run_damir_retest(replace(source, low=np.array([nan, 9.0])), hypothesis=_D1)


def test_r21_detects_boxes_with_real_d1_swings_atr_and_execution_rows() -> None:
    days = _weekdays(date(2024, 10, 28), len(_REAL_ROWS))
    source = _source(_at_16(days), _REAL_ROWS)
    run = run_damir_retest(source, hypothesis=_D1)
    assert run.detection == detect_damir_boxes(run.candles, profile="first_break")
    (box,) = run.detection.boxes
    assert (box.origin_bar, box.form_bar, box.end_bar) == (14, 22, 23)
    assert (box.bottom, box.top) == (7.5, 12.25)


def test_r21_d1_costs_mark_observed_transitions_wednesday_and_final_row() -> None:
    opens = [
        datetime(2024, 12, 30, 16),
        datetime(2024, 12, 31, 16),
        datetime(2025, 1, 1, 16),
        datetime(2025, 1, 3, 16),
    ]
    run = run_damir_retest(_source(opens), hypothesis=_D1)
    costs = run.sim.config.costs
    assert costs.rollover is not None
    assert costs.rollover.tolist() == [True, True, True, False]
    rate = -(0.075 * 10 * 100 / 365)
    assert [costs.swap_at(row, "long") for row in range(4)] == [
        rate,
        rate,
        rate * 3,
        0.0,
    ]
    assert [costs.swap_at(row, "short") for row in range(4)] == [0.0] * 4
    assert (
        run_damir_retest(_source(opens[:3]), hypothesis=_D1).sim.config.costs.swap_at(
            2, "long"
        )
        == 0.0
    )


def test_r21_d1_config_vectors_must_match_execution_rows() -> None:
    source = _source([datetime(2025, 1, 6, 15), datetime(2025, 1, 6, 16)])
    config = _config()
    bad = replace(config, costs=replace(config.costs, spread=np.zeros(2)))
    with pytest.raises(ValueError, match="spread shape"):
        run_damir_retest(source, hypothesis=_D1, config=bad)


@pytest.mark.parametrize("exit_on_fill", (False, True))
def test_r21_fill_session_decides_year_and_swap_follows_exits(
    monkeypatch: pytest.MonkeyPatch, exit_on_fill: bool
) -> None:
    rows = _rows(_ACTIVE + 2)
    rows[_ACTIVE] = (9.5, 10.5, 5.0 if exit_on_fill else 9.0, 9.5)
    rows[_ACTIVE + 1] = (9.5, 10.5, 5.0, 9.5)
    days = _weekdays(date(2024, 11, 28), len(rows))
    opens = _at_16(days)
    opens[_ACTIVE] = datetime(2024, 12, 31, 17)
    source = _d1_fixture(monkeypatch, rows, opens, reflected=True)
    run = run_damir_retest(source, hypothesis=_D1)
    (record,) = run.records
    (trade,) = run.sim.trades
    order = record.order
    assert order is not None and order.exit is not None
    assert order.outcome.kind == "filled" and order.outcome.bar == _ACTIVE
    assert order.fill_date == date(2025, 1, 1) and order.fill_year == 2025
    assert clock.raw_to_et(source.ts[_ACTIVE]).date() == date(2024, 12, 31)
    assert trade.fill_bar == _ACTIVE
    assert order.exit.bar == (_ACTIVE if exit_on_fill else _ACTIVE + 1)
    rate = -(0.075 * run.candles.close[_ACTIVE] * 100 / 365) * 3
    assert trade.swap_total == (0 if exit_on_fill else rate * trade.initial_lot)


def test_r21_life_and_depth_count_observed_d1_rows_across_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows()
    days = _weekdays(date(2025, 1, 6), len(rows) + 6)
    del days[_BREAK + 1 : _BREAK + 7]
    run = _run_fixture(monkeypatch, rows, days, _config())
    (record,) = run.records
    assert record.first_break is not None and record.first_break.window_end == _END
    assert record.window is not None and record.window.initiative_passed
    assert record.intent is not None and record.intent.bar == _ARM
    assert record.intent.pending_bars == _END - _ARM
    assert record.order is not None and record.order.outcome.kind == "expired"
    assert record.order.outcome.bar == record.order.logical_end_bar == _END
    assert record.order.outcome.reason is None and record.order.order_gap_span
    assert (days[_END] - days[_BREAK]).days > _END - _BREAK


def test_r24_open_final_session_does_not_supply_next_d1_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows(_ARM + 1)
    days = _weekdays(date(2025, 1, 6), len(rows))
    opens = _at_16(days)
    opens[-1] -= timedelta(hours=1)
    _case_source(monkeypatch, rows[:-1])
    run = run_damir_retest(_source(opens, rows), hypothesis=_D1)
    (record,) = run.records
    assert len(run.d1_bars) == _ARM + 1
    assert record.reason == "no_next_bar" and record.decision_bar == _ARM
    assert record.intent is None and record.order is None


@pytest.mark.parametrize(("tail_rows", "fits"), ((198, False), (199, True)))
def test_r25_r26_d1_controls_and_race_use_d1_rows_and_keep_later_touches(
    monkeypatch: pytest.MonkeyPatch, tail_rows: int, fits: bool
) -> None:
    rows = _rows(_ACTIVE + tail_rows)
    rows[_ACTIVE] = (10, 13, 5, 11.5)
    rows[_ACTIVE + 1] = (9.5, 10, 9, 9.5)
    run = _run_fixture(
        monkeypatch, rows, _weekdays(date(2025, 1, 6), len(rows)), _config()
    )
    (record,) = run.records
    assert isinstance(record.window, DamirSourceWindow)
    window = record.window
    assert (window.raw_high_bar, window.raw_low_bar) == (_ACTIVE, _ACTIVE)
    assert [touch.bar for touch in window.touches] == [_ACTIVE, _ACTIVE + 1]
    assert [touch.race_fits for touch in window.touches] == [fits, False]
    assert record.order is not None and record.order.exit is not None
    assert record.order.exit.bar == _ACTIVE
    anchor = window.control_anchors[0]
    assert (anchor.bar, anchor.next_bar, anchor.break_extreme_bar) == (
        _BREAK + 1,
        _BREAK + 2,
        _BREAK,
    )
    assert anchor.next_bar is not None
    assert run.d1_bars[anchor.bar].last_h1_index == anchor.bar
    assert run.d1_bars[anchor.next_bar].first_h1_index == anchor.next_bar


@pytest.mark.parametrize(("friday_hour", "flag"), ((16, False), (15, True)))
def test_r27_d1_gap_uses_original_hourly_opens_for_72h_boundary(
    friday_hour: int, flag: bool
) -> None:
    source = _source(
        [
            datetime(2025, 1, 3, 12),
            datetime(2025, 1, 3, friday_hour),
            datetime(2025, 1, 6, 16),
        ]
    )
    daily = _build_daily(source)
    assert (daily.candles.ts[1] - daily.candles.ts[0]) == np.timedelta64(72, "h")
    timeline = _daily_timeline(source, daily, execute_d1=True)
    assert timeline.spans_gap(0, 1) is flag
    assert not timeline.spans_gap(1, 1)


@pytest.mark.parametrize(
    ("friday", "monday", "flag"),
    (
        ("2019-11-01T23:00", "2019-11-04T23:00", True),
        ("2019-03-08T23:00", "2019-03-11T23:00", False),
        ("2024-11-01T22:00", "2024-11-04T22:00", False),
        ("2024-11-01T22:00", "2024-11-04T23:00", True),
    ),
)
def test_r27_gap_uses_elapsed_time_across_dst(
    friday: str, monday: str, flag: bool
) -> None:
    # A later observation closes Monday even for the fixture ending before 17:00 ET.
    next_day = np.datetime64(monday, "D") + np.timedelta64(1, "D")
    tuesday = next_day + np.timedelta64(23, "h")
    source = replace(
        candles([_PAD] * 3),
        ts=np.array([friday, monday, tuesday], dtype="datetime64[m]"),
    )
    daily = _build_daily(source)
    assert _daily_timeline(source, daily, execute_d1=True).spans_gap(0, 1) is flag


def test_r27_d1_gap_view_can_keep_order_while_excluding_trade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows(_ACTIVE + 1)
    rows[_ACTIVE] = (9.5, 10, 9, 9.5)
    rows[_ACTIVE + 1] = (10, 13, 9, 10)
    days = _weekdays(date(2025, 1, 6), len(rows) + 7)
    days = days[: _ACTIVE + 1] + days[-1:]
    run = _run_fixture(monkeypatch, rows, days, _config())
    (record,) = run.records
    assert record.order is not None
    assert not record.gap_span and not record.order.order_gap_span
    assert record.order.trade_gap_span is True
    assert run.gap_excluded.setups == (record,)
    assert run.gap_excluded.orders == (record.order,)
    assert len(run.sim.trades) == 1 and run.gap_excluded.trades == ()
