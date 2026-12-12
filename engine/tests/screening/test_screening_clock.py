"""Synthetic ET17 session, schedule and final-bar fixtures."""

from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from fractions import Fraction
from typing import cast

import pytest
from engine.screening import HOLDOUT_START_MS, MINUTE_MS, clock
from engine.screening.clock import (
    SCHEDULE_VERSION,
    BarWindow,
    D1Bar,
    ScheduledSession,
    bid_minute_tag,
    build_d1_bars,
    scheduled_minute_count,
    session_bin,
    session_calendar,
    session_key,
)
from engine.screening.data import OHLC, Instrument, M1Row

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MS = timedelta(milliseconds=1)
_FX_MINUTES = 24 * 60
_FLOOR_MINUTES = 1296
_FX = Instrument.EURUSD
_TUESDAY = date(2021, 1, 5)


def _ms(iso_utc: str) -> int:
    return (datetime.fromisoformat(iso_utc + "Z") - _EPOCH) // _MS


def _rows(start_ms: int, count: int) -> Iterator[M1Row]:
    for index in range(count):
        base = 100 + index
        ohlc = OHLC(base, base + 2, base - 1, base + 1)
        yield M1Row(start_ms + index * MINUTE_MS, ohlc, Fraction(1, 7))


@pytest.mark.parametrize(
    "instrument", (Instrument.NZDUSD, Instrument.USDCAD, Instrument.USDCHF)
)
def test_fx3_d1_calendar_has_continuous_et17_fx_week(instrument: Instrument) -> None:
    # January in New York is UTC−05:00.
    sunday_open = _ms("2005-01-02T22:00:00")
    friday_close = _ms("2005-01-07T22:00:00")
    sessions = session_calendar(instrument, date(2005, 1, 2), date(2005, 1, 8))
    assert SCHEDULE_VERSION == "et17-sched-v1"
    assert len(sessions) == 5
    assert sessions[0].interval.open_ms == sunday_open
    assert sessions[-1].interval.close_ms == friday_close
    assert [session.scheduled_minutes for session in sessions] == [_FX_MINUTES] * 5
    assert not clock.is_scheduled(instrument, sunday_open - MINUTE_MS)
    assert clock.is_scheduled(instrument, sunday_open)
    assert clock.is_scheduled(instrument, friday_close - MINUTE_MS)
    assert not clock.is_scheduled(instrument, friday_close)


@pytest.mark.parametrize(("count", "eligible"), [(_FLOOR_MINUTES, True), (1295, False)])
def test_exact_eligibility_floor(count: int, eligible: bool) -> None:
    interval = session_bin(_TUESDAY)
    source = _rows(interval.open_ms, count)
    window = BarWindow(_TUESDAY, _TUESDAY, interval.close_ms)
    (bar,) = build_d1_bars(_FX, source, window).bars
    assert bar.session.scheduled_minutes == _FX_MINUTES
    assert bar.observed_minutes == count
    assert bar.eligible is eligible
    assert bar.ohlc == OHLC(100, 101 + count, 99, 100 + count)
    assert bar.volume == Fraction(count, 7)


def test_non_session_and_empty_scheduled_session() -> None:
    saturday, monday = date(2021, 1, 2), date(2021, 1, 4)
    assert scheduled_minute_count(_FX, saturday) == 0
    window = BarWindow(saturday, monday, session_bin(monday).close_ms)
    (bar,) = build_d1_bars(_FX, (), window).bars
    assert bar.session.interval.key == monday
    assert bar.session.ordinal == 0
    assert bar.session.scheduled_minutes == _FX_MINUTES
    assert bar.observed_minutes == 0 and bar.ohlc is None and bar.volume == 0
    assert not bar.eligible


def test_zero_scheduled_minutes_never_eligible() -> None:
    saturday = date(2021, 1, 2)
    session = ScheduledSession(session_bin(saturday), 0, 0, False)
    assert D1Bar(session, 0, 0, None, Fraction()).eligible is False


def test_build_rejects_out_of_domain_direct_bid_row() -> None:
    interval = session_bin(_TUESDAY)
    window = BarWindow(_TUESDAY, _TUESDAY, interval.close_ms)
    extreme = next(_rows(-9_223_372_036_854_720_000, 1))
    with pytest.raises(ValueError, match="outside the feed domain"):
        build_d1_bars(_FX, (extreme,), window)


def test_build_accepts_last_feed_minute() -> None:
    key = date(2100, 1, 1)
    row = next(_rows(4_102_444_740_000, 1))
    window = BarWindow(key, key, session_bin(key).close_ms, in_sample=False)
    (bar,) = build_d1_bars(_FX, (row,), window).bars
    assert bar.observed_minutes == 1
    assert bar.ohlc == row.ohlc


class TimestampSubclass(int):
    """Represent an integer subclass in direct bid inputs."""


@pytest.mark.parametrize(
    "value",
    [
        946_684_800_000.0,
        float("nan"),
        float("inf"),
        True,
        TimestampSubclass(946_684_800_000),
    ],
    ids=["aligned-float", "nan", "infinity", "bool", "aligned-int-subclass"],
)
def test_build_rejects_non_integer_timestamp_before_range_membership(
    monkeypatch: pytest.MonkeyPatch, value: object
) -> None:
    class UnexpectedRangeCheck:
        def __contains__(self, timestamp_ms: object) -> bool:
            raise AssertionError(f"checked invalid timestamp {timestamp_ms!r}")

    monkeypatch.setattr(clock, "FEED_MINUTE_OPENS_MS", UnexpectedRangeCheck())
    row = M1Row(cast("int", value), OHLC(100, 102, 99, 101), Fraction(1))
    window = BarWindow(_TUESDAY, _TUESDAY, session_bin(_TUESDAY).close_ms)
    with pytest.raises(ValueError, match="must be an integer"):
        build_d1_bars(_FX, (row,), window)


def test_build_filters_out_of_window_before_converting_bid_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interval = session_bin(_TUESDAY)
    window = BarWindow(_TUESDAY, _TUESDAY, interval.close_ms + MINUTE_MS)
    rows = (
        next(_rows(interval.open_ms - MINUTE_MS, 1)),
        next(_rows(interval.open_ms, 1)),
        next(_rows(interval.close_ms, 1)),
    )
    converted: list[int] = []

    def track_session_key(timestamp_ms: int) -> date:
        converted.append(timestamp_ms)
        return session_key(timestamp_ms)

    monkeypatch.setattr(clock, "session_key", track_session_key)
    (bar,) = build_d1_bars(_FX, rows, window).bars
    assert bar.observed_minutes == 1
    assert converted == [HOLDOUT_START_MS, interval.open_ms]


def test_bar_requires_scheduled_close_and_includes_the_last_closed_minute() -> None:
    interval = session_bin(_TUESDAY)
    previous_minute_ms = interval.close_ms - MINUTE_MS
    rows = tuple(_rows(previous_minute_ms, 2))
    early = BarWindow(_TUESDAY, _TUESDAY, interval.close_ms - 1)
    assert build_d1_bars(_FX, rows, early).bars == ()
    closed = BarWindow(_TUESDAY, _TUESDAY, interval.close_ms)
    (bar,) = build_d1_bars(_FX, rows, closed).bars
    assert bar.observed_minutes == 1
    assert bar.ohlc == rows[0].ohlc


def test_metals_break_row_is_tagged_and_excluded() -> None:
    instrument = Instrument.XAUUSD
    interval = session_bin(_TUESDAY)
    outside = M1Row(interval.open_ms, OHLC(30, 90, 1, 40), Fraction(800))
    scheduled = M1Row(
        interval.open_ms + 60 * MINUTE_MS, OHLC(5, 8, 4, 7), Fraction(3, 7)
    )
    assert bid_minute_tag(instrument, outside.timestamp_ms) == "outside_schedule"
    assert bid_minute_tag(instrument, scheduled.timestamp_ms) == "scheduled"
    window = BarWindow(_TUESDAY, _TUESDAY, interval.close_ms)
    (bar,) = build_d1_bars(instrument, (outside, scheduled), window).bars
    assert bar.outside_schedule == 1
    assert bar.observed_minutes == 1
    assert bar.ohlc == scheduled.ohlc and bar.volume == scheduled.volume


def test_brent_scheduled_friday_london_tail_is_tagged_weekend_key() -> None:
    instrument = Instrument.BRENTCMDUSD
    friday, saturday = date(2021, 1, 8), date(2021, 1, 9)
    rows = tuple(_rows(_ms("2021-01-08T21:59:00"), 62))
    assert session_key(rows[1].timestamp_ms) == saturday
    tail = rows[1:-1]
    assert all(
        bid_minute_tag(instrument, row.timestamp_ms) == "weekend_key" for row in tail
    )
    assert bid_minute_tag(instrument, rows[-1].timestamp_ms) is None
    window = BarWindow(friday, saturday, session_bin(saturday).close_ms)
    result = build_d1_bars(instrument, rows, window)
    (bar,) = result.bars
    assert result.weekend_key == 60
    assert bar.observed_minutes == 1 and bar.ohlc == rows[0].ohlc
    assert scheduled_minute_count(instrument, saturday) == 0


@pytest.mark.parametrize(
    ("instrument", "expected"),
    [
        (Instrument.EURUSD, 1440),
        (Instrument.XAGUSD, 1380),
        (Instrument.DEUIDXEUR, 1260),
    ],
)
def test_schedule_v1_weekday_minute_counts(
    instrument: Instrument, expected: int
) -> None:
    assert SCHEDULE_VERSION == "et17-sched-v1"
    assert scheduled_minute_count(instrument, _TUESDAY) == expected


@pytest.mark.parametrize(
    ("monday", "et_close_london_hour"),
    [(date(2025, 1, 6), 22), (date(2025, 3, 10), 21)],
    ids=("aligned", "us-eu-dst-mismatch"),
)
def test_brent_minute_counts_in_london_local_hours(
    monday: date, et_close_london_hour: int
) -> None:
    # These weeks have a fixed London wall hour for New York's 17:00.
    same_day = (et_close_london_hour - 1) * 60
    previous_day = (23 - et_close_london_hour) * 60
    instrument = Instrument.BRENTCMDUSD
    assert scheduled_minute_count(instrument, monday) == same_day
    assert scheduled_minute_count(instrument, monday + timedelta(days=1)) == (
        previous_day + same_day
    )
    assert scheduled_minute_count(instrument, monday + timedelta(days=4)) == (
        previous_day + same_day
    )


@pytest.mark.parametrize(
    ("sunday", "utc_before_et17", "utc_after_et17"),
    [
        (date(2006, 4, 2), 22, 21),
        (date(2006, 10, 29), 21, 22),
        (date(2007, 3, 11), 22, 21),
        (date(2007, 11, 4), 21, 22),
    ],
)
def test_et17_bounds_across_2006_and_2007_us_dst(
    sunday: date, utc_before_et17: int, utc_after_et17: int
) -> None:
    saturday, monday = sunday - timedelta(days=1), sunday + timedelta(days=1)
    weekend = session_bin(sunday)
    assert weekend.open_ms == _ms(f"{saturday}T{utc_before_et17}:00:00")
    assert weekend.close_ms == _ms(f"{sunday}T{utc_after_et17}:00:00")
    assert session_key(weekend.close_ms - MINUTE_MS) == sunday
    assert session_key(weekend.close_ms) == monday
    assert scheduled_minute_count(_FX, monday) == _FX_MINUTES


@pytest.mark.parametrize("month_end_count", [0, 1295], ids=("missing", "ineligible"))
def test_month_end_is_fixed_and_has_no_fallback(month_end_count: int) -> None:
    thursday, friday, monday = date(2021, 1, 28), date(2021, 1, 29), date(2021, 2, 1)
    calendar = session_calendar(_FX, thursday, thursday)
    assert not calendar[0].is_month_end
    rows = (
        *_rows(session_bin(thursday).open_ms, _FLOOR_MINUTES),
        *_rows(session_bin(friday).open_ms, month_end_count),
    )
    window = BarWindow(thursday, monday, session_bin(monday).close_ms)
    first, month_end, last = build_d1_bars(_FX, rows, window).bars
    assert [bar.session.ordinal for bar in (first, month_end, last)] == [0, 1, 2]
    assert first.eligible and not first.month_end_usable
    assert month_end.session.is_month_end and not month_end.month_end_usable
    assert month_end.observed_minutes == month_end_count
    assert not last.session.is_month_end


def test_is_build_includes_cut_close_and_excludes_later_bins() -> None:
    friday, monday = date(2021, 12, 31), date(2022, 1, 3)
    assert session_bin(friday).close_ms == HOLDOUT_START_MS
    rows = tuple(_rows(HOLDOUT_START_MS - MINUTE_MS, 2))
    window = BarWindow(friday, monday, session_bin(monday).close_ms)
    (bar,) = build_d1_bars(_FX, rows, window).bars
    assert bar.session.interval.key == friday
    assert bar.observed_minutes == 1 and bar.ohlc == rows[0].ohlc


def test_is_build_rejects_a_bin_that_straddles_a_synthetic_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interval = session_bin(_TUESDAY)
    monkeypatch.setattr(clock, "HOLDOUT_START_MS", interval.open_ms + MINUTE_MS)
    window = BarWindow(_TUESDAY, _TUESDAY, interval.close_ms)
    with pytest.raises(ValueError, match="straddles IS cut"):
        build_d1_bars(_FX, (), window)
