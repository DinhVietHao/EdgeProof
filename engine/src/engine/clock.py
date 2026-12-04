"""Map provisional XAU H1 labels to ET and build session-based D1 and W1 bars."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from itertools import groupby, pairwise
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np

from engine.data import Candles

LABEL: Literal["open", "close"] = "open"

_ATHENS_CUTOFF = datetime(2020, 10, 25)
_LEGACY_OFFSET = timedelta(hours=7)
_H1 = timedelta(hours=1)
_DAY = timedelta(days=1)
_SESSION_CUT = time(17)
_SUNDAY_OPEN = time(18)
_FRIDAY = 4
_SATURDAY = 5
_SUNDAY = 6


@dataclass(frozen=True)
class PeriodBar:
    """OHLCV for a session day or Monday-keyed week, in the H1 input units.

    The first and last H1 indices are zero-based and inclusive. `n_h1` counts
    the observed H1 bars in the period.
    """

    period_start: date
    open: float
    high: float
    low: float
    close: float
    volume: float
    first_h1_index: int
    last_h1_index: int
    n_h1: int


@dataclass(frozen=True)
class HigherTimeframeBars:
    """D1 and W1 bars and the latest closed period indices at each H1 close.

    Each index is zero-based in its corresponding bar tuple, or -1 when no
    represented period has closed yet.
    """

    d1: tuple[PeriodBar, ...]
    w1: tuple[PeriodBar, ...]
    last_closed_d1: tuple[int, ...]
    last_closed_w1: tuple[int, ...]


def raw_to_et(label: datetime | np.datetime64) -> datetime:
    """Convert a naive XAU timestamp to a naive New York wall time.

    NumPy timestamps can be passed directly from `Candles.ts` (minute units).
    Raise ValueError for invalid labels, ambiguous or nonexistent Athens wall
    times, or ET labels from Friday 17:00 inclusive to Sunday 18:00 exclusive.
    """
    raw = label.item() if isinstance(label, np.datetime64) else label
    if not isinstance(raw, datetime) or raw.tzinfo is not None:
        raise ValueError(f"expected a naive XAU timestamp, got {label!r}")

    et = raw - _LEGACY_OFFSET if raw < _ATHENS_CUTOFF else _athens_to_et(raw)
    weekday = et.weekday()
    if (
        (weekday == _FRIDAY and et.time() >= _SESSION_CUT)
        or weekday == _SATURDAY
        or (weekday == _SUNDAY and et.time() < _SUNDAY_OPEN)
    ):
        raise ValueError(f"XAU timestamp {raw} maps to closed market time {et} ET")
    return et


def _athens_to_et(raw: datetime) -> datetime:
    athens = ZoneInfo("Europe/Athens")
    first = raw.replace(tzinfo=athens, fold=0)
    second = raw.replace(tzinfo=athens, fold=1)
    if first.utcoffset() != second.utcoffset():
        # A fold survives a UTC round trip, while a skipped wall time does not.
        round_trip = first.astimezone(UTC).astimezone(athens).replace(tzinfo=None)
        problem = "ambiguous" if round_trip == raw else "nonexistent"
        raise ValueError(f"{problem} Europe/Athens timestamp {raw}")
    return first.astimezone(ZoneInfo("America/New_York")).replace(tzinfo=None)


def _session_day(et_open: datetime) -> date:
    return et_open.date() + _DAY if et_open.time() >= _SESSION_CUT else et_open.date()


def _week_start(session_day: date) -> date:
    return session_day - timedelta(days=session_day.weekday())


def _aggregate(candles: Candles, start: date, first: int, last: int) -> PeriodBar:
    rows = slice(first, last + 1)
    return PeriodBar(
        period_start=start,
        open=float(candles.open[first]),
        high=float(candles.high[rows].max()),
        low=float(candles.low[rows].min()),
        close=float(candles.close[last]),
        volume=float(candles.volume[rows].sum()),
        first_h1_index=first,
        last_h1_index=last,
        n_h1=last - first + 1,
    )


def _build_d1(candles: Candles, et_opens: Sequence[datetime]) -> tuple[PeriodBar, ...]:
    days = (_session_day(et_open) for et_open in et_opens)
    bars = []
    for day, group in groupby(enumerate(days), key=lambda row: row[1]):
        indices = [index for index, _ in group]
        bars.append(_aggregate(candles, day, indices[0], indices[-1]))
    return tuple(bars)


def _build_w1(candles: Candles, d1: Sequence[PeriodBar]) -> tuple[PeriodBar, ...]:
    bars = []
    for monday, group in groupby(d1, key=lambda bar: _week_start(bar.period_start)):
        days = list(group)
        bars.append(
            _aggregate(candles, monday, days[0].first_h1_index, days[-1].last_h1_index)
        )
    return tuple(bars)


def _last_closed(
    et_closes: Sequence[datetime], bars: Sequence[PeriodBar], close_day_offset: int
) -> tuple[int, ...]:
    scheduled_closes = [
        datetime.combine(
            bar.period_start + timedelta(days=close_day_offset), _SESSION_CUT
        )
        for bar in bars
    ]
    indices = []
    next_period = 0
    for et_close in et_closes:
        while next_period < len(bars) and scheduled_closes[next_period] <= et_close:
            next_period += 1
        indices.append(next_period - 1)
    return tuple(indices)


def build_d1_w1(candles: Candles) -> HigherTimeframeBars:
    """Aggregate XAU H1 OHLCV by ET session day and Monday–Friday week.

    Take H1 candles with strictly increasing raw labels and preserve observed
    row indices. Empty periods are omitted and partial periods use the same ET
    close schedule as full ones. Raise ValueError for an invalid clock label
    or ET H1 opens that are off the whole hour or fail to increase.
    """
    open_offset = timedelta(0) if LABEL == "open" else -_H1
    et_opens = []
    for label in candles.ts:
        et_open = raw_to_et(label) + open_offset
        if et_open.minute or et_open.second or et_open.microsecond:
            raise ValueError(f"H1 open {et_open} ET must be on a whole hour")
        et_opens.append(et_open)
    for previous, current in pairwise(et_opens):
        if current <= previous:
            raise ValueError(f"H1 open {current} ET must be after {previous} ET")

    d1 = _build_d1(candles, et_opens)
    w1 = _build_w1(candles, d1)
    et_closes = [et_open + _H1 for et_open in et_opens]
    return HigherTimeframeBars(
        d1, w1, _last_closed(et_closes, d1, 0), _last_closed(et_closes, w1, _FRIDAY)
    )
