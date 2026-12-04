"""Map provisional XAU H1 labels to ET and build session-based D1, W1 and H4 bars."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from itertools import groupby, pairwise
from typing import Literal, TypedDict
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from engine.data import Candles

LABEL: Literal["open", "close"] = "open"

_ATHENS_CUTOFF = datetime(2020, 10, 25)
_LEGACY_OFFSET = timedelta(hours=7)
_H1 = timedelta(hours=1)
_H4_HOURS = 4
_H4 = timedelta(hours=_H4_HOURS)
_HOURS_PER_DAY = 24
_DAY = timedelta(days=1)
_SESSION_CUT = time(17)
_SUNDAY_OPEN = time(18)
_FRIDAY = 4
_SATURDAY = 5
_SUNDAY = 6


@dataclass(frozen=True)
class PeriodBar:
    """OHLCV for a session-based period, in the H1 input units.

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
class H4Bar(PeriodBar):
    """OHLCV for an H4 block keyed by session date (`period_start`) and block index.

    `block_index` is zero-based within the session. `scheduled_close` is naive ET
    wall time, even when the observed block is partial.
    """

    block_index: int
    scheduled_close: datetime


@dataclass(frozen=True)
class H4Bars:
    """H4 bars, scheduled closed indices, and a date per H1 row.

    `last_closed_h4` indexes `h4` at each H1 close, with -1 before any represented
    block closes. `session_dates` holds the D1 key of each input row as datetime64[D].
    """

    h4: tuple[H4Bar, ...]
    last_closed_h4: tuple[int, ...]
    session_dates: NDArray[np.datetime64]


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


class _BarValues(TypedDict):
    open: float
    high: float
    low: float
    close: float
    volume: float
    first_h1_index: int
    last_h1_index: int
    n_h1: int


def _aggregate(candles: Candles, first: int, last: int) -> _BarValues:
    rows = slice(first, last + 1)
    return _BarValues(
        open=float(candles.open[first]),
        high=float(candles.high[rows].max()),
        low=float(candles.low[rows].min()),
        close=float(candles.close[last]),
        volume=float(candles.volume[rows].sum()),
        first_h1_index=first,
        last_h1_index=last,
        n_h1=last - first + 1,
    )


def _h1_groups[Key](keys: Iterable[Key]) -> Iterator[tuple[Key, int, int]]:
    for key, group in groupby(enumerate(keys), key=lambda row: row[1]):
        indices = [index for index, _ in group]
        yield key, indices[0], indices[-1]


def _build_d1(candles: Candles, et_opens: Sequence[datetime]) -> tuple[PeriodBar, ...]:
    return tuple(
        PeriodBar(day, **_aggregate(candles, first, last))
        for day, first, last in _h1_groups(map(_session_day, et_opens))
    )


def _build_w1(candles: Candles, d1: Sequence[PeriodBar]) -> tuple[PeriodBar, ...]:
    bars = []
    for monday, group in groupby(d1, key=lambda bar: _week_start(bar.period_start)):
        days = list(group)
        bars.append(
            PeriodBar(
                monday,
                **_aggregate(candles, days[0].first_h1_index, days[-1].last_h1_index),
            )
        )
    return tuple(bars)


def _period_closes(bars: Sequence[PeriodBar], close_day_offset: int) -> list[datetime]:
    return [
        datetime.combine(
            bar.period_start + timedelta(days=close_day_offset), _SESSION_CUT
        )
        for bar in bars
    ]


def _last_closed(
    et_closes: Iterable[datetime], scheduled_closes: Sequence[datetime]
) -> tuple[int, ...]:
    indices = []
    next_period = 0
    period_count = len(scheduled_closes)
    for et_close in et_closes:
        while next_period < period_count and scheduled_closes[next_period] <= et_close:
            next_period += 1
        indices.append(next_period - 1)
    return tuple(indices)


def _h1_closes(et_opens: Iterable[datetime]) -> Iterator[datetime]:
    return (et_open + _H1 for et_open in et_opens)


def _validated_et_opens(candles: Candles) -> list[datetime]:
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
    return et_opens


def build_d1_w1(candles: Candles) -> HigherTimeframeBars:
    """Aggregate XAU H1 OHLCV by ET session day and Monday–Friday week.

    Take H1 candles with strictly increasing raw labels and preserve observed
    row indices. Empty periods are omitted and partial periods use the same ET
    close schedule as full ones. Raise ValueError for an invalid clock label
    or ET H1 opens that are off the whole hour or fail to increase.
    """
    et_opens = _validated_et_opens(candles)

    d1 = _build_d1(candles, et_opens)
    w1 = _build_w1(candles, d1)
    et_closes = list(_h1_closes(et_opens))
    return HigherTimeframeBars(
        d1,
        w1,
        _last_closed(et_closes, _period_closes(d1, 0)),
        _last_closed(et_closes, _period_closes(w1, _FRIDAY)),
    )


def _h4_block(et_open: datetime) -> int:
    return ((et_open.hour - _SESSION_CUT.hour) % _HOURS_PER_DAY) // _H4_HOURS


def build_h4(candles: Candles) -> H4Bars:
    """Aggregate observed XAU H1 OHLCV into four-hour ET session blocks.

    Return partial or full bars, scheduled closed indices, and H1 session
    dates. Raise ValueError for an invalid clock label or ET H1 opens that are
    off the whole hour or fail to increase.
    """
    et_opens = _validated_et_opens(candles)
    session_days = [_session_day(et_open) for et_open in et_opens]
    blocks = map(_h4_block, et_opens)
    keys = zip(session_days, blocks, strict=True)
    bars = []
    for (day, block), first, last in _h1_groups(keys):
        # The US clock changes on Sunday morning during the weekend closure.
        session_open = datetime.combine(day - _DAY, _SESSION_CUT)
        bars.append(
            H4Bar(
                period_start=day,
                block_index=block,
                scheduled_close=session_open + (block + 1) * _H4,
                **_aggregate(candles, first, last),
            )
        )
    return H4Bars(
        tuple(bars),
        _last_closed(_h1_closes(et_opens), [bar.scheduled_close for bar in bars]),
        np.array(session_days, dtype="datetime64[D]"),
    )


def session_dates_at(
    session_dates: NDArray[np.datetime64], indices: NDArray[np.generic]
) -> NDArray[np.datetime64]:
    """Map integer H1 row indices to ET dates, preserving the index array's shape.

    Pass the per-H1 `session_dates` from `build_h4`. Raise ValueError for
    non-integer, negative or out-of-range indices.
    """
    if indices.dtype.kind not in "iu":
        raise ValueError(f"expected integer H1 indices, got dtype {indices.dtype}")
    row_count = len(session_dates)
    invalid = np.less(indices, 0) | np.greater_equal(indices, row_count)
    if invalid.any():
        raise ValueError(f"H1 index {indices[invalid][0]} outside [0, {row_count})")
    return np.asarray(session_dates[indices], dtype=session_dates.dtype)
