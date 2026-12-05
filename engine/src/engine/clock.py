"""Map XAU bar-open labels to ET and build minute and session-based bars."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from itertools import groupby, pairwise
from math import gcd
from typing import Literal, TypedDict, cast
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import ArrayLike, NDArray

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
_MINUTE_WIDTHS = (5, 15, 30, 60)
_ATTOSECONDS_PER_SECOND = 10**18
_ATTOSECONDS_PER_MINUTE = 60 * _ATTOSECONDS_PER_SECOND
_ATTOSECONDS_PER_UNIT = {
    "W": 7 * 24 * 60 * _ATTOSECONDS_PER_MINUTE,
    "D": 24 * 60 * _ATTOSECONDS_PER_MINUTE,
    "h": 60 * _ATTOSECONDS_PER_MINUTE,
    "m": _ATTOSECONDS_PER_MINUTE,
    "s": _ATTOSECONDS_PER_SECOND,
    "ms": 10**15,
    "us": 10**12,
    "ns": 10**9,
    "ps": 10**6,
    "fs": 10**3,
    "as": 1,
}
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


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


@dataclass(frozen=True)
class MinuteBars:
    """Hold observed N-minute bars and their clock and source-row metadata.

    `minutes` is the bucket width. `candles` has raw bucket-start labels in
    minutes and OHLCV in the M1 input units. `n_m1` counts the observed rows.
    `first_m1` and `last_m1` are inclusive zero-based M1 indices (all int64).
    `et_open` and `scheduled_close`
    are naive ET wall times in minutes. `session_date` holds the ET session day
    as datetime64[D]. All arrays are read-only.
    """

    minutes: int
    candles: Candles
    n_m1: NDArray[np.int64]
    first_m1: NDArray[np.int64]
    last_m1: NDArray[np.int64]
    et_open: NDArray[np.datetime64]
    scheduled_close: NDArray[np.datetime64]
    session_date: NDArray[np.datetime64]

    def __post_init__(self) -> None:
        for name in (
            "n_m1",
            "first_m1",
            "last_m1",
            "et_open",
            "scheduled_close",
            "session_date",
        ):
            column: NDArray[np.int64] | NDArray[np.datetime64] = getattr(self, name)
            # As in Candles, bytes prevent writes from being re-enabled.
            object.__setattr__(
                self, name, np.frombuffer(column.tobytes(), dtype=column.dtype)
            )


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


def _minute_group_starts(labels: NDArray[np.datetime64]) -> NDArray[np.int64]:
    starts = np.empty(labels.size, dtype=np.bool_)
    starts[:1] = True
    starts[1:] = labels[1:] != labels[:-1]
    return np.flatnonzero(starts).astype(np.int64, copy=False)


def _minute_et_labels(ts: NDArray[np.datetime64]) -> NDArray[np.datetime64]:
    # Clock offsets, Athens transitions, and the weekend closure boundaries
    # apply to whole raw hours.
    raw_hours = ts.astype("datetime64[h]")
    first_in_hour = _minute_group_starts(raw_hours)
    hour_labels = raw_hours[first_in_hour].astype("datetime64[m]")
    et_hours = np.fromiter(
        (raw_to_et(label) for label in hour_labels),
        dtype="datetime64[us]",
        count=len(hour_labels),
    )
    offsets = et_hours - hour_labels
    off_hour = offsets % np.timedelta64(1, "h") != np.timedelta64(0, "us")
    if off_hour.any():
        bad_hour = hour_labels[off_hour][0]
        raise ValueError(f"raw hour {bad_hour} must map to ET by a whole-hour offset")
    rows_per_hour = np.diff(first_in_hour, append=ts.size)
    row_offsets = np.repeat(offsets.astype("timedelta64[m]"), rows_per_hour)
    return np.asarray(ts + row_offsets, dtype=ts.dtype)


def build_minute_bars(m1: Candles, minutes: int) -> MinuteBars:
    """Aggregate XAU M1 OHLCV into observed 5, 15, 30 or 60 minute bars.

    Each left-closed bucket starts at the floor of its raw bar-open labels.
    Missing minutes leave partial buckets or gaps. Return the observed data and
    scheduled ET times. Raise ValueError for invalid widths, out-of-order or
    invalid clock labels, or a clock mapping that fails to align the buckets.
    """
    if type(minutes) is not int or minutes not in _MINUTE_WIDTHS:
        raise ValueError(
            f"minutes must be an integer in {_MINUTE_WIDTHS}, got {minutes!r}"
        )

    ts = m1.ts
    if np.isnat(ts).any():
        raise ValueError("M1 labels must be valid timestamps, got NaT")
    if np.any(ts[1:] <= ts[:-1]):
        raise ValueError("M1 labels must be strictly increasing")

    bucket_dtype = np.dtype(f"datetime64[{minutes}m]")
    raw_buckets = ts.astype(bucket_dtype)
    first_m1 = _minute_group_starts(raw_buckets)
    n_m1 = np.diff(first_m1, append=ts.size)
    last_m1 = first_m1 + n_m1 - 1
    raw_opens = raw_buckets[first_m1].astype("datetime64[m]")
    et_labels = _minute_et_labels(ts)
    et_open = raw_opens + (et_labels[first_m1] - ts[first_m1])
    if not np.array_equal(et_labels.astype(bucket_dtype), np.repeat(et_open, n_m1)):
        raise ValueError(
            f"raw {minutes}-minute buckets must match every row's ET floor"
        )
    if np.any(et_open[1:] <= et_open[:-1]):
        raise ValueError("minute bar opens must be strictly increasing in ET")

    et_days = et_open.astype("datetime64[D]")
    after_session_cut = et_open >= et_days + np.timedelta64(_SESSION_CUT.hour, "h")
    candles = Candles(
        raw_opens,
        m1.open[first_m1],
        np.maximum.reduceat(m1.high, first_m1),
        np.minimum.reduceat(m1.low, first_m1),
        m1.close[last_m1],
        np.add.reduceat(m1.volume, first_m1),
        m1.volume_kind,
        m1.timezone,
        m1.source_sha256,
    )
    return MinuteBars(
        minutes,
        candles,
        n_m1,
        first_m1,
        last_m1,
        et_open,
        et_open + np.timedelta64(minutes, "m"),
        et_days + after_session_cut.astype("timedelta64[D]"),
    )


def last_closed_minute_bar(bars: MinuteBars, et_times: ArrayLike) -> NDArray[np.int64]:
    """Find the latest represented bar closed at or before each naive ET time.

    Queries use a fixed datetime64 unit. Return zero-based int64 indices in the
    input shape and order, with -1 where no bar has closed or the query is NaT.
    Raise TypeError for other dtypes and ValueError for int64 minute overflow.
    """
    times = np.asarray(et_times)
    query_minutes = _floor_to_epoch_minutes(times)
    close_minutes = bars.scheduled_close.astype(np.int64, copy=False)
    indices = np.searchsorted(close_minutes, query_minutes, side="right") - 1
    return np.where(np.isnat(times), -1, indices).astype(np.int64, copy=False)


def _floor_to_epoch_minutes(times: NDArray[np.generic]) -> NDArray[np.int64]:
    if times.dtype.kind != "M":
        raise TypeError(f"et_times need a fixed datetime64 unit, got {times.dtype}")
    unit, step = np.datetime_data(cast(np.dtype[np.datetime64], times.dtype))
    if unit not in _ATTOSECONDS_PER_UNIT:
        raise TypeError(f"et_times need a fixed datetime64 unit, got {times.dtype}")

    tick_attoseconds = step * _ATTOSECONDS_PER_UNIT[unit]
    common_factor = gcd(tick_attoseconds, _ATTOSECONDS_PER_MINUTE)
    numerator = tick_attoseconds // common_factor
    denominator = _ATTOSECONDS_PER_MINUTE // common_factor
    ticks = times.astype(np.int64, copy=False)

    # Since closes lie on minute boundaries, flooring preserves close <= query.
    if numerator == 1 and denominator <= _INT64_MAX:
        return np.floor_divide(ticks, denominator)

    # Python integers preserve scaled ticks and intermediate products exactly.
    valid_ticks = np.where(np.isnat(times), 0, ticks).astype(object)
    minutes = valid_ticks * numerator // denominator
    if np.any((minutes < _INT64_MIN) | (minutes > _INT64_MAX)):
        raise ValueError(f"et_times in {times.dtype} exceed the int64 minute range")
    return np.asarray(minutes, dtype=np.int64)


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
