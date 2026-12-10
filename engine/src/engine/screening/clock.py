"""Build closed screening D1 bars on the frozen ET17 open-minute schedule."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from fractions import Fraction
from itertools import groupby
from typing import Final, Literal
from zoneinfo import ZoneInfo

from engine.screening import FEED_MINUTE_OPENS_MS, HOLDOUT_START_MS, MINUTE_MS
from engine.screening.data import OHLC, Instrument, M1Row
from engine.screening.lock import reject_is_straddle

SCHEDULE_VERSION: Final = "et17-sched-v1"
_ET = ZoneInfo("America/New_York")
_BERLIN = ZoneInfo("Europe/Berlin")
_LONDON = ZoneInfo("Europe/London")
_ET_CLOSE = time(17)
_METALS_REOPEN = time(18)
_EUROPE_OPEN = time(1)
_BERLIN_CLOSE = time(22)
_LONDON_CLOSE = time(23)
_FRIDAY = 4
_SUNDAY = 6
_DAY = timedelta(days=1)
_MILLISECOND = timedelta(milliseconds=1)
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_ELIGIBILITY_NUMERATOR = 9
_ELIGIBILITY_DENOMINATOR = 10


@dataclass(frozen=True, slots=True)
class SessionBin:
    """The ET date key and half-open bin bounds in UTC epoch ms."""

    key: date
    open_ms: int
    close_ms: int


@dataclass(frozen=True, slots=True)
class ScheduledSession:
    """A nonempty bin's scheduled minute count and zero-based range ordinal."""

    interval: SessionBin
    scheduled_minutes: int
    ordinal: int
    is_month_end: bool


@dataclass(frozen=True, slots=True)
class D1Bar:
    """The final scheduled bid OHLC in ticks, exact volume and row counts."""

    session: ScheduledSession
    observed_minutes: int
    outside_schedule: int
    ohlc: OHLC | None
    volume: Fraction

    @property
    def eligible(self) -> bool:
        """Return whether observed scheduled minutes meet the exact 90% floor."""
        return (
            self.session.scheduled_minutes > 0
            and _ELIGIBILITY_DENOMINATOR * self.observed_minutes
            >= _ELIGIBILITY_NUMERATOR * self.session.scheduled_minutes
        )

    @property
    def month_end_usable(self) -> bool:
        """Return whether this is the scheduled month-end and it is eligible."""
        return self.session.is_month_end and self.eligible


@dataclass(frozen=True, slots=True)
class BarWindow:
    """An inclusive ET key range, UTC epoch ms observation time and IS mode."""

    first_key: date
    last_key: date
    as_of_ms: int
    in_sample: bool = True


@dataclass(frozen=True, slots=True)
class D1Bars:
    """Final bars in scheduled order and the count of scheduled weekend-key rows."""

    bars: tuple[D1Bar, ...]
    weekend_key: int


def _utc(timestamp_ms: int) -> datetime:
    return _EPOCH + timedelta(milliseconds=timestamp_ms)


def session_key(timestamp_ms: int) -> date:
    """Return the ET session key for a UTC epoch ms minute open."""
    local = _utc(timestamp_ms).astimezone(_ET)
    return local.date() if local.time() < _ET_CLOSE else local.date() + _DAY


def session_bin(key: date) -> SessionBin:
    """Return the two consecutive 17:00 ET boundaries for an ET date key."""
    start = datetime.combine(key - _DAY, _ET_CLOSE, _ET)
    end = datetime.combine(key, _ET_CLOSE, _ET)
    return SessionBin(
        key, (start - _EPOCH) // _MILLISECOND, (end - _EPOCH) // _MILLISECOND
    )


def _is_weekday(key: date) -> bool:
    return key.weekday() <= _FRIDAY


def _is_fx_minute(local: datetime) -> bool:
    day = local.weekday()
    return (
        day < _FRIDAY
        or (day == _FRIDAY and local.time() < _ET_CLOSE)
        or (day == _SUNDAY and local.time() >= _ET_CLOSE)
    )


def is_scheduled(instrument: Instrument, timestamp_ms: int) -> bool:
    """Return whether a UTC epoch ms minute open is inside its local schedule."""
    utc = _utc(timestamp_ms)
    if instrument == Instrument.DEUIDXEUR:
        local = utc.astimezone(_BERLIN)
        return (
            _is_weekday(local.date()) and _EUROPE_OPEN <= local.time() < _BERLIN_CLOSE
        )
    if instrument == Instrument.BRENTCMDUSD:
        local = utc.astimezone(_LONDON)
        return (
            _is_weekday(local.date()) and _EUROPE_OPEN <= local.time() < _LONDON_CLOSE
        )
    local = utc.astimezone(_ET)
    if instrument in (Instrument.XAUUSD, Instrument.XAGUSD):
        return _is_fx_minute(local) and not _ET_CLOSE <= local.time() < _METALS_REOPEN
    return _is_fx_minute(local)


def bid_minute_tag(
    instrument: Instrument, timestamp_ms: int
) -> Literal["scheduled", "outside_schedule", "weekend_key"] | None:
    """Classify a bid minute open in UTC epoch ms for bar building and counts."""
    weekday = _is_weekday(session_key(timestamp_ms))
    if is_scheduled(instrument, timestamp_ms):
        return "scheduled" if weekday else "weekend_key"
    return "outside_schedule" if weekday else None


def scheduled_minute_count(instrument: Instrument, key: date) -> int:
    """Count scheduled opens for a weekday ET key, or return zero on weekends."""
    if not _is_weekday(key):
        return 0
    interval = session_bin(key)
    return sum(
        is_scheduled(instrument, minute_ms)
        for minute_ms in range(interval.open_ms, interval.close_ms, MINUTE_MS)
    )


def _scheduled_bins(
    instrument: Instrument, first_key: date, last_key: date
) -> Iterator[tuple[SessionBin, int]]:
    last_month = (last_key.year, last_key.month)
    key = first_key
    # Complete the last month so the requested range cannot move a month-end.
    while (key.year, key.month) <= last_month:
        count = scheduled_minute_count(instrument, key)
        if count > 0:
            yield session_bin(key), count
        key += _DAY


def _month_of_bin(item: tuple[SessionBin, int]) -> tuple[int, int]:
    interval, _ = item
    return interval.key.year, interval.key.month


def session_calendar(
    instrument: Instrument, first_key: date, last_key: date
) -> tuple[ScheduledSession, ...]:
    """Return scheduled sessions for an inclusive ET date range, independent of data.

    Ordinals start at zero for the first scheduled session in the range.
    Raise ValueError if the range is reversed.
    """
    if first_key > last_key:
        raise ValueError(f"reversed ET session range {first_key} to {last_key}")
    sessions: list[ScheduledSession] = []
    bins = _scheduled_bins(instrument, first_key, last_key)
    for _, month in groupby(bins, _month_of_bin):
        _append_month(sessions, list(month), last_key)
    return tuple(sessions)


def _append_month(
    sessions: list[ScheduledSession],
    month: list[tuple[SessionBin, int]],
    last_key: date,
) -> None:
    month_end, _ = month[-1]
    for interval, count in month:
        if interval.key > last_key:
            break
        sessions.append(
            ScheduledSession(interval, count, len(sessions), interval == month_end)
        )


def _observation_limit(window: BarWindow) -> int:
    if not window.in_sample:
        return window.as_of_ms
    cut_key = session_key(HOLDOUT_START_MS)
    if window.first_key <= cut_key <= window.last_key:
        interval = session_bin(cut_key)
        reject_is_straddle(interval.open_ms, interval.close_ms, cut_ms=HOLDOUT_START_MS)
    return min(window.as_of_ms, HOLDOUT_START_MS)


def _visible_rows(
    bid_rows: Iterable[M1Row], opens: range, limit_ms: int
) -> Iterator[M1Row]:
    previous_ms = None
    for row in bid_rows:
        timestamp_ms = row.timestamp_ms
        if type(timestamp_ms) is not int:
            raise ValueError("bid timestamp must be an integer")
        if timestamp_ms not in FEED_MINUTE_OPENS_MS:
            raise ValueError(f"bid timestamp {timestamp_ms} is outside the feed domain")
        if timestamp_ms >= opens.stop or row.close_ms > limit_ms:
            break
        if timestamp_ms % MINUTE_MS:
            raise ValueError(f"bid timestamp {timestamp_ms} must be minute aligned")
        if previous_ms is not None and timestamp_ms <= previous_ms:
            raise ValueError(f"bid timestamp {timestamp_ms} must follow {previous_ms}")
        previous_ms = timestamp_ms
        if timestamp_ms in opens:
            yield row


def _row_session_key(row: M1Row) -> date:
    return session_key(row.timestamp_ms)


def _aggregate(
    instrument: Instrument, session: ScheduledSession, rows: Iterable[M1Row]
) -> D1Bar:
    scheduled_rows: list[M1Row] = []
    outside_schedule = 0
    for row in rows:
        if is_scheduled(instrument, row.timestamp_ms):
            scheduled_rows.append(row)
        else:
            outside_schedule += 1
    if not scheduled_rows:
        return D1Bar(session, 0, outside_schedule, None, Fraction())
    ohlc = OHLC(
        scheduled_rows[0].ohlc.open_ticks,
        max(row.ohlc.high_ticks for row in scheduled_rows),
        min(row.ohlc.low_ticks for row in scheduled_rows),
        scheduled_rows[-1].ohlc.close_ticks,
    )
    volume = sum((row.volume for row in scheduled_rows), Fraction())
    return D1Bar(session, len(scheduled_rows), outside_schedule, ohlc, volume)


def _collect_bars(
    instrument: Instrument,
    rows: Iterable[M1Row],
    sessions: Mapping[date, ScheduledSession],
) -> tuple[dict[date, D1Bar], int]:
    bars: dict[date, D1Bar] = {}
    weekend_key = 0
    for key, group in groupby(rows, _row_session_key):
        if not _is_weekday(key):
            weekend_key += sum(
                is_scheduled(instrument, row.timestamp_ms) for row in group
            )
        elif (session := sessions.get(key)) is not None:
            bars[key] = _aggregate(instrument, session, group)
    return bars, weekend_key


def build_d1_bars(
    instrument: Instrument, bid_rows: Iterable[M1Row], window: BarWindow
) -> D1Bars:
    """Aggregate final D1 bars from ordered, unique bid minutes in the ET range.

    Raise ValueError for reversed keys, invalid bid minute opens or a
    straddling IS bin. IS mode caps observation time at the exclusive split cut.
    """
    calendar = session_calendar(instrument, window.first_key, window.last_key)
    limit = _observation_limit(window)
    sessions = {
        session.interval.key: session
        for session in calendar
        if session.interval.close_ms <= limit
    }
    opens = range(
        session_bin(window.first_key).open_ms, session_bin(window.last_key).close_ms
    )
    bars, weekend_key = _collect_bars(
        instrument, _visible_rows(bid_rows, opens, limit), sessions
    )
    return D1Bars(
        tuple(
            bars.get(key) or D1Bar(session, 0, 0, None, Fraction())
            for key, session in sessions.items()
        ),
        weekend_key,
    )
