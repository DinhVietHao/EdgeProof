"""Closed D1 candles and source H1 timelines for the Damir runs."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import accumulate, pairwise
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from engine.cards.inputs import validate_raw_candles
from engine.clock import (
    _ATHENS_CUTOFF,
    _LEGACY_OFFSET,
    _SESSION_CUT,
    PeriodBar,
    _session_day,
    _validated_et_opens,
    build_d1_w1,
)
from engine.data import Candles

_OUTAGE = timedelta(hours=72)
_ET = ZoneInfo("America/New_York")
_ATHENS = ZoneInfo("Europe/Athens")
# Each UTC offset has magnitude below a day. Switching feed clocks can also
# add or remove the legacy displacement between the raw label and ET.
_OFFSET_CHANGE_BOUND = timedelta(days=2) + _LEGACY_OFFSET


@dataclass(frozen=True, slots=True)
class _Timeline:
    dates: NDArray[np.datetime64]
    gaps: tuple[int, ...]
    first_gaps: tuple[int, ...] | None = None

    def spans_gap(self, start: int, end: int) -> bool:
        starts = self.gaps if self.first_gaps is None else self.first_gaps
        return self.gaps[end] > starts[start]


def _timeline(candles: Candles) -> _Timeline:
    opens = _validated_et_opens(candles)
    dates = np.array([_session_day(open_) for open_ in opens], dtype="datetime64[D]")
    # Compare original opens in UTC so a DST shift does not change the cutoff.
    utc = (open_.replace(tzinfo=_ET).astimezone(UTC) for open_ in opens)
    gaps = accumulate(
        (end - start > _OUTAGE for start, end in pairwise(utc)), initial=0
    )
    return _Timeline(dates, tuple(gaps))


@dataclass(frozen=True, slots=True)
class _DailyInput:
    candles: Candles
    sessions: tuple[PeriodBar, ...]
    last_closed_d1: tuple[int, ...]

    @property
    def closed_sessions(self) -> tuple[PeriodBar, ...]:
        return self.sessions[: len(self.candles.ts)]


def _build_daily(source: Candles) -> _DailyInput:
    validate_raw_candles(source)
    periods = build_d1_w1(source)
    count = periods.last_closed_d1[-1] + 1 if periods.last_closed_d1 else 0
    closed = periods.d1[:count]
    candles = Candles(
        np.array(
            [datetime.combine(bar.period_start, _SESSION_CUT) for bar in closed],
            dtype="datetime64[m]",
        ),
        np.array([bar.open for bar in closed], dtype=np.float64),
        np.array([bar.high for bar in closed], dtype=np.float64),
        np.array([bar.low for bar in closed], dtype=np.float64),
        np.array([bar.close for bar in closed], dtype=np.float64),
        np.array([bar.volume for bar in closed], dtype=np.float64),
        source.volume_kind,
        _ET.key,
        source.source_sha256,
    )
    return _DailyInput(candles, periods.d1, periods.last_closed_d1)


def _raw_utc(label: datetime) -> datetime:
    # The clock builder has already validated the raw label. Its legacy
    # schedule expresses the feed clock as a fixed displacement from ET.
    if label < _ATHENS_CUTOFF:
        return (label - _LEGACY_OFFSET).replace(tzinfo=_ET).astimezone(UTC)
    return label.replace(tzinfo=_ATHENS).astimezone(UTC)


def _source_gap_prefix(ts: NDArray[np.datetime64]) -> tuple[int, ...]:
    if not len(ts):
        return ()
    differences = np.diff(ts)
    lower = np.timedelta64(_OUTAGE - _OFFSET_CHANGE_BOUND)
    upper = np.timedelta64(_OUTAGE + _OFFSET_CHANGE_BOUND)
    gaps = differences > upper
    # Resolve elapsed time from the feed clock only where its offset can
    # change which side of the cutoff a raw difference falls on.
    for row in np.flatnonzero((differences > lower) & ~gaps):
        previous, current = ts[row : row + 2].tolist()
        gaps[row] = _raw_utc(current) - _raw_utc(previous) > _OUTAGE
    return (0, *np.cumsum(gaps).tolist())


def _daily_timeline(
    source: Candles, daily: _DailyInput, *, execute_d1: bool
) -> _Timeline:
    prefix = _source_gap_prefix(source.ts)
    sessions = daily.closed_sessions if execute_d1 else daily.sessions
    dates = np.array([bar.period_start for bar in sessions], dtype="datetime64[D]")
    if not execute_d1:
        counts = np.array([bar.n_h1 for bar in sessions], dtype=np.int64)
        return _Timeline(np.repeat(dates, counts), prefix)
    return _Timeline(
        np.frombuffer(dates.tobytes(), dtype=dates.dtype),
        tuple(prefix[bar.last_h1_index] for bar in sessions),
        tuple(prefix[bar.first_h1_index] for bar in sessions),
    )
