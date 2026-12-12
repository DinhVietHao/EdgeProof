"""Evaluate fixed monthly screening rules on closed ET17 bid bars."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date
from enum import StrEnum
from typing import Literal

from engine.screening.clock import (
    SCHEDULE_VERSION,
    D1Bar,
    ScheduledSession,
    SessionBin,
    session_calendar,
)
from engine.screening.data import Instrument
from engine.screening.execution import THIRDS_PER_UNIT, Decision, Split


class Rule(StrEnum):
    """The three defined monthly screening rules."""

    R1 = "R1"
    R2 = "R2"
    R3 = "R3"


_MOMENTUM_INSTRUMENTS = (
    Instrument.XAUUSD,
    Instrument.XAGUSD,
    Instrument.EURUSD,
    Instrument.GBPUSD,
    Instrument.USDJPY,
    Instrument.AUDUSD,
    Instrument.DEUIDXEUR,
    Instrument.BRENTCMDUSD,
)
_TREND_INSTRUMENTS = (
    Instrument.DEUIDXEUR,
    Instrument.XAUUSD,
    Instrument.XAGUSD,
    Instrument.BRENTCMDUSD,
)
_START_YEARS = {
    Instrument.EURUSD: 2005,
    Instrument.GBPUSD: 2005,
    Instrument.USDJPY: 2005,
    Instrument.AUDUSD: 2005,
    Instrument.NZDUSD: 2005,
    Instrument.USDCAD: 2005,
    Instrument.USDCHF: 2005,
    Instrument.XAUUSD: 2006,
    Instrument.XAGUSD: 2008,
    Instrument.DEUIDXEUR: 2014,
    Instrument.BRENTCMDUSD: 2018,
}
_LONG_LOOKBACK = 252
_MOMENTUM_LOOKBACKS = {Rule.R1: (_LONG_LOOKBACK,), Rule.R2: (21, 63, _LONG_LOOKBACK)}
_TREND_MONTHS = 10


def rule_instruments(rule: Rule) -> tuple[Instrument, ...]:
    """Return the instruments in declaration order for the given monthly rule."""
    return _TREND_INSTRUMENTS if rule is Rule.R3 else _MOMENTUM_INSTRUMENTS


def _slot_id(rule: Rule, instrument: Instrument) -> str:
    if instrument not in rule_instruments(rule):
        raise ValueError(f"inactive rule slot {rule}.{instrument}")
    return f"{rule}.{instrument}"


def permitted_first_key(instrument: Instrument) -> date:
    """Return the first permitted ET calendar date for a screening instrument."""
    return date(_START_YEARS[instrument], 1, 1)


def rule_definition(rule: Rule, instrument: Instrument) -> dict[str, object]:
    """Return canonical definition fields or raise ValueError for an inactive slot."""
    _slot_id(rule, instrument)
    params = (
        {"month_ends": _TREND_MONTHS}
        if rule is Rule.R3
        else {"lookback_sessions": list(_MOMENTUM_LOOKBACKS[rule])}
    )
    return {
        "schema": "edgeproof-rule-def-v1",
        "rule": rule.value,
        "instrument": instrument.value,
        "params": params,
        "schedule_version": SCHEDULE_VERSION,
        "first_key": permitted_first_key(instrument).isoformat(),
    }


def _has_session_field_types(session: object) -> bool:
    if type(session) is not ScheduledSession:
        return False
    interval = session.interval
    return (
        type(interval) is SessionBin
        and type(interval.key) is date
        and type(interval.open_ms) is int
        and type(interval.close_ms) is int
        and type(session.scheduled_minutes) is int
        and type(session.ordinal) is int
        and type(session.is_month_end) is bool
    )


@dataclass(frozen=True, slots=True)
class RuleCalendar:
    """An instrument calendar through an inclusive ET key, reusable across rules."""

    instrument: Instrument
    last_key: date
    sessions: tuple[ScheduledSession, ...]

    def __post_init__(self) -> None:
        """Raise ValueError if sessions differ from the anchored schedule."""
        first_key = permitted_first_key(self.instrument)
        if type(self.last_key) is not date:
            raise ValueError(
                f"invalid calendar for {self.instrument}: {self.last_key!r}"
            )
        expected = session_calendar(self.instrument, first_key, self.last_key)
        if (
            not all(_has_session_field_types(session) for session in self.sessions)
            or self.sessions != expected
        ):
            raise ValueError(
                f"invalid calendar for {self.instrument} from {first_key} through "
                f"{self.last_key}"
            )
        object.__setattr__(self, "sessions", expected)


type RuleStatus = Literal["decided", "skipped_month_end", "undefined_lookback"]


@dataclass(frozen=True, slots=True)
class RuleRecord:
    """One scheduled month-end with its UTC epoch ms close and target in thirds."""

    slot_id: str
    month_end_key: date
    timestamp_ms: int
    status: RuleStatus
    endpoint_keys: tuple[date | None, ...]
    component_signs: tuple[int, ...]
    target_thirds: int | None


@dataclass(frozen=True, slots=True)
class RuleEvaluation:
    """The ordered candidate records and executable decisions for one slot."""

    records: tuple[RuleRecord, ...]
    decisions: tuple[Decision, ...]


def _eligible_closes(calendar: RuleCalendar, bars: Iterable[D1Bar]) -> dict[date, int]:
    sessions = {session.interval.key: session for session in calendar.sessions}
    closes: dict[date, int] = {}
    previous_key = date.min
    for index, bar in enumerate(bars):
        if not _has_session_field_types(bar.session):
            raise ValueError(f"invalid D1 bar session fields at index {index}")
        key = bar.session.interval.key
        scheduled = sessions.get(key)
        if scheduled is None or key <= previous_key:
            raise ValueError(f"out-of-calendar or non-increasing D1 bar key {key}")
        previous_key = key
        # Bar builders can start at a different key, so their ordinals can differ.
        if replace(bar.session, ordinal=scheduled.ordinal) != scheduled:
            raise ValueError(f"D1 bar session differs from the calendar at {key}")
        if not replace(bar, session=scheduled).eligible:
            continue
        if bar.ohlc is None or type(bar.ohlc.close_ticks) is not int:
            raise ValueError(f"eligible D1 bar at {key} needs an integer close")
        closes[key] = bar.ohlc.close_ticks
    return closes


def _endpoint_keys(
    rule: Rule,
    sessions: tuple[ScheduledSession, ...],
    month_ends: tuple[ScheduledSession, ...],
    month_index: int,
) -> tuple[date | None, ...]:
    if rule is Rule.R3:
        start = month_index + 1 - _TREND_MONTHS
        return tuple(
            month_ends[index].interval.key if index >= 0 else None
            for index in range(start, month_index + 1)
        )
    ordinal = month_ends[month_index].ordinal
    return tuple(
        sessions[ordinal - lag].interval.key if ordinal >= lag else None
        for lag in _MOMENTUM_LOOKBACKS[rule]
    )


def _target(
    rule: Rule, close: int, endpoints: list[int]
) -> tuple[tuple[int, ...], int]:
    if rule is Rule.R3:
        above_mean = _TREND_MONTHS * close > sum(endpoints)
        return (), THIRDS_PER_UNIT if above_mean else 0
    signs = tuple((close > endpoint) - (close < endpoint) for endpoint in endpoints)
    return signs, THIRDS_PER_UNIT * signs[0] if rule is Rule.R1 else sum(signs)


def _candidate(
    slot_id: str,
    rule: Rule,
    session: ScheduledSession,
    keys: tuple[date | None, ...],
    closes: dict[date, int],
) -> RuleRecord:
    key, timestamp_ms = session.interval.key, session.interval.close_ms
    close = closes.get(key)
    if close is None:
        return RuleRecord(
            slot_id, key, timestamp_ms, "skipped_month_end", keys, (), None
        )
    endpoints = [closes[k] for k in keys if k is not None and k in closes]
    if len(endpoints) != len(keys):
        return RuleRecord(
            slot_id, key, timestamp_ms, "undefined_lookback", keys, (), None
        )
    signs, target = _target(rule, close, endpoints)
    return RuleRecord(slot_id, key, timestamp_ms, "decided", keys, signs, target)


def evaluate_rule(
    rule: Rule, calendar: RuleCalendar, bars: Iterable[D1Bar], split: Split
) -> RuleEvaluation:
    """Evaluate candidates within inclusive split bounds, in UTC epoch ms.

    The caller builds bars from the calendar instrument's bid source. Raise
    ValueError for an inactive slot or invalid, unordered or out-of-calendar bars.
    """
    slot_id = _slot_id(rule, calendar.instrument)
    closes = _eligible_closes(calendar, bars)
    month_ends = tuple(session for session in calendar.sessions if session.is_month_end)
    records = tuple(
        _candidate(
            slot_id,
            rule,
            session,
            _endpoint_keys(rule, calendar.sessions, month_ends, month_index),
            closes,
        )
        for month_index, session in enumerate(month_ends)
        if split.start_ms <= session.interval.close_ms <= split.end_ms
    )
    decisions = tuple(
        Decision(record.timestamp_ms, record.target_thirds)
        for record in records
        if record.target_thirds is not None
    )
    return RuleEvaluation(records, decisions)
