"""Synthetic ET17 bars for the monthly screening rules."""

from dataclasses import replace
from datetime import date, datetime, time, timedelta
from fractions import Fraction
from typing import cast

import pytest
from engine.screening import MINUTE_MS
from engine.screening.clock import (
    BarWindow,
    D1Bar,
    ScheduledSession,
    SessionBin,
    build_d1_bars,
    is_scheduled,
    session_calendar,
)
from engine.screening.data import OHLC, Instrument, M1Row
from engine.screening.execution import Decision, Split
from engine.screening.rules import (
    Rule,
    RuleCalendar,
    _candidate,
    _eligible_closes,
    _endpoint_keys,
    evaluate_rule,
    permitted_first_key,
)

_INSTRUMENT = Instrument.XAUUSD
_FIRST_KEY = date(2006, 1, 1)
_LAST_KEY = date(2007, 6, 29)
_LARGE_CLOSE = (1 << 55) + 1


@pytest.fixture(scope="module")
def calendar() -> RuleCalendar:
    sessions = session_calendar(_INSTRUMENT, _FIRST_KEY, _LAST_KEY)
    return RuleCalendar(_INSTRUMENT, _LAST_KEY, sessions)


@pytest.fixture
def month_ends(calendar: RuleCalendar) -> tuple[ScheduledSession, ...]:
    return tuple(session for session in calendar.sessions if session.is_month_end)


def _bar(session: ScheduledSession, close: int = _LARGE_CLOSE) -> D1Bar:
    return D1Bar(
        session,
        session.scheduled_minutes,
        0,
        OHLC(close, close, close, close),
        Fraction(),
    )


def _only(session: ScheduledSession) -> Split:
    return Split(session.interval.open_ms, session.interval.close_ms)


@pytest.mark.parametrize(
    "instrument", (Instrument.NZDUSD, Instrument.USDCAD, Instrument.USDCHF)
)
def test_fx3_calendar_anchors_lookback_at_2005(instrument: Instrument) -> None:
    first_key, month_end_key = date(2005, 1, 1), date(2005, 1, 31)
    assert permitted_first_key(instrument) == first_key
    sessions = session_calendar(instrument, first_key, month_end_key)
    calendar = RuleCalendar(instrument, month_end_key, sessions)
    assert calendar.sessions[0].interval.key == date(2005, 1, 3)
    month_end = calendar.sessions[-1]
    assert month_end.is_month_end
    bar = _bar(month_end)
    # Exercise the lookback without activating a family v1 slot for this feed.
    endpoints = _endpoint_keys(Rule.R1, calendar.sessions, (month_end,), 0)
    assert endpoints == (None,)
    closes = _eligible_closes(calendar, (bar,))
    candidate = _candidate(f"R1.{instrument}", Rule.R1, month_end, endpoints, closes)
    assert candidate.status == "undefined_lookback"
    assert candidate.target_thirds is None


def _nearby_bars(
    calendar: RuleCalendar, current: ScheduledSession, signs: tuple[int, ...]
) -> tuple[D1Bar, ...]:
    endpoints = zip((21, 63, 252), signs, strict=True)
    history = [
        _bar(calendar.sessions[current.ordinal - lag], _LARGE_CLOSE - sign)
        for lag, sign in endpoints
    ]
    return (*reversed(history), _bar(current))


def test_r1_exact_zero_component(calendar: RuleCalendar) -> None:
    current = calendar.sessions[-1]
    start = calendar.sessions[current.ordinal - 252]
    result = evaluate_rule(
        Rule.R1, calendar, (_bar(start), _bar(current)), _only(current)
    )
    assert result.records[0].component_signs == (0,)
    assert result.records[0].endpoint_keys == (start.interval.key,)
    assert result.decisions == (Decision(current.interval.close_ms, 0),)


def test_r2_exact_zero_component(calendar: RuleCalendar) -> None:
    current = calendar.sessions[-1]
    result = evaluate_rule(
        Rule.R2, calendar, _nearby_bars(calendar, current, (1, 0, 1)), _only(current)
    )
    assert result.records[0].component_signs == (1, 0, 1)
    assert result.decisions == (Decision(current.interval.close_ms, 2),)


@pytest.mark.parametrize(
    ("signs", "target"),
    [
        ((-1, -1, -1), -3),
        ((-1, -1, 0), -2),
        ((1, -1, -1), -1),
        ((-1, 0, 1), 0),
        ((-1, 1, 1), 1),
        ((1, 1, 0), 2),
        ((1, 1, 1), 3),
    ],
)
def test_r2_all_seven_targets(
    calendar: RuleCalendar, signs: tuple[int, ...], target: int
) -> None:
    current = calendar.sessions[-1]
    result = evaluate_rule(
        Rule.R2, calendar, _nearby_bars(calendar, current, signs), _only(current)
    )
    record = result.records[0]
    assert record.component_signs == signs
    assert record.target_thirds == target
    assert record.endpoint_keys == tuple(
        calendar.sessions[current.ordinal - lag].interval.key for lag in (21, 63, 252)
    )
    assert result.decisions == (Decision(current.interval.close_ms, target),)


def test_r3_equality_including_current_close(
    calendar: RuleCalendar, month_ends: tuple[ScheduledSession, ...]
) -> None:
    window = month_ends[-10:]
    closes = (_LARGE_CLOSE - 1, _LARGE_CLOSE + 1, *([_LARGE_CLOSE] * 8))
    bars = tuple(
        _bar(session, close) for session, close in zip(window, closes, strict=True)
    )
    result = evaluate_rule(Rule.R3, calendar, bars, _only(window[-1]))
    assert result.records[0].endpoint_keys == tuple(s.interval.key for s in window)
    assert result.records[0].component_signs == ()
    assert result.decisions == (Decision(window[-1].interval.close_ms, 0),)


def test_r3_strictly_above_mean_using_current_close(
    calendar: RuleCalendar, month_ends: tuple[ScheduledSession, ...]
) -> None:
    window = month_ends[-10:]
    bars = (*map(_bar, window[:-1]), _bar(window[-1], _LARGE_CLOSE + 1))
    result = evaluate_rule(Rule.R3, calendar, bars, _only(window[-1]))
    assert result.decisions == (Decision(window[-1].interval.close_ms, 3),)


@pytest.mark.parametrize("rule", list(Rule))
def test_missing_lookback_start_holds_even_with_an_earlier_bar(
    calendar: RuleCalendar, month_ends: tuple[ScheduledSession, ...], rule: Rule
) -> None:
    current = month_ends[-1]
    missing = (
        month_ends[-10] if rule is Rule.R3 else calendar.sessions[current.ordinal - 252]
    )
    bars = (_bar(session) for session in calendar.sessions if session != missing)
    result = evaluate_rule(rule, calendar, bars, _only(current))
    assert result.records[0].status == "undefined_lookback"
    assert missing.interval.key in result.records[0].endpoint_keys
    assert result.records[0].target_thirds is None
    assert result.decisions == ()


@pytest.mark.parametrize("rule", list(Rule))
def test_ineligible_final_month_end_skips_instead_of_using_previous_session(
    calendar: RuleCalendar, month_ends: tuple[ScheduledSession, ...], rule: Rule
) -> None:
    current = month_ends[-1]
    bars = [
        *map(_bar, calendar.sessions[:-1]),
        replace(_bar(current), observed_minutes=1),
    ]
    result = evaluate_rule(rule, calendar, bars, _only(current))
    assert result.records[0].status == "skipped_month_end"
    assert result.records[0].month_end_key == current.interval.key
    assert result.records[0].target_thirds is None
    assert result.decisions == ()


def test_missing_month_end_takes_precedence_over_undefined_lookback(
    calendar: RuleCalendar, month_ends: tuple[ScheduledSession, ...]
) -> None:
    result = evaluate_rule(Rule.R1, calendar, (), _only(month_ends[0]))
    assert result.records[0].status == "skipped_month_end"
    assert result.records[0].endpoint_keys == (None,)
    assert result.decisions == ()


@pytest.mark.parametrize("rule", [Rule.R1, Rule.R2])
def test_momentum_warmup_uses_scheduled_session_ordinals(
    calendar: RuleCalendar, month_ends: tuple[ScheduledSession, ...], rule: Rule
) -> None:
    split = Split(
        calendar.sessions[0].interval.close_ms, month_ends[-1].interval.close_ms
    )
    result = evaluate_rule(rule, calendar, map(_bar, calendar.sessions), split)
    first = next(
        index for index, month in enumerate(month_ends) if month.ordinal >= 252
    )
    assert all(row.status == "undefined_lookback" for row in result.records[:first])
    assert result.decisions[0].timestamp_ms == month_ends[first].interval.close_ms
    assert len(result.decisions) == len(month_ends) - first


def test_split_cut_includes_both_boundaries_only(
    calendar: RuleCalendar, month_ends: tuple[ScheduledSession, ...]
) -> None:
    before, start, end, after = (s.interval.close_ms for s in month_ends[-4:])
    result = evaluate_rule(
        Rule.R1, calendar, map(_bar, calendar.sessions), Split(start, end)
    )
    assert before < start < end < after
    assert tuple(row.timestamp_ms for row in result.records) == (start, end)
    assert result.decisions == (Decision(start, 0), Decision(end, 0))


@pytest.mark.parametrize("rule", list(Rule))
def test_adversarial_future_closes_preserve_record_and_decision_at_t(
    calendar: RuleCalendar, month_ends: tuple[ScheduledSession, ...], rule: Rule
) -> None:
    current = month_ends[-2]
    bars = tuple(
        _bar(session, _LARGE_CLOSE + session.ordinal) for session in calendar.sessions
    )
    split = _only(current)
    known = bars[: current.ordinal + 1]
    prefix = evaluate_rule(rule, calendar, known, split)
    assert prefix.decisions == (Decision(current.interval.close_ms, 3),)
    if rule is not Rule.R3:
        assert prefix.records[0].component_signs == (1,) * len(
            prefix.records[0].endpoint_keys
        )
    # This close is lower than every endpoint used by R1, R2 and R3 at T.
    adversarial = (
        _bar(session, _LARGE_CLOSE - 1)
        for session in calendar.sessions[current.ordinal + 1 :]
    )
    assert evaluate_rule(rule, calendar, bars, split) == prefix
    assert evaluate_rule(rule, calendar, (*known, *adversarial), split) == prefix


@pytest.mark.parametrize("indices", [(0, 0), (1, 0)])
def test_duplicate_or_reversed_bar_keys_raise(
    calendar: RuleCalendar, indices: tuple[int, ...]
) -> None:
    bars = tuple(_bar(calendar.sessions[i]) for i in indices)
    with pytest.raises(ValueError, match="non-increasing D1 bar key"):
        evaluate_rule(Rule.R1, calendar, bars, _only(calendar.sessions[-1]))


def test_out_of_calendar_bar_key_raises(calendar: RuleCalendar) -> None:
    next_key = calendar.last_key + timedelta(days=3)
    outside = session_calendar(_INSTRUMENT, next_key, next_key)[0]
    with pytest.raises(ValueError, match=str(next_key)):
        evaluate_rule(Rule.R1, calendar, (_bar(outside),), _only(calendar.sessions[-1]))


def test_calendar_must_match_instrument_schedule_and_anchored_range() -> None:
    last_key = date(2006, 1, 31)
    truncated = session_calendar(_INSTRUMENT, date(2006, 1, 3), last_key)
    with pytest.raises(ValueError, match="invalid calendar for xauusd"):
        RuleCalendar(_INSTRUMENT, last_key, truncated)
    other_instrument = session_calendar(Instrument.EURUSD, _FIRST_KEY, last_key)
    with pytest.raises(ValueError, match="invalid calendar for xauusd"):
        RuleCalendar(_INSTRUMENT, last_key, other_instrument)


def test_calendar_rejects_equal_float_ordinal(calendar: RuleCalendar) -> None:
    session = calendar.sessions[345]
    invalid = replace(session, ordinal=cast(int, 345.0))
    sessions = (*calendar.sessions[:345], invalid, *calendar.sessions[346:])
    with pytest.raises(ValueError, match="invalid calendar for xauusd"):
        RuleCalendar(_INSTRUMENT, _LAST_KEY, sessions)


def test_calendar_rejects_bool_ordinal(calendar: RuleCalendar) -> None:
    invalid = replace(calendar.sessions[1], ordinal=True)
    sessions = (calendar.sessions[0], invalid, *calendar.sessions[2:])
    with pytest.raises(ValueError, match="invalid calendar for xauusd"):
        RuleCalendar(_INSTRUMENT, _LAST_KEY, sessions)


def test_calendar_rejects_datetime_last_key(calendar: RuleCalendar) -> None:
    last_key = datetime.combine(calendar.last_key, time.min)
    with pytest.raises(ValueError, match="invalid calendar for xauusd"):
        RuleCalendar(_INSTRUMENT, last_key, calendar.sessions)


@pytest.mark.parametrize("field", ["ordinal", "is_month_end", "open_ms", "key"])
def test_rule_rejects_inexact_bar_session_types(
    calendar: RuleCalendar, field: str
) -> None:
    current = calendar.sessions[-1]
    interval = current.interval
    invalid = {
        "ordinal": replace(current, ordinal=cast(int, float(current.ordinal))),
        "is_month_end": replace(current, is_month_end=cast(bool, 1)),
        "open_ms": replace(
            current,
            interval=replace(interval, open_ms=cast(int, float(interval.open_ms))),
        ),
        "key": replace(
            current,
            interval=replace(interval, key=datetime.combine(interval.key, time.min)),
        ),
    }[field]
    with pytest.raises(ValueError, match="D1 bar session"):
        evaluate_rule(Rule.R1, calendar, (_bar(invalid),), _only(current))


class _UnexpectedSession:
    def __eq__(self, other: object) -> bool:
        raise AssertionError("calendar compared an invalid session")


@pytest.fixture(params=["missing-interval", "wrong-session-type"])
def malformed_session(
    calendar: RuleCalendar, request: pytest.FixtureRequest
) -> ScheduledSession:
    if request.param == "missing-interval":
        return replace(calendar.sessions[-1], interval=cast(SessionBin, None))
    return cast(ScheduledSession, _UnexpectedSession())


def test_calendar_rejects_malformed_session(
    calendar: RuleCalendar, malformed_session: ScheduledSession
) -> None:
    sessions = (*calendar.sessions[:-1], malformed_session)
    with pytest.raises(ValueError, match="invalid calendar for xauusd"):
        RuleCalendar(_INSTRUMENT, calendar.last_key, sessions)


def test_rule_rejects_malformed_bar_session(
    calendar: RuleCalendar, malformed_session: ScheduledSession
) -> None:
    current = calendar.sessions[-1]
    invalid = replace(_bar(current), session=malformed_session)
    with pytest.raises(ValueError, match="invalid D1 bar session"):
        evaluate_rule(Rule.R1, calendar, (invalid,), _only(current))


@pytest.fixture(scope="module")
def rebuilt_windows(
    calendar: RuleCalendar,
) -> tuple[tuple[D1Bar, ...], tuple[D1Bar, ...]]:
    current = calendar.sessions[-1]
    required_ordinals = {current.ordinal - lag for lag in (21, 63, 252)}
    months = [session for session in calendar.sessions if session.is_month_end]
    required_ordinals.update(session.ordinal for session in months[-10:])
    rows: list[M1Row] = []
    for ordinal in sorted(required_ordinals):
        interval = calendar.sessions[ordinal].interval
        ohlc = OHLC(ordinal, ordinal, ordinal, ordinal)
        rows.extend(
            M1Row(minute_ms, ohlc, Fraction(1))
            for minute_ms in range(interval.open_ms, interval.close_ms, MINUTE_MS)
            if is_scheduled(_INSTRUMENT, minute_ms)
        )
    window = BarWindow(_FIRST_KEY, calendar.last_key, current.interval.close_ms)
    later = replace(window, first_key=date(2006, 2, 1))
    anchored = build_d1_bars(_INSTRUMENT, rows, window).bars
    shifted = build_d1_bars(_INSTRUMENT, rows, later).bars
    assert shifted[-1].session.ordinal < anchored[-1].session.ordinal
    return anchored, shifted


@pytest.mark.parametrize(
    ("rule", "lags"),
    [(Rule.R1, (252,)), (Rule.R2, (21, 63, 252)), (Rule.R3, ())],
)
def test_later_d1_build_window_preserves_endpoints_and_decisions(
    calendar: RuleCalendar,
    month_ends: tuple[ScheduledSession, ...],
    rebuilt_windows: tuple[tuple[D1Bar, ...], tuple[D1Bar, ...]],
    rule: Rule,
    lags: tuple[int, ...],
) -> None:
    anchored, shifted = rebuilt_windows
    current = month_ends[-1]
    split = _only(current)
    expected_endpoints = (
        tuple(calendar.sessions[current.ordinal - lag] for lag in lags)
        if lags
        else month_ends[-10:]
    )
    expected_keys = tuple(session.interval.key for session in expected_endpoints)
    baseline = evaluate_rule(rule, calendar, anchored, split)
    result = evaluate_rule(rule, calendar, shifted, split)
    assert baseline.records[0].endpoint_keys == expected_keys
    assert result.records[0].endpoint_keys == expected_keys
    assert result.records == baseline.records
    assert result.decisions == baseline.decisions == (Decision(split.end_ms, 3),)
