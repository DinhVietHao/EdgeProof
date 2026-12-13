"""D-198 portfolio scores, joint assignments and exact accounting replay."""

from dataclasses import replace
from datetime import date
from fractions import Fraction
from itertools import pairwise
from unittest.mock import patch

import pytest
from engine.screening import HOLDOUT_START_MS, MINUTE_MS
from engine.screening import family_v2_portfolio as portfolio
from engine.screening.accounting import Checkpoint, ScenarioResult, account_screening
from engine.screening.clock import session_bin
from engine.screening.data import (
    OHLC,
    Instrument,
    M1Pair,
    M1Row,
    SwapMode,
    SwapSpec,
    pair_minutes,
)
from engine.screening.execution import Decision, _boundaries
from engine.screening.family_v2 import parse_null_v2, v2_calendars
from engine.screening.family_v2_portfolio import Member, joint_null, score_portfolio
from engine.screening.inference import ScoreWindow
from engine.screening.rules import RuleRecord

_FP = bytes(range(32)).hex()
_START = date(2006, 12, 29)
_WINDOW = ScoreWindow(session_bin(_START).close_ms, HOLDOUT_START_MS)
_IDS = "audusd eurusd gbpusd nzdusd usdcad usdchf usdjpy xauusd".split()
_CURRENCIES = "USD USD USD USD CAD CHF JPY USD".split()
_INTERVALS = 3915
_VECTORS = {
    0: "102 102 2130",
    1: "210 012 1032",
    2: "120 012 3210",
    3: "021 120 3120",
    4: "201 201 1023",
    9998: "102 012 1032",
}


def _pair(close: int, ticks: int) -> M1Pair:
    label = close - 60 * MINUTE_MS

    def row(price: int) -> M1Row:
        return M1Row(label, OHLC(price, price, price, price), Fraction(1))

    return next(pair_minutes((row(ticks - 1),), (row(ticks + 1),)))


def _record(member: str, key: date, target: int | None) -> RuleRecord:
    return RuleRecord(
        f"R2.{member}",
        key,
        session_bin(key).close_ms,
        "decided" if target is not None else "skipped_month_end",
        (),
        (),
        target,
    )


def _member(index: int, times: tuple[int, ...]) -> Member:
    member = _IDS[index]
    instrument = Instrument(member)
    scale = 10**instrument.digits
    swap = SwapSpec(
        instrument,
        _CURRENCIES[index],
        SwapMode.POINTS,
        Fraction(-2),
        Fraction(1),
        Fraction(1, scale),
        Fraction(100000),
        (1, 1, 3, 1, 1),
    )
    keys = [
        s.interval.key
        for s in v2_calendars()[instrument]
        if s.is_month_end and s.interval.key >= _START
    ]
    records = tuple(
        _record(member, key, (i + index) % 7 - 3) for i, key in enumerate(keys)
    )
    decisions = [
        Decision(r.timestamp_ms, r.target_thirds)
        for r in records
        if r.target_thirds is not None
    ]
    minutes = tuple(_pair(t, 100001 + 10000 * index + i) for i, t in enumerate(times))
    result = account_screening(_WINDOW.split, swap, decisions, minutes)
    return Member(swap, result, records, minutes)


@pytest.fixture(scope="module")
def members() -> tuple[Member, ...]:
    """Use synthetic grid prices across every weekday of the IS split."""
    times = tuple(b.timestamp_ms for b in _boundaries(_WINDOW.split))
    assert len(times) == _INTERVALS + 1
    return tuple(_member(i, times) for i in range(8))


def _expected(member: Member, stress: bool) -> Fraction:
    total = Fraction()
    for prev, cur in pairwise(member.result.checkpoints):
        mark = cur.mark if member.swap.instrument.value.startswith("usd") else prev.mark
        before = prev.x2.nav if stress else prev.x1.nav
        after = cur.x2.nav if stress else cur.x1.nav
        assert mark and before is not None and after is not None
        total += (after - before) / mark.price
    return total / _INTERVALS


def test_native_translation_and_replay_match_accounting(
    members: tuple[Member, ...],
) -> None:
    """Compare both scenarios and unpermuted x1 replay with independent sums."""
    observed = score_portfolio(members)
    tapes = portfolio._tapes(members)
    expected = Fraction()
    for member, tape in zip(members, tapes, strict=True):
        targets = {
            r.timestamp_ms: r.target_thirds
            for r in member.records
            if r.target_thirds is not None
        }
        score = _expected(member, False)
        assert portfolio._replay(tape, targets) == score
        expected += score
    assert observed.x1.score == expected / 8
    assert observed.x2.score == sum(_expected(m, True) for m in members) / 8
    assert observed.x1.score != observed.x2.score


def _points(m: Member, points: tuple[Checkpoint, ...]) -> Member:
    return replace(m, result=replace(m.result, checkpoints=points))


def test_fill_floor_and_rounding(members: tuple[Member, ...]) -> None:
    """One trading member suffices and only the final mean rounds."""
    flat = tuple(replace(m, result=replace(m.result, fills=())) for m in members)
    assert score_portfolio(flat).x1.reason == "no_fill"
    assert parse_null_v2(joint_null(flat, _FP)) == 1
    assert joint_null(flat, _FP).reason == "observed_inconclusive"
    assert score_portfolio((members[0], *flat[1:])).x1.status == "ok"
    assert portfolio.PortfolioScore(Fraction(5, 2000000)).display == "0.000002"


def test_reason_order_and_member(members: tuple[Member, ...]) -> None:
    """Scenario issues precede marks, which precede short samples and no fills."""
    short = [
        _points(m, (m.result.checkpoints[0], m.result.checkpoints[-1])) for m in members
    ]
    score = score_portfolio(short).x1
    assert (score.reason, score.member) == ("short_sample", "audusd")
    for index in (1, 2):
        first, last = short[index].result.checkpoints
        short[index] = _points(short[index], (replace(first, mark=None), last))
    m = short[3]
    short[3] = replace(m, result=replace(m.result, x2=ScenarioResult(None, ())))
    scores = score_portfolio(short)
    assert (scores.x1.reason, scores.x1.member) == ("no_mark", "eurusd")
    assert (scores.x2.reason, scores.x2.member) == ("upstream_inconclusive", "nzdusd")


def test_binding_and_diagnostics(members: tuple[Member, ...]) -> None:
    """Reject order, membership, currency and calendar errors with field context."""
    m = members[-1]
    points = m.result.checkpoints
    cases = [
        (members[:-1], "xauusd.*member"),
        ((*members, m), "xauusd.*member"),
        (tuple(reversed(members)), "audusd.*member"),
        (
            (*members[:-1], replace(m, swap=replace(m.swap, profit_currency="JPY"))),
            "xauusd.*profit_currency",
        ),
        ((*members[:-1], _points(m, points[1:])), "xauusd.*start"),
        ((*members[:-1], _points(m, points[:-1])), "xauusd.*end"),
        ((*members[:-1], _points(m, (points[0], *points[2:]))), "xauusd.*checkpoint"),
        ((*members[:-1], replace(m, records=m.records[1:])), "xauusd.*month_end"),
        ((*members[:-1], replace(m, records=members[0].records)), "xauusd.*slot_id"),
    ]
    for inputs, pattern in cases:
        with pytest.raises(ValueError) as error:
            score_portfolio(inputs)
        name, field = pattern.split(".*")
        assert name in str(error.value) and field in str(error.value)


@pytest.mark.parametrize("bad", [True, -4, 4])
def test_thirds_and_quarter_location(members: tuple[Member, ...], bad: int) -> None:
    """Require real integers and locate the invalid member and stratum."""
    first, *rest = members
    with pytest.raises(ValueError, match="audusd.*holding_thirds"):
        score_portfolio(
            [replace(first, result=replace(first.result, holding_thirds=bad)), *rest]
        )
    records = list(first.records)
    records[1] = replace(records[1], target_thirds=bad)
    with pytest.raises(ValueError) as error:
        score_portfolio([replace(first, records=tuple(records)), *rest])
    assert all(word in str(error.value) for word in ("audusd", "Q1", "target_thirds"))


def test_mask_status_and_fingerprint(members: tuple[Member, ...]) -> None:
    """Reject a held month carrying a target and invalid fingerprint syntax."""
    m, *rest = members
    records = list(m.records)
    records[1] = replace(records[1], status="undefined_lookback")
    with pytest.raises(ValueError, match="audusd.*Q1.*mask"):
        joint_null([replace(m, records=tuple(records)), *rest], _FP)
    with pytest.raises(ValueError, match="fingerprint"):
        joint_null(members, _FP.upper())


def test_stale_and_missing_terminal_marks(members: tuple[Member, ...]) -> None:
    """Carry a stale CAD mark but reject an open book without a terminal quote."""
    m = members[4]
    minutes = tuple(m.minutes)
    quotes = minutes[:10] + minutes[11:]
    start = m.records[0].timestamp_ms
    result = account_screening(_WINDOW.split, m.swap, [Decision(start, 3)], quotes)
    assert result.checkpoints[10].stale
    stale = replace(m, minutes=quotes, result=result)
    good, bad = portfolio._tapes([stale, replace(m, minutes=minutes[:-1])])
    assert portfolio._replay(good, {start: 3}) == _expected(stale, False)
    assert portfolio._replay(bad, {start: 3}) is None
    assert portfolio._replay(bad, {}) == 0


def test_joint_draw_matches_accounting(members: tuple[Member, ...]) -> None:
    """Verify a full permuted draw, including both fixed edges, against accounting."""
    plan = portfolio._plan(tuple(m.records for m in members))
    fp = bytes.fromhex(_FP)
    expected = Fraction()
    for m, path in zip(members, portfolio._draw(plan, fp, 0), strict=True):
        for record in (m.records[0], *m.records[-3:]):
            assert path[record.timestamp_ms] == record.target_thirds
        decisions = [Decision(t, path[t]) for t in sorted(path)]
        result = account_screening(_WINDOW.split, m.swap, decisions, m.minutes)
        expected += _expected(replace(m, result=result), False)
    assert portfolio._draw_score(portfolio._tapes(members), plan, fp, 0) == expected / 8


def _vector_records(index: int) -> tuple[RuleRecord, ...]:
    ends = {
        (s.interval.key.year, s.interval.key.month): s.interval.key
        for s in v2_calendars()[Instrument(_IDS[index])]
        if s.is_month_end
    }
    records = [_record(_IDS[index], _START, -3)]
    for year, quarter in [(y, 1) for y in range(2007, 2013)] + [
        (y, 2) for y in range(2013, 2017)
    ]:
        source = year - (2007 if year < 2010 else 2010 if year < 2013 else 2013)
        skip = (
            index == 0
            and year < 2010
            or index == 1
            and 2010 <= year < 2013
            or index < 2
            and quarter == 2
        )
        for offset, target in enumerate((None if skip else 1, 0, source)):
            key = ends[year, 3 * quarter - 2 + offset]
            records.append(_record(_IDS[index], key, target))
    return tuple(records)


def test_joint_vectors() -> None:
    """Check destination dates, all eight source indices and non-decisions."""
    rows = tuple(_vector_records(i) for i in range(8))
    plan = portfolio._plan(rows)
    assert portfolio._orbit(plan) == 864
    for draw, expected in _VECTORS.items():
        paths = portfolio._draw(plan, bytes.fromhex(_FP), draw)
        actual = []
        for records, path in zip(rows, paths, strict=True):
            assert set(path) == {
                r.timestamp_ms for r in records if r.target_thirds is not None
            }
            assert path[records[0].timestamp_ms] == -3
            digits = "".join(str(path[r.timestamp_ms]) for r in records[3::3])
            actual.append(f"{digits[:3]} {digits[3:6]} {digits[6:]}")
        print(draw, actual[0])
        assert actual == [expected] * 8


def test_joint_multiplicity_uses_every_member() -> None:
    """Three blocks differing only in the last member give three assignments for AAB."""
    rows = []
    for i in range(8):
        row = _vector_records(i)[:10]
        rows.append(
            tuple(
                replace(r, target_thirds=0) if r.target_thirds is not None else r
                for r in row
            )
        )
    last = rows[-1]
    rows[-1] = (*last[:-1], replace(last[-1], target_thirds=2))
    assert portfolio._orbit(portfolio._plan(tuple(rows))) == 3


def test_small_orbit_and_invalid(members: tuple[Member, ...]) -> None:
    """Identical joint targets collapse the orbit. A bad replay stops immediately."""
    same = tuple(
        replace(m, records=tuple(replace(r, target_thirds=1) for r in m.records))
        for m in members
    )
    with patch.object(portfolio, "_replay", return_value=None) as replay:
        small = joint_null(same, _FP)
        assert (small.reason, small.orbit, parse_null_v2(small)) == (
            "small_orbit",
            1,
            Fraction(1),
        )
        replay.assert_not_called()
        invalid = joint_null(members, _FP)
        assert (invalid.reason, parse_null_v2(invalid)) == ("null_invalid", Fraction(1))
        replay.assert_called_once()


def test_completed_ties_and_draw_count(members: tuple[Member, ...]) -> None:
    """Exercise all draw indices with a controlled tie and strict losses."""
    observed = score_portfolio(members).x1.score
    assert observed is not None
    draws = []

    def controlled(*args: object) -> Fraction:
        draws.append(args[-1])
        return observed if args[-1] == 9998 else observed - 1

    with patch.object(portfolio, "_draw_score", controlled):
        result = joint_null(members, _FP)
    assert draws == list(range(9999))
    assert result.b == 1
    assert parse_null_v2(result) == Fraction(1, 5000)
