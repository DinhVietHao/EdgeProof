"""Exact family v2 portfolio inference on in-process accounting inputs (D-198)."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from itertools import pairwise, zip_longest
from math import factorial, prod
from typing import Literal, cast

from engine.screening import HOLDOUT_START_MS
from engine.screening.accounting import ScreeningResult, _Book
from engine.screening.clock import session_bin
from engine.screening.data import Instrument, M1Pair, SwapSpec
from engine.screening.execution import THIRDS_PER_UNIT, Mark
from engine.screening.family_v2 import (
    NullInputs,
    completed_probability,
    null_config_v2,
    rule_definition_v2,
    v2_calendars,
)
from engine.screening.inference import (
    _FINGERPRINT,
    _MIN_INTERVALS,
    _MONTHS_PER_QUARTER,
    ObservedScores,
    ReplayTape,
    ScenarioScore,
    ScoreWindow,
    _DrawRandom,
    _replay_point,
    build_replay_tape,
)
from engine.screening.rules import Rule, RuleRecord

type _Scenario = Literal["x1", "x2"]
type _Targets = dict[int, int]
type _Months = tuple[RuleRecord, ...]
type _Mask = tuple[int, ...]
type _Stratum = tuple[int, tuple[_Mask, ...]]


@dataclass(frozen=True, slots=True)
class Member:
    """One member's swap, accounting result, IS candidates and fresh replay stream."""

    swap: SwapSpec
    result: ScreeningResult
    records: _Months
    minutes: Iterable[M1Pair]


@dataclass(frozen=True, slots=True)
class PortfolioScore(ScenarioScore):
    """Exact return per interval or a reason and the first affected member, if any."""

    member: Instrument | None = None


@dataclass(frozen=True, slots=True)
class PortfolioScores(ObservedScores):
    """Independent portfolio results for base and stressed costs."""

    x1: PortfolioScore
    x2: PortfolioScore


def _definition() -> tuple[tuple[Instrument, ...], date]:
    definition = rule_definition_v2()
    names = cast(list[str], definition["members"])
    return tuple(map(Instrument, names)), date.fromisoformat(
        str(definition["first_key"])
    )


def _thirds(value: int | None, location: str) -> None:
    if type(value) is not int or abs(value) > THIRDS_PER_UNIT:
        raise ValueError(f"{location} invalid thirds {value!r}")


def _quarter(key: date) -> int:
    return (key.month - 1) // _MONTHS_PER_QUARTER + 1


def _check_records(member: Member, first: date) -> None:
    name = member.swap.instrument
    expected = tuple(
        s.interval.key
        for s in v2_calendars()[name]
        if s.is_month_end and s.interval.key >= first
    )
    for key, r in zip_longest(expected, member.records):
        if key is None:
            assert r is not None
            raise ValueError(f"{name} extra month_end_key {r.month_end_key!r}")
        location = f"{name} {key.year} Q{_quarter(key)}"
        if r is None or r.month_end_key != key:
            actual = r.month_end_key if r else None
            raise ValueError(f"{location} month_end_key expected {key}, got {actual!r}")
        if r.slot_id != f"{Rule.R2}.{name}":
            raise ValueError(f"{location} slot_id {r.slot_id!r}")
        _check_candidate(r, location)


def _check_candidate(r: RuleRecord, location: str) -> None:
    key = r.month_end_key
    if type(r.timestamp_ms) is not int or r.timestamp_ms != session_bin(key).close_ms:
        raise ValueError(f"{location} timestamp_ms {r.timestamp_ms!r}")
    if r.status == "decided":
        _thirds(r.target_thirds, f"{location} target_thirds")
    elif (
        r.status not in ("skipped_month_end", "undefined_lookback")
        or r.target_thirds is not None
    ):
        raise ValueError(
            f"{location} mask status {r.status!r} target_thirds {r.target_thirds!r}"
        )


def _check_result(member: Member, start: int) -> tuple[int, ...]:
    name = member.swap.instrument
    result = member.result
    currency = name.value[-3:].upper()
    if member.swap.profit_currency != currency or result.profit_currency != currency:
        raise ValueError(
            f"{name} profit_currency expected {currency}, got "
            f"{member.swap.profit_currency!r}, {result.profit_currency!r}"
        )
    _thirds(result.holding_thirds, f"{name} holding_thirds")
    for decision in result.no_orders:
        _thirds(decision.target_thirds, f"{name} no_orders target_thirds")
    times = tuple(point.timestamp_ms for point in result.checkpoints)
    if not times or times[0] != start:
        raise ValueError(f"{name} start checkpoint {times[:1]!r}")
    if times[-1] != HOLDOUT_START_MS:
        raise ValueError(f"{name} end checkpoint {times[-1]!r}")
    if any(type(t) is not int for t in times):
        raise ValueError(f"{name} checkpoint timestamp_ms must be an integer")
    if any(a >= b for a, b in pairwise(times)):
        raise ValueError(f"{name} checkpoint order")
    for point in result.checkpoints:
        _thirds(point.holding_thirds, f"{name} checkpoint holding_thirds")
        mark = point.mark
        if mark is not None and (
            not isinstance(mark, Mark)
            or not isinstance(mark.price, Fraction)
            or mark.price <= 0
        ):
            raise ValueError(f"{name} checkpoint mark {mark!r}")
        values = (point.x1.nav, point.x2.nav)
        if any(v is not None and not isinstance(v, Fraction) for v in values):
            raise ValueError(f"{name} checkpoint NAV {values!r}")
    return times


def _validate(members: Sequence[Member]) -> None:
    names, first = _definition()
    reference = None
    for name, member in zip_longest(names, members):
        if member is None:
            raise ValueError(f"{name} missing member")
        actual = member.swap.instrument
        if name is None or actual is not name:
            raise ValueError(
                f"{name or actual} member order expected {name}, got {actual}"
            )
        times = _check_result(member, session_bin(first).close_ms)
        if reference is not None and times != reference:
            raise ValueError(f"{name} checkpoint list differs from {names[0]}")
        reference = times
        _check_records(member, first)


def _denominator(currency: str, previous: Mark, current: Mark) -> Fraction:
    # D-198 P1 translates native P&L at the closing mark for one USD of base.
    return previous.price if currency == "USD" else current.price


def _member_score(member: Member, scenario: _Scenario) -> PortfolioScore:
    result = member.result
    name = member.swap.instrument
    status = result.x1 if scenario == "x1" else result.x2
    points = result.checkpoints
    values = tuple(p.x1.nav if scenario == "x1" else p.x2.nav for p in points)
    if status.status != "ok" or status.final_cash is None or None in values:
        return PortfolioScore(None, "upstream_inconclusive", name)
    if any(p.mark is None for p in points):
        return PortfolioScore(None, "no_mark", name)
    count = len(points) - 1
    if count < _MIN_INTERVALS:
        return PortfolioScore(None, "short_sample", name)
    total = Fraction()
    for i, (prev, cur) in enumerate(pairwise(points)):
        before, after = values[i : i + 2]
        assert prev.mark and cur.mark and before is not None and after is not None
        total += (after - before) / _denominator(
            result.profit_currency, prev.mark, cur.mark
        )
    return PortfolioScore(total / count)


def _scenario(members: Sequence[Member], scenario: _Scenario) -> PortfolioScore:
    scores = [_member_score(m, scenario) for m in members]
    for reason in ("upstream_inconclusive", "no_mark", "short_sample"):
        if match := next((s for s in scores if s.reason == reason), None):
            return match
    if not any(m.result.fills for m in members):
        return PortfolioScore(None, "no_fill")
    total = sum((s.score for s in scores if s.score is not None), Fraction())
    return PortfolioScore(total / len(scores))


def score_portfolio(members: Sequence[Member]) -> PortfolioScores:
    """Return exact x1 and x2 interval means for ordered IS accounting results.

    Raise ValueError on member, calendar, currency, mark or thirds mismatches.
    Replay streams are left untouched.
    """
    _validate(members)
    return PortfolioScores(_scenario(members, "x1"), _scenario(members, "x2"))


@dataclass(frozen=True, slots=True)
class _Block:
    times: tuple[int, ...]
    targets: tuple[tuple[int | None, ...], ...]


@dataclass(frozen=True, slots=True)
class _Plan:
    fixed: tuple[_Targets, ...]
    strata: tuple[tuple[_Block, ...], ...]


def _copy(paths: tuple[_Targets, ...], times: tuple[int, ...], source: _Block) -> None:
    for path, targets in zip(paths, source.targets, strict=True):
        path.update(
            (t, x) for t, x in zip(times, targets, strict=True) if x is not None
        )


def _block(rows: tuple[_Months, ...], indices: list[int]) -> _Block:
    times = tuple(rows[0][i].timestamp_ms for i in indices)
    targets = tuple(tuple(row[i].target_thirds for i in indices) for row in rows)
    return _Block(times, targets)


def _plan(rows: tuple[_Months, ...]) -> _Plan:
    quarters = defaultdict[tuple[int, int], list[int]](list)
    fixed: tuple[_Targets, ...] = tuple({} for _ in rows)
    for i, r in enumerate(rows[0]):
        key = r.month_end_key
        if r.timestamp_ms < HOLDOUT_START_MS:
            quarters[key.year, _quarter(key)].append(i)
        else:
            terminal = _block(rows, [i])
            _copy(fixed, terminal.times, terminal)
    strata = defaultdict[_Stratum, list[_Block]](list)
    for (_, quarter), indices in quarters.items():
        block = _block(rows, indices)
        if len(block.times) != _MONTHS_PER_QUARTER:
            _copy(fixed, block.times, block)
            continue
        masks = tuple(tuple(int(x is not None) for x in path) for path in block.targets)
        strata[quarter, masks].append(block)
    return _Plan(fixed, tuple(tuple(strata[key]) for key in sorted(strata)))


def _orbit(plan: _Plan) -> int:
    size = 1
    for blocks in plan.strata:
        counts = Counter(block.targets for block in blocks)
        size *= factorial(len(blocks)) // prod(map(factorial, counts.values()))
    return size


def _draw(plan: _Plan, fp32: bytes, draw: int) -> tuple[_Targets, ...]:
    domain = str(null_config_v2()["domain"]).encode("ascii") + b"\x00"
    random = _DrawRandom(domain + fp32 + draw.to_bytes(4, "big"))
    paths = tuple(path.copy() for path in plan.fixed)
    for blocks in plan.strata:
        sources = list(blocks)
        for i in range(len(sources) - 1, 0, -1):
            j = random.index(i + 1)
            sources[i], sources[j] = sources[j], sources[i]
        for destination, source in zip(blocks, sources, strict=True):
            _copy(paths, destination.times, source)
    return paths


@dataclass(frozen=True, slots=True)
class _MemberTape:
    currency: str
    tape: ReplayTape


def _tapes(members: Sequence[Member]) -> tuple[_MemberTape, ...]:
    _, first = _definition()
    window = ScoreWindow(session_bin(first).close_ms, HOLDOUT_START_MS)
    tapes = []
    for m in members:
        times = (r.timestamp_ms for r in m.records if r.status == "decided")
        try:
            tape = build_replay_tape(window, m.swap, times, m.minutes)
        except ValueError as error:
            raise ValueError(f"{m.swap.instrument} replay tape: {error}") from error
        tapes.append(_MemberTape(m.swap.profit_currency, tape))
    return tuple(tapes)


def _replay(member: _MemberTape, targets: _Targets) -> Fraction | None:
    book = _Book()
    holding = 0
    previous = None
    total = Fraction()
    # Fills and swap change the next checkpoint's book in timestamp order.
    for row in member.tape._rows:
        holding, (mark, nav) = _replay_point(row, book, holding, targets)
        if book.issues or mark is None or nav is None:
            return None
        if previous is not None:
            prev_mark, prev_nav = previous
            total += (nav - prev_nav) / _denominator(member.currency, prev_mark, mark)
        previous = (mark, nav)
    return total / (len(member.tape._rows) - 1)


def _draw_score(
    tapes: tuple[_MemberTape, ...], plan: _Plan, fp32: bytes, draw: int
) -> Fraction | None:
    total = Fraction()
    for tape, path in zip(tapes, _draw(plan, fp32, draw), strict=True):
        score = _replay(tape, path)
        if score is None:
            return None
        total += score
    return total / len(tapes)


def joint_null(members: Sequence[Member], fingerprint: str) -> NullInputs:
    """Compute the joint x1 null from ordered IS results and fresh paired minutes.

    Return exact parse_null_v2 inputs. Raise ValueError for invalid portfolio
    data, quote streams or a fingerprint other than 64 lowercase hex digits.
    """
    if not isinstance(fingerprint, str) or not _FINGERPRINT.fullmatch(fingerprint):
        raise ValueError(f"invalid fingerprint {fingerprint!r}")
    _validate(members)
    observed = _scenario(members, "x1").score
    config = null_config_v2()
    if observed is None:
        return NullInputs(
            "inconclusive", "observed_inconclusive", "1", None, None, config
        )
    plan = _plan(tuple(m.records for m in members))
    orbit = _orbit(plan)
    if orbit < cast(int, config["min_orbit"]):
        return NullInputs("ok", "small_orbit", "1", None, orbit, config)
    tapes = _tapes(members)
    fp32 = bytes.fromhex(fingerprint)
    b = 0
    for draw in range(cast(int, config["draws"])):
        score = _draw_score(tapes, plan, fp32, draw)
        if score is None:
            return NullInputs("ok", "null_invalid", "1", None, orbit, config)
        b += score >= observed
    return NullInputs("ok", None, str(completed_probability(b)), b, orbit, config)
