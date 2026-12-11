"""Exact observed scores, x1 block-null inference and family promotion."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from fractions import Fraction
from hashlib import sha256
from itertools import pairwise
from math import factorial, prod
from typing import Literal

from engine.multiple_testing import HolmAdjustment, exact_holm
from engine.screening import FEED_MINUTE_OPENS_MS, HOLDOUT_START_MS
from engine.screening.accounting import (
    Inconclusive,
    ScreeningResult,
    _Book,
    _mark_issue,
    _swap_amount,
)
from engine.screening.clock import session_bin, session_key
from engine.screening.data import Instrument, M1Pair, SwapSpec
from engine.screening.execution import (
    THIRDS_PER_UNIT,
    Decision,
    Fill,
    Mark,
    Split,
    _is_weekday_et17,
    execution_intervals,
)
from engine.screening.ledger import family_manifest
from engine.screening.rules import (
    Rule,
    RuleCalendar,
    RuleRecord,
    _endpoint_keys,
    rule_instruments,
)

_MIN_INTERVALS = 252
_MIN_ASSIGNMENTS = 780
_DRAW_COUNT = 999
_HASH_SPACE = 2**256
_SEED_DOMAIN = b"EdgeProof/B-99-1/null/v1\x00"
_FINGERPRINT = re.compile(r"[0-9a-f]{64}")
_FAMILY_ALPHA = Fraction(1, 20)
_MONTHS_PER_QUARTER = 3

type ScoreReason = Literal[
    "upstream_inconclusive", "no_mark", "short_sample", "no_fill"
]
type NullReason = Literal["observed_inconclusive", "null_invalid", "small_orbit"]
type _ScorePoint = tuple[Mark | None, Fraction | None]
type _Mask = tuple[int, ...]
type _TargetTuple = tuple[int | None, ...]


@dataclass(frozen=True, slots=True)
class ScoreWindow:
    """Scoring starts after start_ms and ends at end_ms, both UTC epoch ms."""

    start_ms: int
    end_ms: int
    split: Split = field(init=False)

    def __post_init__(self) -> None:
        """Build the accounting split or raise ValueError for invalid ET17 bounds."""
        if (
            type(self.start_ms) is not int
            or not FEED_MINUTE_OPENS_MS.start
            < self.start_ms
            <= FEED_MINUTE_OPENS_MS.stop
            or not _is_weekday_et17(self.start_ms)
        ):
            raise ValueError(f"invalid score start {self.start_ms!r}")
        key = session_key(self.start_ms - 1)
        previous = key - timedelta(days=3 if key.weekday() == 0 else 1)
        split = Split(session_bin(previous).close_ms, self.end_ms)
        if split.end_ms != HOLDOUT_START_MS:
            raise ValueError(f"score end {split.end_ms} must be the holdout start")
        if self.start_ms > split.end_ms:
            raise ValueError(
                f"score start {self.start_ms} is after split end {split.end_ms}"
            )
        object.__setattr__(self, "split", split)


def score_window(rule: Rule, calendar: RuleCalendar, end_ms: int) -> ScoreWindow:
    """Find the first lookback-ready month-end on the calendar for the IS score.

    Supply the holdout cutoff in UTC epoch ms. Raise ValueError for an inactive
    slot, an invalid cutoff, or a calendar without a lookback-ready month-end.
    """
    if not isinstance(rule, Rule) or not isinstance(calendar, RuleCalendar):
        raise ValueError(f"invalid rule or calendar: {rule!r}, {calendar!r}")
    if not isinstance(
        calendar.instrument, Instrument
    ) or calendar.instrument not in rule_instruments(rule):
        raise ValueError(f"inactive rule slot {rule}.{calendar.instrument}")
    month_ends = tuple(session for session in calendar.sessions if session.is_month_end)
    for index, session in enumerate(month_ends):
        keys = _endpoint_keys(rule, calendar.sessions, month_ends, index)
        if None not in keys:
            return ScoreWindow(session.interval.close_ms, end_ms)
    raise ValueError(f"no lookback-ready month-end for {rule}.{calendar.instrument}")


@dataclass(frozen=True, slots=True)
class ScenarioScore:
    """An exact mean return per interval or one inconclusive reason."""

    score: Fraction | None
    reason: ScoreReason | None = None

    def __post_init__(self) -> None:
        """Raise ValueError for inexact scores or inconsistent score and reason."""
        if self.score is not None:
            if not isinstance(self.score, Fraction) or self.reason is not None:
                raise ValueError(
                    f"invalid score or reason: {self.score!r}, {self.reason!r}"
                )
        elif self.reason not in (
            "upstream_inconclusive",
            "no_mark",
            "short_sample",
            "no_fill",
        ):
            raise ValueError(f"invalid inconclusive reason: {self.reason!r}")

    @property
    def status(self) -> Literal["ok", "inconclusive"]:
        """Return whether the exact score is available."""
        return "ok" if self.score is not None else "inconclusive"

    @property
    def display(self) -> str | None:
        """Format the exact score once, to six decimals with half-even rounding."""
        return format(self.score, ".6f") if self.score is not None else None


@dataclass(frozen=True, slots=True)
class ObservedScores:
    """Separate exact scores for the x1 and x2 accounting scenarios."""

    x1: ScenarioScore
    x2: ScenarioScore

    def __post_init__(self) -> None:
        """Raise ValueError unless both scenario scores are present."""
        if not isinstance(self.x1, ScenarioScore) or not isinstance(
            self.x2, ScenarioScore
        ):
            raise ValueError(f"invalid scenario scores: {self.x1!r}, {self.x2!r}")


def _score(
    points: Sequence[_ScorePoint], upstream_ok: bool, fill_floor_met: bool
) -> ScenarioScore:
    if not upstream_ok:
        return ScenarioScore(None, "upstream_inconclusive")
    if any(mark is None for mark, _ in points[:-1]):
        return ScenarioScore(None, "no_mark")
    count = len(points) - 1
    if count < _MIN_INTERVALS:
        return ScenarioScore(None, "short_sample")
    if not fill_floor_met:
        return ScenarioScore(None, "no_fill")
    total = Fraction(0)
    for (mark, previous_nav), (_, nav) in pairwise(points):
        assert mark is not None and previous_nav is not None and nav is not None
        total += (nav - previous_nav) / mark.price
    return ScenarioScore(total / count)


def _checked_point(mark: Mark | None, nav: Fraction | None) -> _ScorePoint:
    if mark is not None and (
        not isinstance(mark, Mark)
        or not isinstance(mark.price, Fraction)
        or mark.price <= 0
    ):
        raise ValueError(f"invalid checkpoint mark {mark!r}")
    if nav is not None and not isinstance(nav, Fraction):
        raise ValueError(f"invalid checkpoint NAV {nav!r}")
    return mark, nav


def score_observed(window: ScoreWindow, result: ScreeningResult) -> ObservedScores:
    """Score account_screening output for window.split and require a fill.

    Each NAV is in the native profit currency. Raise ValueError for incorrect
    input types, inexact marks or NAVs, or mismatched checkpoint bounds.
    """
    if not isinstance(window, ScoreWindow) or not isinstance(result, ScreeningResult):
        raise ValueError(
            f"invalid score window or accounting result: {window!r}, {result!r}"
        )
    checkpoints = result.checkpoints
    if (
        not checkpoints
        or checkpoints[0].timestamp_ms != window.start_ms
        or checkpoints[-1].timestamp_ms != window.split.end_ms
    ):
        raise ValueError(f"accounting checkpoints do not cover score window {window!r}")
    return ObservedScores(
        _score(
            [_checked_point(point.mark, point.x1.nav) for point in checkpoints],
            result.x1.status == "ok" and result.x1.final_cash is not None,
            bool(result.fills),
        ),
        _score(
            [_checked_point(point.mark, point.x2.nav) for point in checkpoints],
            result.x2.status == "ok" and result.x2.final_cash is not None,
            bool(result.fills),
        ),
    )


@dataclass(frozen=True, slots=True)
class _ReplayRow:
    opportunity: Fill | None
    mark: Mark | None
    held_issue: Inconclusive | None
    long_swap: Fraction
    short_swap: Fraction


@dataclass(frozen=True, slots=True)
class ReplayTape:
    """One accounting split's fixed x1 observations, reusable across target paths."""

    window: ScoreWindow
    _rows: tuple[_ReplayRow, ...]
    _decision_times: frozenset[int]


def _checked_items[T](items: Iterable[T], cls: type[T], name: str) -> Iterator[T]:
    if not isinstance(items, Iterable):
        raise ValueError(f"{name} must be iterable: {items!r}")
    for item in items:
        if not isinstance(item, cls):
            raise ValueError(f"invalid {name} item: {item!r}")
        yield item


def build_replay_tape(
    window: ScoreWindow,
    swap: SwapSpec,
    decision_times: Iterable[int],
    minutes: Iterable[M1Pair],
) -> ReplayTape:
    """Consume the paired quote stream once, recording both sides of each opportunity.

    Decision times are strictly increasing ET17 labels in UTC epoch ms, from
    the accounting split start through its end. Raise ValueError for invalid
    input types, quotes, timestamps or decision order.
    """
    if not isinstance(window, ScoreWindow) or not isinstance(swap, SwapSpec):
        raise ValueError(f"invalid score window or swap: {window!r}, {swap!r}")
    if not isinstance(swap.instrument, Instrument):
        raise ValueError(f"invalid swap instrument {swap.instrument!r}")
    times = tuple(_checked_items(decision_times, int, "decision times"))
    probe_target = THIRDS_PER_UNIT
    probes = (Decision(time_ms, probe_target) for time_ms in times)
    quotes = _checked_items(minutes, M1Pair, "paired minutes")
    rows = []
    mark = None
    for interval in execution_intervals(window.split, swap.instrument, probes, quotes):
        # Execution requests the next live probe after yielding this interval.
        # Flip only on a fill so the next probe always has a nonzero delta.
        opportunity = interval.event if isinstance(interval.event, Fill) else None
        if opportunity is not None:
            probe_target = -probe_target
        mark = interval.mark or mark
        rows.append(
            _ReplayRow(
                opportunity,
                mark,
                _mark_issue(replace(interval, holding_thirds=THIRDS_PER_UNIT), mark),
                _swap_amount(swap, Fraction(1), interval.weekday),
                _swap_amount(swap, Fraction(-1), interval.weekday),
            )
        )
    return ReplayTape(window, tuple(rows), frozenset(times))


def _replay_targets(tape: ReplayTape, decisions: Iterable[Decision]) -> dict[int, int]:
    targets = {}
    previous = tape.window.split.start_ms - 1
    for decision in _checked_items(decisions, Decision, "decisions"):
        time_ms = decision.timestamp_ms
        if (
            type(time_ms) is not int
            or previous >= time_ms
            or time_ms not in tape._decision_times
        ):
            raise ValueError(f"invalid, unordered or untaped decision time {time_ms!r}")
        targets[time_ms] = decision.target_thirds
        previous = time_ms
    return targets


def _replay_point(
    row: _ReplayRow, book: _Book, holding: int, targets: Mapping[int, int]
) -> tuple[int, _ScorePoint]:
    if (event := row.opportunity) is not None:
        target = targets.get(event.decision_ms, holding)
        delta = target - holding
        if delta:
            price = event.ask if delta > 0 else event.bid
            book.fill(Fraction(delta, THIRDS_PER_UNIT), price, event.timestamp_ms)
            holding = target
    units = Fraction(holding, THIRDS_PER_UNIT)
    rate = row.long_swap if holding > 0 else row.short_swap
    nav = book.value(rate * abs(units), units, row.mark).nav
    if holding and row.held_issue is not None:
        book.issues.append(row.held_issue)
    return holding, (row.mark, nav)


def replay_x1(tape: ReplayTape, decisions: Iterable[Decision]) -> ScenarioScore:
    """Replay a path in O(checkpoints) and score x1 without an observed fill floor.

    A decision may be supplied only at a taped time, strictly increasing in
    UTC epoch ms. Leave a time absent to hold. Invalid inputs raise ValueError.
    """
    if not isinstance(tape, ReplayTape):
        raise ValueError(f"invalid replay tape {tape!r}")
    targets = _replay_targets(tape, decisions)
    book = _Book()
    holding = 0
    points = []
    for row in tape._rows:
        holding, point = _replay_point(row, book, holding, targets)
        points.append(point)
    return _score(points, not book.issues, True)


@dataclass(frozen=True, slots=True)
class _Block:
    times: tuple[int, ...]
    targets: _TargetTuple


type _Strata = tuple[tuple[_Block, ...], ...]


@dataclass(frozen=True, slots=True)
class _NullPlan:
    fixed: tuple[Decision, ...]
    strata: _Strata


def _records_in_window(
    window: ScoreWindow, records: Iterable[RuleRecord]
) -> Iterator[RuleRecord]:
    previous_month = (0, 0)
    slot = None
    for record in _checked_items(records, RuleRecord, "month-end records"):
        key = record.month_end_key
        if (
            type(key) is not date
            or type(record.timestamp_ms) is not int
            or record.timestamp_ms != session_bin(key).close_ms
            or type(record.slot_id) is not str
            or (slot is not None and record.slot_id != slot)
        ):
            raise ValueError(f"invalid month-end record {record!r}")
        month = (key.year, key.month)
        if month <= previous_month:
            raise ValueError(f"invalid or unordered candidate month {month!r}")
        previous_month, slot = month, record.slot_id

        _check_record_target(record)
        if window.start_ms <= record.timestamp_ms <= window.split.end_ms:
            yield record


def _check_record_target(record: RuleRecord) -> None:
    if record.status == "decided":
        if type(record.target_thirds) is not int:
            raise ValueError(f"invalid decided target {record.target_thirds!r}")
        Decision(record.timestamp_ms, record.target_thirds)
    elif record.status not in ("skipped_month_end", "undefined_lookback") or (
        record.target_thirds is not None
    ):
        raise ValueError(f"invalid non-decided record {record!r}")


def _block_decisions(
    times: tuple[int, ...], targets: _TargetTuple
) -> Iterator[Decision]:
    for time_ms, target in zip(times, targets, strict=True):
        if target is not None:
            yield Decision(time_ms, target)


def _null_plan(window: ScoreWindow, records: Iterable[RuleRecord]) -> _NullPlan:
    quarters = defaultdict[tuple[int, int], list[RuleRecord]](list)
    fixed = []
    for record in _records_in_window(window, records):
        key = record.month_end_key
        quarter = (key.month - 1) // _MONTHS_PER_QUARTER + 1
        if record.timestamp_ms < window.split.end_ms:
            quarters[key.year, quarter].append(record)
        elif record.target_thirds is not None:
            fixed.append(Decision(record.timestamp_ms, record.target_thirds))

    strata = defaultdict[tuple[int, _Mask], list[_Block]](list)
    for (_, quarter), months in quarters.items():
        times = tuple(record.timestamp_ms for record in months)
        targets = tuple(record.target_thirds for record in months)
        if len(months) == _MONTHS_PER_QUARTER:
            mask = tuple(int(target is not None) for target in targets)
            strata[quarter, mask].append(_Block(times, targets))
        else:
            fixed.extend(_block_decisions(times, targets))
    return _NullPlan(tuple(fixed), tuple(tuple(strata[key]) for key in sorted(strata)))


def _stratum_assignments(blocks: Sequence[_Block]) -> int:
    multiplicities = Counter(block.targets for block in blocks)
    return factorial(len(blocks)) // prod(
        factorial(count) for count in multiplicities.values()
    )


def _assignment_count(strata: _Strata) -> int:
    return prod(_stratum_assignments(blocks) for blocks in strata)


def _check_plan_times(tape: ReplayTape, plan: _NullPlan) -> None:
    times = {decision.timestamp_ms for decision in plan.fixed}
    for blocks in plan.strata:
        for block in blocks:
            times.update(
                time_ms
                for time_ms, target in zip(block.times, block.targets, strict=True)
                if target is not None
            )
    if missing := times - tape._decision_times:
        raise ValueError(f"untaped candidate decision times {sorted(missing)!r}")


@dataclass(slots=True)
class _DrawRandom:
    prefix: bytes
    counter: int = 0

    def index(self, size: int) -> int:
        limit = (_HASH_SPACE // size) * size
        while True:
            digest = sha256(self.prefix + self.counter.to_bytes(8, "big")).digest()
            self.counter += 1
            number = int.from_bytes(digest, "big")
            if number < limit:
                return number % size


def _draw_decisions(plan: _NullPlan, fp32: bytes, draw: int) -> tuple[Decision, ...]:
    random = _DrawRandom(_SEED_DOMAIN + fp32 + draw.to_bytes(4, "big"))
    decisions = list(plan.fixed)
    for blocks in plan.strata:
        shuffled = list(blocks)
        for index in range(len(shuffled) - 1, 0, -1):
            other = random.index(index + 1)
            shuffled[index], shuffled[other] = shuffled[other], shuffled[index]
        for destination, source in zip(blocks, shuffled, strict=True):
            decisions.extend(_block_decisions(destination.times, source.targets))
    return tuple(sorted(decisions, key=lambda decision: decision.timestamp_ms))


@dataclass(frozen=True, slots=True)
class BlockNullResult:
    """Exact x1 p, orbit size when computed, and exceedances on a completed test."""

    p: Fraction
    reason: NullReason | None
    assignments: int | None
    exceedances: int | None = None


def block_null(
    tape: ReplayTape,
    records: Iterable[RuleRecord],
    observed: ScenarioScore,
    fingerprint: str,
) -> BlockNullResult:
    """Test the observed x1 score with the fixed 999-draw quarter-block null.

    Supply the candidate records for the same trial as the tape and observed
    score, and a 64-character lowercase hex fingerprint. Invalid inputs raise
    ValueError. An inconclusive observation or draw yields p = 1 with a reason.
    """
    if not isinstance(fingerprint, str) or _FINGERPRINT.fullmatch(fingerprint) is None:
        raise ValueError(f"invalid fingerprint {fingerprint!r}")
    if not isinstance(tape, ReplayTape) or not isinstance(observed, ScenarioScore):
        raise ValueError(f"invalid tape or observed score: {tape!r}, {observed!r}")
    plan = _null_plan(tape.window, records)
    _check_plan_times(tape, plan)
    if observed.score is None:
        return BlockNullResult(Fraction(1), "observed_inconclusive", None)
    assignments = _assignment_count(plan.strata)
    if assignments < _MIN_ASSIGNMENTS:
        return BlockNullResult(Fraction(1), "small_orbit", assignments)
    fp32 = bytes.fromhex(fingerprint)
    exceedances = 0
    for draw in range(_DRAW_COUNT):
        null_score = replay_x1(tape, _draw_decisions(plan, fp32, draw)).score
        if null_score is None:
            return BlockNullResult(Fraction(1), "null_invalid", assignments)
        exceedances += null_score >= observed.score
    return BlockNullResult(
        Fraction(1 + exceedances, 1 + _DRAW_COUNT), None, assignments, exceedances
    )


def family_holm(p_values: Mapping[str, Fraction]) -> dict[str, HolmAdjustment]:
    """Adjust the 39 slots in declaration order, with absent p-values set to 1.

    Reject at adjusted p <= 1/20. Raise ValueError for unknown slot IDs or
    supplied p-values that are not Fractions in [0, 1].
    """
    if not isinstance(p_values, Mapping):
        raise ValueError(f"family p-values must be a mapping: {p_values!r}")
    declared = family_manifest()["slots"]
    assert isinstance(declared, list)
    slots = tuple(slot["slot_id"] for slot in declared)
    unknown = p_values.keys() - set(slots)
    if unknown:
        raise ValueError(f"unknown screening slot IDs {unknown!r}")
    adjusted = exact_holm(
        [p_values.get(slot, Fraction(1)) for slot in slots], _FAMILY_ALPHA
    )
    return dict(zip(slots, adjusted, strict=True))


def promote(scores: ObservedScores, holm: HolmAdjustment) -> bool:
    """Promote a conclusive x1 rejection with a strictly positive x2 score.

    Supply the observed scores and the same slot's family Holm result. Raise
    ValueError for incorrect input types.
    """
    if not isinstance(scores, ObservedScores) or not isinstance(holm, HolmAdjustment):
        raise ValueError(
            f"invalid observed scores or Holm result: {scores!r}, {holm!r}"
        )
    return (
        scores.x1.score is not None
        and holm.reject
        and scores.x2.score is not None
        and scores.x2.score > 0
    )
