"""Score and infer screening trials from synthetic rule calendars and quotes."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from fractions import Fraction
from itertools import repeat
from random import Random
from typing import cast
from unittest.mock import Mock, call

import pytest
from engine.multiple_testing import HolmAdjustment
from engine.screening import HOLDOUT_START_MS, MINUTE_MS, inference
from engine.screening.accounting import ScreeningResult, account_screening
from engine.screening.clock import session_bin, session_calendar
from engine.screening.data import (
    OHLC,
    Instrument,
    M1Pair,
    M1Row,
    SwapMode,
    SwapSpec,
    pair_minutes,
)
from engine.screening.execution import Decision
from engine.screening.inference import (
    BlockNullResult,
    ObservedScores,
    ReplayTape,
    ScenarioScore,
    ScoreWindow,
    block_null,
    build_replay_tape,
    family_holm,
    promote,
    replay_x1,
    score_observed,
    score_window,
)
from engine.screening.rules import Rule, RuleCalendar, RuleRecord, permitted_first_key

_DAY = timedelta(days=1)
_END_KEY = date(2021, 12, 31)
_SCALE = 100_000
_SEED = 845_291
_FINGERPRINT = bytes(range(32)).hex()
_FIXED_PATHS = ("long", "short", "flat", "alternate")
_RANDOM_PATHS = tuple(range(200))


def _close(key: date) -> int:
    return session_bin(key).close_ms


def _keys(count: int) -> tuple[date, ...]:
    keys = [_END_KEY]
    key = _END_KEY
    while len(keys) <= count:
        key -= _DAY
        if key.weekday() < 5:
            keys.append(key)
    return tuple(reversed(keys))


def _pair(
    label: int, bid: int, ask: int, close: tuple[int, int] | None = None
) -> M1Pair:
    bid_close, ask_close = (bid, ask) if close is None else close
    bid_bar = OHLC(bid, max(bid, bid_close), min(bid, bid_close), bid_close)
    ask_bar = OHLC(ask, max(ask, ask_close), min(ask, ask_close), ask_close)
    return next(
        pair_minutes(
            (M1Row(label, bid_bar, Fraction(0)),), (M1Row(label, ask_bar, Fraction(0)),)
        )
    )


def _swap(instrument: Instrument = Instrument.EURUSD) -> SwapSpec:
    return SwapSpec(
        instrument,
        "USD",
        SwapMode.POINTS,
        Fraction(0),
        Fraction(0),
        Fraction(1, 100),
        Fraction(100_000),
        (1, 1, 3, 1, 1),
    )


@pytest.fixture(scope="module")
def anchored_calendar() -> RuleCalendar:
    instrument = Instrument.XAUUSD
    last_key = date(2007, 12, 31)
    sessions = session_calendar(instrument, permitted_first_key(instrument), last_key)
    return RuleCalendar(instrument, last_key, sessions)


@pytest.mark.parametrize(
    ("rule", "expected_key"),
    [
        (Rule.R1, date(2006, 12, 29)),
        (Rule.R2, date(2006, 12, 29)),
        (Rule.R3, date(2006, 10, 31)),
    ],
)
def test_window_uses_lookback_ordinals_without_bars(
    anchored_calendar: RuleCalendar, rule: Rule, expected_key: date
) -> None:
    window = score_window(rule, anchored_calendar, HOLDOUT_START_MS)
    assert window.start_ms == _close(expected_key)
    assert window.split.start_ms == _close(expected_key - _DAY)
    assert window.split.end_ms == HOLDOUT_START_MS


def test_window_rejects_invalid_domains(anchored_calendar: RuleCalendar) -> None:
    with pytest.raises(ValueError, match="invalid rule"):
        score_window(cast(Rule, "R1"), anchored_calendar, HOLDOUT_START_MS)
    with pytest.raises(ValueError, match="invalid split"):
        score_window(Rule.R1, anchored_calendar, True)
    with pytest.raises(ValueError, match="invalid score start"):
        ScoreWindow(True, HOLDOUT_START_MS)
    with pytest.raises(ValueError, match="invalid score start"):
        ScoreWindow(_close(date(2021, 1, 2)), HOLDOUT_START_MS)
    with pytest.raises(ValueError, match="holdout start"):
        score_window(Rule.R1, anchored_calendar, _close(date(2022, 1, 3)))


def test_monday_score_start_uses_previous_friday_across_dst() -> None:
    window = ScoreWindow(_close(date(2021, 11, 8)), HOLDOUT_START_MS)
    assert window.split.start_ms == _close(date(2021, 11, 5))


@pytest.mark.parametrize("intervals", [251, 252])
def test_score_boundary_with_stale_marks_and_flat_tail(intervals: int) -> None:
    first, second, third, *_ = _keys(intervals)
    start = _close(first)
    window = ScoreWindow(start, HOLDOUT_START_MS)
    quotes = (
        _pair(start - MINUTE_MS, 9 * _SCALE, 11 * _SCALE),
        _pair(start, 9 * _SCALE, 11 * _SCALE),
        _pair(_close(third) - MINUTE_MS, 11 * _SCALE, 13 * _SCALE),
    )
    decisions = (Decision(start, 3), Decision(_close(second), 0))
    result = account_screening(window.split, _swap(), decisions, quotes)

    assert result.checkpoints[2].timestamp_ms == _close(third)
    assert result.checkpoints[-1].stale
    scores = score_observed(window, result)
    if intervals == 251:
        assert scores == ObservedScores(
            ScenarioScore(None, "short_sample"), ScenarioScore(None, "short_sample")
        )
    else:
        # Buy at 11 or 12; sell at 11 or 10. Mid at both return denominators is 10.
        assert scores.x1 == ScenarioScore(Fraction(0))
        assert scores.x2 == ScenarioScore(Fraction(-1, 1260))
        assert scores.x2.display == "-0.000794"


def test_score_reason_no_mark_when_flat_before_first_quote() -> None:
    first, *_ = _keys(252)
    start = _close(first)
    window = ScoreWindow(start, HOLDOUT_START_MS)
    result = account_screening(
        window.split, _swap(), (), (_pair(start, _SCALE, _SCALE),)
    )
    assert result.x1.status == "ok"
    assert score_observed(window, result).x1 == ScenarioScore(None, "no_mark")


def test_score_reason_upstream_for_unavailable_x2_only() -> None:
    first, *_ = _keys(252)
    start = _close(first)
    window = ScoreWindow(start, HOLDOUT_START_MS)
    quotes = (
        _pair(start - MINUTE_MS, _SCALE, 4 * _SCALE),
        _pair(start, _SCALE, 4 * _SCALE),
        _pair(HOLDOUT_START_MS - MINUTE_MS, _SCALE, _SCALE),
    )
    result = account_screening(window.split, _swap(), (Decision(start, -3),), quotes)
    scores = score_observed(window, result)
    assert scores.x1.status == "ok"
    assert scores.x2 == ScenarioScore(None, "upstream_inconclusive")


@pytest.mark.parametrize(
    ("value", "display"),
    [
        (Fraction(2_469_133, 2_000_000), "1.234566"),
        (Fraction(2_469_135, 2_000_000), "1.234568"),
        (Fraction(-2_469_133, 2_000_000), "-1.234566"),
    ],
)
def test_score_display_rounds_exact_half_to_even(value: Fraction, display: str) -> None:
    score = ScenarioScore(value)
    assert score.score == value
    assert score.display == display


@dataclass(frozen=True)
class _ReplayFixture:
    window: ScoreWindow
    swap: SwapSpec
    times: tuple[int, ...]
    quotes: tuple[M1Pair, ...]
    tape: ReplayTape


def _make_replay_fixture(kind: str) -> _ReplayFixture:
    keys = _keys(252)
    checkpoints = tuple(map(_close, keys))
    start, *_, end = checkpoints
    window = ScoreWindow(start, end)
    swap = _swap()
    if kind == "sparse":
        swap = replace(swap, swap_long=Fraction(-2), swap_short=Fraction(3))
    elif kind == "missing_terminal":
        swap = replace(
            swap,
            instrument=Instrument.DEUIDXEUR,
            mode=SwapMode.CURRENCY_SYMBOL,
            contract_size=Fraction(2),
            swap_long=Fraction(1, 5),
            swap_short=Fraction(-1, 3),
            weekday_ratios=(1, 1, 1, 1, 3),
        )
    offset = 6 * 60 * MINUTE_MS if kind == "missing_terminal" else MINUTE_MS
    quotes = []
    for index, time_ms in enumerate(checkpoints):
        if kind == "sparse" and index % 14 == 1:
            continue
        if kind == "missing_terminal" and time_ms == end:
            continue
        bid = 10_000 + (index % 13) * 2
        close = (bid + 3, bid + 1) if kind == "sparse" and index % 11 == 3 else None
        quotes.append(_pair(time_ms - offset, bid, bid + index % 3, close))
    times = checkpoints[:-1:7] + (end,)
    tape = build_replay_tape(window, swap, times, iter(quotes))
    return _ReplayFixture(window, swap, times, tuple(quotes), tape)


@pytest.fixture(params=["fresh", "sparse", "missing_terminal"], scope="module")
def replay_fixture(request: pytest.FixtureRequest) -> _ReplayFixture:
    assert isinstance(request.param, str)
    return _make_replay_fixture(request.param)


def _path(kind: str | int, times: tuple[int, ...]) -> tuple[Decision, ...]:
    if isinstance(kind, int):
        rng = Random(_SEED + kind)
        return tuple(Decision(t, rng.randint(-3, 3)) for t in times if rng.randrange(4))
    targets: Iterable[int]
    if kind == "alternate":
        targets = (3 if index % 2 == 0 else -3 for index in range(len(times)))
    else:
        targets = repeat({"long": 3, "short": -3, "flat": 0}[kind], len(times))
    return tuple(Decision(t, target) for t, target in zip(times, targets, strict=True))


@pytest.mark.parametrize(
    "path",
    [*_FIXED_PATHS, *_RANDOM_PATHS],
    ids=lambda path: f"seed-{path:03}" if isinstance(path, int) else path,
)
def test_fast_replay_matches_accounting(
    replay_fixture: _ReplayFixture, path: str | int
) -> None:
    f = replay_fixture
    decisions = _path(path, f.times)
    reference = account_screening(f.window.split, f.swap, decisions, iter(f.quotes))
    expected = score_observed(f.window, reference).x1
    if expected.reason == "no_fill":
        # A fill-free book stays flat with NAV zero. Null scores allow this path.
        assert reference.x1.status == "ok"
        expected = ScenarioScore(Fraction(0))
    actual = replay_x1(f.tape, decisions)
    assert (actual.score, actual.status, actual.reason) == (
        expected.score,
        expected.status,
        expected.reason,
    )


def _month_ends(
    year: int,
    quarter: int,
    targets: tuple[int | None, ...],
) -> tuple[RuleRecord, ...]:
    result = []
    for month, target in zip(
        range(3 * quarter - 2, 3 * quarter + 1), targets, strict=True
    ):
        key = date(year + (month == 12), month % 12 + 1, 1) - _DAY
        while key.weekday() >= 5:
            key -= _DAY
        result.append(
            RuleRecord(
                "R2.eurusd",
                key,
                _close(key),
                "skipped_month_end" if target is None else "decided",
                (),
                (),
                target,
            )
        )
    return tuple(result)


_VECTORS = {
    0: ((0, 1), (1, 0), (1, 3, 0, 2), (0, 1, 2), (0,)),
    1: ((1, 0), (0, 1), (0, 2, 1, 3), (1, 2, 0), (0,)),
    2: ((0, 1), (0, 1), (2, 0, 1, 3), (2, 1, 0), (0,)),
    3: ((1, 0), (0, 1), (0, 1, 3, 2), (1, 2, 0), (0,)),
    4: ((0, 1), (0, 1), (0, 3, 1, 2), (1, 2, 0), (0,)),
    998: ((1, 0), (1, 0), (2, 0, 3, 1), (1, 0, 2), (0,)),
}


def _destination_decisions(
    blocks: tuple[tuple[RuleRecord, ...], ...], order: tuple[int, ...]
) -> list[Decision]:
    return [
        Decision(slot.timestamp_ms, source.target_thirds)
        for destination, source_index in zip(blocks, order, strict=True)
        for slot, source in zip(destination, blocks[source_index], strict=True)
        if source.target_thirds is not None
    ]


def _vector_strata() -> tuple[tuple[tuple[RuleRecord, ...], ...], ...]:
    return (
        (_month_ends(2018, 1, (None, -3, 2)), _month_ends(2020, 1, (None, 3, -2))),
        (_month_ends(2019, 1, (-3, None, 1)), _month_ends(2021, 1, (1, None, -2))),
        tuple(_month_ends(2017 + i, 2, (i, 0, -i)) for i in range(4)),
        tuple(_month_ends(2017 + i, 3, (None, i, None)) for i in range(3)),
        (_month_ends(2017, 4, (0, -3, 3)),),
    )


def test_block_vectors_match_strata_masks_fixed_edges_and_destination_times() -> None:
    window = ScoreWindow(_close(date(2017, 2, 28)), HOLDOUT_START_MS)
    strata = _vector_strata()
    pre_start, *fixed_start = _month_ends(2017, 1, (3, -1, 1))
    fixed_end = _month_ends(2021, 4, (3, None, -3))
    records = sorted(
        [
            pre_start,
            *fixed_start,
            *fixed_end,
            *(r for s in strata for b in s for r in b),
        ],
        key=lambda record: record.timestamp_ms,
    )
    plan = inference._null_plan(window, records)
    assert inference._assignment_count(plan.strata) == 2 * 2 * 24 * 6
    for draw, orders in _VECTORS.items():
        decisions = inference._draw_decisions(plan, bytes.fromhex(_FINGERPRINT), draw)
        expected = [
            Decision(r.timestamp_ms, r.target_thirds)
            for r in [*fixed_start, *fixed_end]
            if r.target_thirds is not None
        ]
        for blocks, order in zip(strata, orders, strict=True):
            expected.extend(_destination_decisions(blocks, order))
        assert decisions == tuple(sorted(expected, key=lambda d: d.timestamp_ms))


def test_same_quarter_partial_edges_keep_observed_targets_in_all_draws() -> None:
    before_start, *leading = _month_ends(2017, 4, (0, 2, -1))
    *trailing, at_split_end = _month_ends(2021, 4, (-2, 1, 3))
    window = ScoreWindow(leading[0].timestamp_ms, at_split_end.timestamp_ms)
    full_blocks = (
        *_month_ends(2018, 4, (1, 0, -1)),
        *_month_ends(2019, 4, (0, -1, 1)),
        *_month_ends(2020, 4, (-1, 1, 0)),
    )
    records = (before_start, *leading, *full_blocks, *trailing, at_split_end)
    plan = inference._null_plan(window, records)

    assert inference._assignment_count(plan.strata) == 6  # Three distinct full Q4s.
    fixed_targets = {
        record.timestamp_ms: record.target_thirds
        for record in (*leading, *trailing, at_split_end)
    }
    fingerprint = bytes.fromhex(_FINGERPRINT)
    for draw in range(999):
        decisions = inference._draw_decisions(plan, fingerprint, draw)
        assert {
            decision.timestamp_ms: decision.target_thirds
            for decision in decisions
            if decision.timestamp_ms in fixed_targets
        } == fixed_targets, f"draw {draw}"


def test_draw_random_rejects_digest_at_limit_and_advances_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # For n = 3 the all-ones SHA-256 digest is exactly the rejection limit.
    rejected = b"\xff" * 32
    accepted = (7).to_bytes(32, "big")
    sha256 = Mock(
        side_effect=[Mock(digest=lambda: rejected), Mock(digest=lambda: accepted)]
    )
    monkeypatch.setattr(inference, "sha256", sha256)
    prefix = b"EdgeProof/B-99-1/null/v1\x00" + bytes.fromhex(_FINGERPRINT) + bytes(4)
    random = inference._DrawRandom(prefix)

    assert random.index(3) == 1
    assert sha256.call_args_list == [
        call(prefix + (0).to_bytes(8, "big")),
        call(prefix + (1).to_bytes(8, "big")),
    ]
    assert random.counter == 2


@pytest.mark.parametrize(
    ("sizes", "expected"), [((19, 41), 779), ((13, 12, 5), 780), ((), 1)]
)
def test_orbit_counts_repeated_target_tuples(
    sizes: tuple[int, ...], expected: int
) -> None:
    strata = tuple(
        (inference._Block((1, 2, 3), (0, None, 2)),)
        + (inference._Block((1, 2, 3), (2, None, 0)),) * (size - 1)
        for size in sizes
    )
    assert inference._assignment_count(strata) == expected


@pytest.fixture
def null_inputs() -> tuple[ReplayTape, ScenarioScore]:
    first, *_ = _keys(252)
    window = ScoreWindow(_close(first), HOLDOUT_START_MS)
    start = window.start_ms
    quotes = tuple(
        _pair(t, _SCALE, _SCALE)
        for t in (
            start - MINUTE_MS,
            start,
            HOLDOUT_START_MS - MINUTE_MS,
        )
    )
    swap = _swap()
    decisions = (Decision(start, 3),)
    observed = score_observed(
        window, account_screening(window.split, swap, decisions, quotes)
    ).x1
    return build_replay_tape(window, swap, (), quotes), observed


@pytest.mark.parametrize("assignments", [779, 780])
def test_null_orbit_gate_and_equal_scores(
    null_inputs: tuple[ReplayTape, ScenarioScore],
    monkeypatch: pytest.MonkeyPatch,
    assignments: int,
) -> None:
    tape, observed = null_inputs
    calls = 0

    def replay(trial: ReplayTape, decisions: Sequence[Decision]) -> ScenarioScore:
        nonlocal calls
        assert trial is tape
        calls += 1
        if calls == 1:
            return ScenarioScore(Fraction(-1))
        return replay_x1(trial, decisions)

    monkeypatch.setattr(inference, "_assignment_count", lambda _: assignments)
    monkeypatch.setattr(inference, "replay_x1", replay)
    result = block_null(tape, (), observed, _FINGERPRINT)
    if assignments == 779:
        assert result == BlockNullResult(Fraction(1), "small_orbit", 779)
        assert calls == 0
    else:
        assert result == BlockNullResult(Fraction(999, 1000), None, 780, 998)
        assert calls == 999


def test_null_stops_on_first_invalid_replay(
    null_inputs: tuple[ReplayTape, ScenarioScore], monkeypatch: pytest.MonkeyPatch
) -> None:
    tape, observed = null_inputs
    scores = iter(
        (ScenarioScore(Fraction(0)), ScenarioScore(None, "upstream_inconclusive"))
    )
    monkeypatch.setattr(inference, "_assignment_count", lambda _: 780)
    monkeypatch.setattr(inference, "replay_x1", lambda *_: next(scores))
    assert block_null(tape, (), observed, _FINGERPRINT) == BlockNullResult(
        Fraction(1), "null_invalid", 780
    )


def test_null_declines_inconclusive_observation(
    null_inputs: tuple[ReplayTape, ScenarioScore], monkeypatch: pytest.MonkeyPatch
) -> None:
    tape, _ = null_inputs

    def no_orbit(*_: object) -> int:
        pytest.fail("orbit must not be counted for an inconclusive observation")

    monkeypatch.setattr(inference, "_assignment_count", no_orbit)
    observed = ScenarioScore(None, "no_fill")
    assert block_null(tape, (), observed, _FINGERPRINT) == BlockNullResult(
        Fraction(1), "observed_inconclusive", None
    )


def test_family_holm_counts_missing_slots_and_uses_declaration_order() -> None:
    alpha = Fraction(1, 20)
    p = alpha / 39
    family = family_holm(
        {"R1.xagusd": p, "R1.xauusd": p, "R8.usa500idxusd": Fraction(1, 2)}
    )
    assert len(family) == 39
    assert tuple(family)[:3] == ("R1.xauusd", "R1.xagusd", "R1.eurusd")
    assert tuple(family)[-1] == "R8.usa500idxusd"
    assert family["R1.xauusd"] == HolmAdjustment(1, alpha, True)
    assert family["R1.xagusd"] == HolmAdjustment(2, alpha, True)
    assert family["R1.eurusd"] == HolmAdjustment(4, Fraction(1), False)
    above = family_holm({"R1.xauusd": p + Fraction(1, 10**30)})["R1.xauusd"]
    assert above.adjusted_p > alpha
    assert not above.reject


@pytest.mark.parametrize(
    ("x1", "reject", "x2", "expected"),
    [
        (Fraction(-1), True, Fraction(1, 3), True),
        (None, True, Fraction(1, 3), False),
        (Fraction(1), False, Fraction(1, 3), False),
        (Fraction(1), True, None, False),
        (Fraction(1), True, Fraction(0), False),
        (Fraction(1), True, Fraction(-1, 3), False),
    ],
)
def test_promote_requires_x1_rejection_and_positive_conclusive_x2(
    x1: Fraction | None, reject: bool, x2: Fraction | None, expected: bool
) -> None:
    scores = ObservedScores(
        ScenarioScore(x1) if x1 is not None else ScenarioScore(None, "short_sample"),
        ScenarioScore(x2)
        if x2 is not None
        else ScenarioScore(None, "upstream_inconclusive"),
    )
    assert promote(scores, HolmAdjustment(1, Fraction(1, 20), reject)) is expected


@pytest.mark.parametrize(
    "fingerprint", [True, "ab", "g" * 64, "AB" * 32, "00" * 32 + "\n"]
)
def test_null_rejects_invalid_fingerprints(
    null_inputs: tuple[ReplayTape, ScenarioScore], fingerprint: object
) -> None:
    tape, observed = null_inputs
    with pytest.raises(ValueError, match="fingerprint"):
        block_null(tape, (), observed, cast(str, fingerprint))


def test_value_error_domains_for_score_tape_and_null(
    null_inputs: tuple[ReplayTape, ScenarioScore],
) -> None:
    tape, observed = null_inputs
    window = tape.window
    with pytest.raises(ValueError, match="accounting result"):
        score_observed(window, cast(ScreeningResult, True))
    with pytest.raises(ValueError, match="invalid score"):
        ScenarioScore(cast(Fraction, True))
    with pytest.raises(ValueError, match="decision"):
        build_replay_tape(window, _swap(), (True,), ())
    with pytest.raises(ValueError, match="paired minutes"):
        build_replay_tape(window, _swap(), (), cast(Sequence[M1Pair], (True,)))
    with pytest.raises(ValueError, match="untaped"):
        replay_x1(tape, (Decision(window.start_ms, 3),))
    with pytest.raises(ValueError, match="records"):
        block_null(tape, cast(Sequence[RuleRecord], (True,)), observed, _FINGERPRINT)


@pytest.mark.parametrize("value", [True, 0, 0.5, Fraction(-1, 4), Fraction(5, 4)])
def test_family_holm_rejects_invalid_supplied_p(value: object) -> None:
    with pytest.raises(ValueError, match=r"p_values\[0\]"):
        family_holm(cast(Mapping[str, Fraction], {"R1.xauusd": value}))


def test_family_holm_rejects_unknown_slot() -> None:
    with pytest.raises(ValueError, match="R9.eurusd"):
        family_holm({"R9.eurusd": Fraction(1)})
