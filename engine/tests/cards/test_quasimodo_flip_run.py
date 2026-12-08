"""Verify B recognition, physical admission and executable order lifecycle."""

from collections.abc import Sequence
from dataclasses import replace
from math import inf, nan, nextafter
from struct import pack
from sys import float_info

import numpy as np
import pytest
from engine.cards import quasimodo as qm
from engine.cards._swing import Pivot
from engine.sim import Direction, round_order_level

from ._fixtures import SIDES, Bar
from .test_engulfing import bid_candles
from .test_quasimodo import QUIET, ROWS, TRIPLE, first_pattern, injected_detection
from .test_quasimodo_run import PRESET, _schedule

FLIP = "H-045B@R12"
TOUCH: Bar = (99.5, 100.5, 98, 99.5)
BREAK: Bar = (102.125, 102.125, 98.9, 99)
FOLLOW: Bar = (99.5, 99.5, 98.25, 98.25)


@pytest.mark.parametrize("side", SIDES)
def test_public_variant_uses_production_wilder_and_confirmed_swings(
    side: Direction,
) -> None:
    pad: Bar = (102, 102.125, 101.75, 102)
    rows = [pad] * 14 + [
        (102, 103, 101.8, 102.8),
        (101, 102, 100, 101),
        (102, 103.5, 100.75, 102.5),
        (108, 110, 102, 109),
        (102.75, 103, 102.5, 102.625),
        (103, 103.2, 101.5, 101.625),
        (102.3, 102.3, 100.5, 100.5),
        (101, 101, 98.75, 99),
        QUIET,
        TOUCH,
        QUIET,
    ]
    detection = qm.detect_quasimodo(bid_candles(rows, side))
    record = next(record for record in _run(detection) if record.pattern.card_id == 20)
    assert record.pattern.earliest_bar == 14
    assert np.isnan(detection.atr_values[13]) and detection.atr_values[14] > 0
    assert record.arm_bar == 21 and record.evidence.geometry is not None
    assert record.evidence.geometry.stop_atr == detection.atr_values[21]
    assert record.terminal is not None and record.terminal.kind == "filled"


def _run(
    detection: qm.QuasimodoDetection, *patterns: qm.QuasimodoPattern
) -> tuple[qm.QuasimodoVariantRecord, ...]:
    if patterns:
        detection = replace(detection, patterns=patterns)
    run = qm.run_quasimodo(detection.candles, detection, hypothesis=FLIP)
    assert all(isinstance(record, qm.QuasimodoVariantRecord) for record in run.records)
    return tuple(
        record
        for record in run.records
        if isinstance(record, qm.QuasimodoVariantRecord)
    )


@pytest.mark.parametrize("side", SIDES)
def test_delayed_stop_uses_arm_atr_and_freezes_through_replace(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    c1 = (101.875, 102.25, 101.750001, 102.25)
    rows = [*ROWS[:6], c1, BREAK, FOLLOW, QUIET, (99, 99.5, 98.1, 99), TOUCH, QUIET]
    pivots = (*TRIPLE[:2], ("short", 5, 9))
    values = np.array([1.0] * 7 + [2.0, 1.2, 0.8, 25.0, 1.0, 1.0])
    _, detection = injected_detection(
        monkeypatch, rows, side, pivots=pivots, atr_values=values
    )
    (record,) = _run(detection)
    assert record.pattern.completion is not None
    assert record.pattern.completion.bar == 7
    assert record.pattern.completion.ftr_bar is None and record.pattern.fakeout is None
    assert record.arm_bar == record.evidence.readiness.bar == 9
    assert record.intent is not None
    sign = 1 if side == "short" else -1
    assert record.intent.entry_level == sign * 100
    assert record.intent.pending_bars == 48
    geo = record.evidence.geometry
    assert geo is not None and (geo.stop_atr_bar, geo.stop_atr) == (9, 0.8)
    assert (geo.target_price, geo.target_bar) == (sign * 98.25, 8)
    (action,) = record.evidence.replacements
    assert action.stop_level is not None and record.intent.stop_level is not None
    assert pack("d", action.stop_level) == pack("d", record.intent.stop_level)
    assert action.stop_level == sign * (102.25 + 0.05 * 0.8)
    assert (action.bar, action.entry_level, action.pending_bars) == (10, sign * 100, 47)
    assert action.setup_id == record.events[0].setup_id
    assert (record.evidence.target_price, record.evidence.target_bar) == (
        sign * 98.1,
        10,
    )
    assert [event.kind for event in record.events][:3] == [
        "placed",
        "replaced",
        "filled",
    ]
    assert record.terminal is record.events[2]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("bar", "reason"),
    [
        ((100, 100, 98, 98), "unclean_break"),
        ((nextafter(100, inf), nextafter(100, inf), 98, 98), None),
        ((102, 102, 99.9, 100), "unclean_break"),
        ((102, 102, 99.9, nextafter(100, -inf)), None),
        ((102, 102, 99.9, 100.05), "unclean_break"),
    ],
)
def test_clean_break_requires_strict_open_and_close(
    monkeypatch: pytest.MonkeyPatch, side: Direction, bar: Bar, reason: str | None
) -> None:
    _, detection = injected_detection(
        monkeypatch, [*ROWS[:9], bar, QUIET, TOUCH], side, pivots=TRIPLE
    )
    (record,) = _run(detection)
    assert record.reason == reason


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("high", [nextafter(100, -inf), 100.0])
def test_raw_flip_includes_arm_and_ignores_executable_grid(
    monkeypatch: pytest.MonkeyPatch, side: Direction, high: float
) -> None:
    rows = [*ROWS[:7], BREAK, (99.9, high, 98.25, 98.3), TOUCH, QUIET]
    _, detection = injected_detection(
        monkeypatch, rows, side, pivots=TRIPLE, atr_values=np.full(len(rows), 1.2)
    )
    (record,) = _run(detection)
    assert record.evidence.readiness.bar == 8
    if high == 100:
        assert (record.reason, record.decision_bar) == ("stale_flip", 8)
        assert record.evidence.readiness.raw_return_bar == 8
        assert record.events == ()
    else:
        assert record.arm_bar == 8
        assert record.terminal is not None and record.terminal.bar == 9


@pytest.mark.parametrize("side", SIDES)
def test_first_raw_return_is_replayed_at_head_confirmation(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = [*ROWS[:7], BREAK, (100, 100, 98.25, 98.25), QUIET, QUIET, TOUCH]
    pivots = (*TRIPLE[:2], ("short", 5, 10))
    _, detection = injected_detection(monkeypatch, rows, side, pivots=pivots)
    (record,) = _run(detection)
    assert record.evidence.readiness == qm.QuasimodoFlipReadiness(10, 8, 10)
    assert (record.reason, record.decision_bar, record.events) == ("stale_flip", 10, ())


@pytest.mark.parametrize(
    ("horizon", "k", "result"),
    [
        (9, 8, "no_next_bar"),
        (58, 56, "filled"),
        (59, 57, "incomplete_timeout"),
    ],
)
def test_delayed_arm_respects_completion_life_and_next_observed_row(
    monkeypatch: pytest.MonkeyPatch, horizon: int, k: int, result: str
) -> None:
    rows = [*ROWS[:7], BREAK, FOLLOW, *([QUIET] * 48), TOUCH, QUIET][:horizon]
    _, detection = injected_detection(
        monkeypatch, rows, "short", pivots=(*TRIPLE[:2], ("short", 5, k))
    )
    (record,) = _run(detection)
    if result == "filled":
        assert record.intent is not None and record.intent.pending_bars == 1
        assert record.terminal is not None
        assert (record.terminal.kind, record.terminal.bar) == (result, 57)
    else:
        assert record.reason == result and record.intent is None


def _scheduled_flip(
    seed: qm.QuasimodoPattern,
    form: int,
    b: int,
    bounds: tuple[float, float],
    entry: float,
) -> qm.QuasimodoPattern:
    return replace(
        _schedule(seed, form, b, bounds),
        trough=replace(seed.trough, price=entry),
    )


@pytest.mark.parametrize(
    ("bottom", "entry", "formed"),
    [
        (102.20, 99.8, False),
        (102.25, 100.1, False),
        (nextafter(102.25, inf), 100.0, True),
    ],
)
def test_overlap_uses_closed_physical_bounds(
    monkeypatch: pytest.MonkeyPatch, bottom: float, entry: float, formed: bool
) -> None:
    rows = [*ROWS[:9], (99, 99.5, 98.9, 99), QUIET, QUIET, QUIET]
    _, detection = injected_detection(monkeypatch, rows, "short", pivots=TRIPLE)
    seed = first_pattern(detection)
    old = _scheduled_flip(seed, 9, 9, (101.75, 102.25), 100)
    new = _scheduled_flip(seed, 10, 10, (bottom, 102.75), entry)
    first, second = _run(detection, old, new)
    assert first.form_bar == 9
    assert (second.form_bar, second.reason) == (
        (10, None) if formed else (None, "overlap")
    )


def test_t1_ends_new_arms_once_and_keeps_earlier_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [*ROWS[:9], (99, 99.5, 98.9, 99), QUIET, (99, 99.8, 98, 99), TOUCH, QUIET]
    _, detection = injected_detection(
        monkeypatch, rows, "short", pivots=(*TRIPLE, ("long", 9, 10), ("short", 10, 11))
    )
    seed = first_pattern(detection)
    long = replace(seed, side="long", head=Pivot(95, 5, 8))
    same_close = _scheduled_flip(seed, 11, 11, (102.75, 103.5), 102)
    same_close = replace(
        same_close,
        head=replace(same_close.head, confirm_index=7),
        shoulder=replace(same_close.shoulder, extreme_index=2),
    )
    long_arm = _scheduled_flip(long, 11, 11, (95, 96), 97)
    long_arm = replace(long_arm, head=replace(long_arm.head, confirm_index=9))
    old, opposing_short, opposing_long, blocked, later = _run(
        detection,
        _scheduled_flip(seed, 9, 9, (101.75, 102.25), 100),
        _scheduled_flip(seed, 11, 10, (102.5, 103), 102),
        long_arm,
        same_close,
        _scheduled_flip(seed, 12, 11, (102.75, 103.5), 102),
    )
    assert old.terminal is not None and (old.terminal.kind, old.terminal.bar) == (
        "filled",
        12,
    )
    for record in (opposing_short, opposing_long):
        assert record.reason == "both_sides" and record.end_bar == 11
        assert record.terminal is None and record.intent is not None
    assert opposing_short.post_completion_swings == (detection.pivots[-1],)
    assert (blocked.form_bar, blocked.reason) == (None, "overlap")
    assert later.form_bar == 12


def _order_run(
    monkeypatch: pytest.MonkeyPatch,
    tail: Sequence[Bar],
    *,
    top: float = 102.25,
    entry: float = 100,
    b: Bar = ROWS[9],
) -> qm.QuasimodoVariantRecord:
    rows = [*ROWS[:9], b, *tail]
    _, detection = injected_detection(monkeypatch, rows, "short", pivots=TRIPLE)
    seed = first_pattern(detection)
    (record,) = _run(detection, _scheduled_flip(seed, 9, 9, (top - 0.25, top), entry))
    return record


def test_cancel_is_strict_and_wins_over_target_improvement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tail = [
        (99, 99.99, 98.5, 99.98),
        (99, 99.99, 98.4, 99.98),
        (99, 99.99, 98.3, nextafter(99.98, inf)),
        TOUCH,
    ]
    record = _order_run(monkeypatch, tail, top=99.98)
    assert [event.kind for event in record.events] == [
        "placed",
        "replaced",
        "replaced",
        "cancelled",
    ]
    assert record.terminal is record.events[3] and record.terminal.bar == 12
    assert record.evidence.target_bar == 11


def test_replacements_keep_life_flat_low_and_horizon_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lower = nextafter(98.9, -inf)
    first = (99, 99.5, lower, 99)
    second = (99, 99.5, 98.6, 99)
    for tail, reason, end in (
        ([first, first, second], "end_of_data", None),
        ([first, first, second, *([first] * 46), (99, 99.5, 98, 99)], None, 59),
    ):
        record = _order_run(monkeypatch, tail)
        expected = [(10, 49)] if end is None else [(10, 49), (12, 47)]
        assert [
            (a.bar, a.pending_bars) for a in record.evidence.replacements
        ] == expected
        assert record.terminal is not None and record.terminal.kind == "expired"
        assert record.terminal.reason == reason and record.end_bar == end


@pytest.mark.parametrize("improved", [False, True])
def test_raw_improvement_can_restore_rounded_reward(
    monkeypatch: pytest.MonkeyPatch, improved: bool
) -> None:
    row = (99.98, 99.99, 99.97, 99.98) if improved else (100, 100.1, 99.9, 100)
    record = _order_run(
        monkeypatch, [row, TOUCH], entry=100.008, b=(100.04, 100.04, 100.006, 100.006)
    )
    assert record.terminal is not None
    assert (record.terminal.kind, record.terminal.reason) == (
        ("filled", None) if improved else ("rejected", "gap_invalid")
    )


def test_subtick_improvement_resets_priority_and_touch_excludes_fill_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        *ROWS[:8],
        (99, 99.5, 98, 99),
        (99.5, 99.7, 99.05, 99.5),
        (99.5, 99.7, 99.05, 99.5),
        (99.5, 99.7, nextafter(99.05, -inf), 99.5),
        (99.8, 100.5, 97, 99.8),
        QUIET,
    ]
    _, detection = injected_detection(monkeypatch, rows, "short", pivots=TRIPLE)
    seed = first_pattern(detection)
    first, second = _run(
        detection,
        _scheduled_flip(seed, 9, 9, (101, 101.5), 100),
        _scheduled_flip(seed, 10, 8, (102, 102.5), 100),
    )
    assert first.evidence.target_bar == 11
    assert first.intent is not None and first.intent.target_price is not None
    target = first.evidence.target_price
    assert target is not None and target < first.intent.target_price
    assert round_order_level(target, digits=2, direction="short", role="target") == (
        round_order_level(
            first.intent.target_price, digits=2, direction="short", role="target"
        )
    )
    assert first.terminal is not None and first.terminal.kind == "skipped_busy"
    assert second.terminal is not None and second.terminal.kind == "filled"
    assert (second.evidence.target_price, second.evidence.target_bar) == (98, 8)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("bad_stop", "bad_target"), [(True, False), (False, True), (True, True)]
)
def test_raw_geometry_keeps_both_diagnostics(
    monkeypatch: pytest.MonkeyPatch, side: Direction, bad_stop: bool, bad_target: bool
) -> None:
    low, close = (100, 100) if bad_target else (99, 99.9)
    rows = [*ROWS[:9], (101, 101, low, close), QUIET]
    values = np.ones(len(rows))
    if bad_stop and bad_target:
        values[9] = float_info.max
    _, detection = injected_detection(
        monkeypatch, rows, side, pivots=TRIPLE, atr_values=values
    )
    seed = first_pattern(detection)
    sign = 1 if side == "short" else -1
    top = 99.95 if bad_stop else 102.25
    if bad_stop and bad_target:
        top = float_info.max
    stop_bounds = (top - 0.25, top) if side == "short" else (-top, 0.25 - top)
    (record,) = _run(
        detection,
        _scheduled_flip(seed, 9, 9, stop_bounds, sign * 100),
    )
    expected = "no_positive_reward_target" if bad_target else "invalid_geometry"
    assert (record.reason, record.intent, record.events) == (expected, None, ())
    assert record.evidence.geometry is not None
    assert (
        record.evidence.geometry.invalid_stop,
        record.evidence.geometry.invalid_target,
    ) == (bad_stop, bad_target)


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        (7, "atr_unavailable_cluster"),
        (8, "atr_unavailable_follow_through"),
        (9, "atr_unavailable_clean_break"),
        (10, "atr_unavailable_stop"),
    ],
)
def test_decisive_unknown_atr_keeps_its_veto(
    monkeypatch: pytest.MonkeyPatch, row: int, reason: str
) -> None:
    rows = [*ROWS[:10], QUIET, TOUCH, QUIET]
    values = np.ones(len(rows))
    values[row] = nan
    _, detection = injected_detection(
        monkeypatch,
        rows,
        "short",
        pivots=(*TRIPLE[:2], ("short", 5, 10)),
        atr_values=values,
    )
    (record,) = _run(detection)
    assert (record.reason, record.decision_bar, record.events) == (reason, 10, ())


@pytest.mark.parametrize("close", [99.98, nextafter(99.98, inf)])
def test_arm_cancel_uses_physical_top(
    monkeypatch: pytest.MonkeyPatch, close: float
) -> None:
    record = _order_run(monkeypatch, [TOUCH], top=99.98, b=(100, 100, 98.9, close))
    assert record.reason == (None if close == 99.98 else "close_cancel")
    assert bool(record.events) == (close == 99.98)


def test_touch_wins_cancel_and_busy_stays_frozen_through_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        *ROWS[:9],
        ROWS[9],
        QUIET,
        (100, 100.2, 99.1, 100),
        (100, 102.1, 98.1, 102),
        QUIET,
    ]
    _, detection = injected_detection(monkeypatch, rows, "short", pivots=TRIPLE)
    seed = first_pattern(detection)
    first, second = _run(
        detection,
        _scheduled_flip(seed, 9, 9, (100.6, 101), 100),
        _scheduled_flip(seed, 10, 10, (101.3, 102.4), 102),
    )
    assert first.terminal is not None and first.terminal.bar == 11
    assert first.events[-1].kind == "closed" and first.events[-1].bar == 12
    assert second.terminal is not None and (
        second.terminal.kind,
        second.terminal.bar,
    ) == ("skipped_busy", 12)
    touched = _order_run(
        monkeypatch,
        [(100, 100.2, 98, 100.1), QUIET],
        top=99.98,
        b=(100.5, 100.5, 98.9, 99),
    )
    assert touched.terminal is not None and touched.terminal.kind == "filled"


@pytest.mark.parametrize("terminal", ["filled", "cancelled", "expired", None])
def test_history_uses_true_terminal_and_preserves_ordered_unknowns(
    monkeypatch: pytest.MonkeyPatch, terminal: str | None
) -> None:
    rows = [
        *ROWS[:10],
        (99, 99.5, 98.5, 99),
        (99, 99.95, 98.4, 99),
        QUIET,
        *([QUIET] * 46),
        QUIET,
        QUIET,
    ]
    if terminal is None:
        rows = rows[:20]
    elif terminal == "filled":
        rows[59] = TOUCH
    elif terminal == "cancelled":
        rows[58] = (99, 99.99, 98.2, 99.99)
    inspected_row = 58 if terminal == "cancelled" else 59
    if terminal is not None:
        rows[inspected_row - 1] = (99.8, 99.95, 99, 99.8)
    pivots = (
        *TRIPLE,
        ("long", 9, 10),
        ("short", 11, 12),
        ("long", 13, 14),
        ("short", inspected_row - 1, inspected_row),
    )
    values = np.ones(len(rows))
    values[11] = nan
    _, detection = injected_detection(
        monkeypatch,
        rows,
        "short",
        pivots=pivots,
        atr_values=values,
    )
    seed = first_pattern(detection)
    top = 99.98 if terminal == "cancelled" else 102.25
    b = 9
    pattern = _scheduled_flip(seed, 9, b, (top - 0.25, top), 100)
    if terminal is None:
        pattern = replace(pattern, completion=None)
    (record,) = _run(detection, pattern)
    if terminal is None:
        assert (record.reason, record.terminal) == ("awaiting_completion", None)
        return
    assert record.terminal is not None and record.terminal.kind == terminal
    cutoff = record.terminal.bar - (terminal == "filled")
    assert record.post_completion_swings == tuple(
        item for item in detection.pivots if b < item[1].confirm_index <= cutoff
    )
    assert record.fakeouts_before_touch
    assert record.fakeouts_before_touch[0] == qm.QuasimodoFakeout(
        detection.pivots[4][1], False
    )
    assert [item.pivot.confirm_index for item in record.fakeouts_before_touch] == (
        [12] if terminal == "filled" else [12, inspected_row]
    )


def test_same_close_rejection_leaves_physical_interval_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, detection = injected_detection(monkeypatch, ROWS, "short", pivots=TRIPLE)
    seed = first_pattern(detection)
    rejected = _scheduled_flip(seed, 9, 9, (101.75, 102.25), ROWS[9][2])
    later = _scheduled_flip(seed, 9, 9, (102.25, 103), 100)
    later = replace(
        later,
        shoulder=replace(later.shoulder, extreme_index=2),
        head=replace(later.head, confirm_index=7),
    )
    first, second = _run(detection, rejected, later)
    assert (first.reason, first.end_bar) == ("no_positive_reward_target", 9)
    assert second.eligible and second.form_bar == 9


def test_rejected_nearest_flip_falls_through_to_valid_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        *ROWS[:8],
        (99.9, 100, 99, 99.9),
        (100.009, 100.009, 100.006, 100.006),
        (100, 100.1, 99.8, 100),
        QUIET,
    ]
    _, detection = injected_detection(monkeypatch, rows, "short", pivots=TRIPLE)
    seed = first_pattern(detection)
    valid = _scheduled_flip(seed, 9, 8, (102, 102.25), 100.01)
    valid = replace(valid, head=replace(valid.head, confirm_index=7))
    first, second = _run(
        detection, _scheduled_flip(seed, 9, 9, (101, 101.25), 100.008), valid
    )
    assert first.terminal is not None and first.terminal.reason == "gap_invalid"
    assert second.terminal is not None and second.terminal.kind == "filled"
    assert first.terminal.bar == second.terminal.bar == 10


def test_flip_expiry_counts_observed_rows_across_gaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [*ROWS[:10], *([QUIET] * 49), TOUCH]
    _, detection = injected_detection(monkeypatch, rows, "short", pivots=TRIPLE)
    seed = first_pattern(detection)
    labels = detection.candles.ts.copy()
    labels[30:] += np.timedelta64(168, "h")
    source = replace(detection.candles, ts=labels)
    (record,) = qm.run_quasimodo(
        source,
        replace(detection, candles=source, patterns=(seed,)),
        hypothesis=FLIP,
        config=PRESET,
    ).records
    assert isinstance(record, qm.QuasimodoVariantRecord)
    assert record.terminal is not None and (
        record.terminal.kind,
        record.terminal.bar,
    ) == ("filled", 59)


@pytest.mark.parametrize("side", SIDES)
def test_prefix_replay_preserves_observed_actions_and_terminal(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = [*ROWS[:10], (99, 99.5, 98.8, 99), (99, 99.5, 98.7, 99), TOUCH, QUIET]
    _, complete = injected_detection(monkeypatch, rows, side, pivots=TRIPLE)
    (full,) = _run(complete)
    for length in range(10, len(rows) + 1):
        _, prefix = injected_detection(monkeypatch, rows[:length], side, pivots=TRIPLE)
        (partial,) = _run(prefix)
        if length == 10:
            assert partial.reason == "no_next_bar"
            continue
        assert partial.intent == full.intent
        assert partial.evidence.replacements == tuple(
            action for action in full.evidence.replacements if action.bar < length - 1
        )
        if length > 12:
            assert partial.terminal == full.terminal
