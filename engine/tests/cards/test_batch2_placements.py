"""Exercise point admission, order execution and the @R12 calendar join."""

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pytest
from engine.cards import _batch2_quasimodo as family
from engine.cards._batch2_placement import (
    _FLIP,
    _ControlPlan,
    _credited_ids,
    _placement_ledger,
    _PlacementOrigin,
    _PlacementWindow,
    _replay_controls,
)
from engine.cards._batch2_sample import _window_returns
from engine.cards._quasimodo_policy import _Branch
from engine.cards._swing import Pivot
from engine.cards.live_zones import ZoneCandidate
from engine.cards.quasimodo import Hypothesis, QuasimodoDetection, QuasimodoPattern
from engine.clock import build_h4
from engine.data import Candles
from engine.sim import CancelOrder, CardIntent, Direction, ReplaceOrder, run

from ._fixtures import SIDES, Bar
from .test_engulfing import bid_candles
from .test_quasimodo_run import PRESET

_BOUNDARY_LABELS = (
    "2004-12-31T23",
    "2005-01-03T01",
    "2025-12-31T22",
    "2025-12-31T23",
    "2026-01-01T00",
    "2026-01-01T01",
)
_QUIET: Bar = (99.0, 99.25, 98.75, 99.0)
_TOUCH: Bar = (100.0, 100.5, 99.0, 100.0)


@dataclass(frozen=True)
class _Scheduled:
    card_id: int
    form: int
    arm: int
    side: Direction = "short"
    entry: float = 100.0
    shoulder: float | None = None
    head: float = 115.0
    stop: float = 110.0
    target: float = 90.0
    life: int = 10
    hypothesis: Hypothesis = "base"


def _scheduled(spec: _Scheduled) -> _ControlPlan:
    sign = 1 if spec.side == "short" else -1
    qml = sign * (spec.entry if spec.shoulder is None else spec.shoulder)
    pattern = QuasimodoPattern(
        spec.side,
        Pivot(qml, 0, 0),
        Pivot(sign * spec.entry, 0, 0),
        Pivot(sign * spec.head, 0, spec.card_id),
        None,
        None,
        None,
        None,
        None,
    )
    zone = ZoneCandidate(
        bottom=qml,
        top=qml,
        side=spec.side,
        form_bar=spec.form,
        origin_bar=0,
        setup_id=spec.card_id,
    )
    intent = CardIntent(
        spec.arm,
        spec.side,
        "limit",
        sign * spec.entry,
        sign * spec.stop,
        0.01,
        target_price=sign * spec.target,
        pending_bars=spec.life,
    )
    return _ControlPlan(pattern, zone, intent, _Branch(spec.hypothesis))


def _tape(candles: Candles) -> QuasimodoDetection:
    return QuasimodoDetection(candles, np.ones(len(candles.ts)), (), ())


def _boundary_tape(rows: list[Bar], side: Direction) -> QuasimodoDetection:
    candles = replace(
        bid_candles(rows, side), ts=np.array(_BOUNDARY_LABELS, dtype="datetime64[m]")
    )
    return _tape(candles)


@pytest.mark.parametrize("side", SIDES)
def test_selected_point_zones_block_until_terminal_close(side: Direction) -> None:
    detection = _tape(bid_candles([_QUIET] * 4 + [_TOUCH, _TOUCH, _QUIET], side))
    waiting = _scheduled(_Scheduled(0, 0, 3, side))
    shadowed = _scheduled(_Scheduled(1, 1, 1, side))
    replacement = _scheduled(_Scheduled(4, 4, 4, side))
    replay = _replay_controls(detection, (shadowed, replacement, waiting), PRESET)
    assert [item.origin.card_id for item in replay.placements] == [0, 4]
    assert [(event.kind, event.bar) for event in replay.sim.events] == [
        ("placed", 3),
        ("filled", 4),
        ("placed", 4),
        ("skipped_busy", 5),
    ]
    alone = _replay_controls(detection, (shadowed,), PRESET)
    assert [item.origin.card_id for item in alone.placements] == [1]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("separation", [0.0, 0.5e-9, 0.01])
def test_point_overlap_uses_exact_raw_levels(
    side: Direction, separation: float
) -> None:
    detection = _tape(bid_candles([_QUIET] * 5, side))
    older = _scheduled(_Scheduled(0, 0, 2, side))
    younger = _scheduled(_Scheduled(1, 1, 1, side, entry=100.0 + separation))
    replay = _replay_controls(detection, (younger, older), PRESET)
    assert [item.origin.card_id for item in replay.placements] == (
        [1, 0] if separation else [0]
    )


def test_t1_retires_the_winner_of_overlap_once_without_a_second_admission() -> None:
    detection = _tape(bid_candles([_QUIET] * 4, "short"))
    older = _scheduled(_Scheduled(0, 0, 0))
    opposite = _scheduled(_Scheduled(1, 0, 0, "long"))
    same_point = _scheduled(_Scheduled(2, 0, 0))
    later = _scheduled(_Scheduled(3, 1, 1))
    replay = _replay_controls(detection, (same_point, opposite, older, later), PRESET)
    assert [item.origin.card_id for item in replay.placements] == [3]
    assert [(event.kind, event.bar, event.setup_id) for event in replay.sim.events] == [
        ("both_sides", 0, 0),
        ("both_sides", 0, 1),
        ("placed", 1, 2),
        ("expired", 3, 2),
    ]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("nearest_rejected", [False, True])
def test_control_replay_keeps_t1_busy_nearest_and_rejected_touch_fallback(
    side: Direction, nearest_rejected: bool
) -> None:
    touch: Bar = (100.0 if side == "short" else 100.3, 102, 99.5, 100.3)
    rows = [_QUIET, _QUIET, touch, (102, 104, 101, 103), _QUIET]
    detection = _tape(bid_candles(rows, side))
    earlier = _scheduled(_Scheduled(0, 0, 0, side, entry=101.0))
    near = _scheduled(
        _Scheduled(
            1,
            0,
            0,
            side,
            entry=100.004,
            target=100.001 if nearest_rejected else 90.0,
        )
    )
    late = _scheduled(_Scheduled(2, 2, 2, side, entry=103.0))
    replay = _replay_controls(detection, (late, near, earlier), PRESET)
    events = replay.sim.events
    assert [(event.kind, event.setup_id) for event in events if event.bar == 2] == (
        [("rejected", 1), ("filled", 0), ("placed", 2)]
        if nearest_rejected
        else [("filled", 1), ("skipped_busy", 0), ("placed", 2)]
    )
    assert [(event.kind, event.setup_id) for event in events if event.bar == 3] == [
        ("skipped_busy", 2)
    ]
    assert replay.sim.open_at_end[0].initial_lot != 0
    assert replay.sim.open_at_end[0].entry_price == (
        (101.0 if nearest_rejected else 100.0) * (1 if side == "short" else -1)
    )


def test_opposing_resting_touches_credit_both_actual_submissions() -> None:
    detection = _tape(
        bid_candles([_QUIET, _QUIET, (100, 102, 97, 100), _QUIET], "short")
    )
    short = _scheduled(_Scheduled(0, 0, 0))
    long = _scheduled(_Scheduled(1, 1, 1, "long", -99.0, stop=-90.0, target=-110.0))
    replay = _replay_controls(detection, (short, long), PRESET)
    assert [(event.kind, event.bar) for event in replay.sim.events] == [
        ("placed", 0),
        ("placed", 1),
        ("both_sides", 2),
        ("both_sides", 2),
    ]
    assert _credited_ids(replay.placements, _PlacementWindow(0, 4)) == (
        frozenset({1}),
        frozenset({0}),
    )


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("offset", [-0.5e-9, -0.01, 0.0])
def test_control_executable_entry_grid_includes_near_grid_quote(
    side: Direction, offset: float
) -> None:
    boundary = 100.0 if side == "short" else 100.30
    hi = boundary + offset
    candles = bid_candles([_QUIET, (99, hi, 98.5, 99), _TOUCH], side)
    control = _scheduled(_Scheduled(0, 0, 0, side, entry=100.0 - 0.5e-9))
    replay = _replay_controls(_tape(candles), (control,), PRESET)
    assert [(item.submission_bar, item.fill_bar) for item in replay.placements] == [
        (0, 2 if offset == -0.01 else 1)
    ]
    assert replay.sim.open_at_end[0].entry_price == (
        100.0 if side == "short" else -100.0
    )


@pytest.mark.parametrize("side", SIDES)
def test_b_control_touch_precedes_qml_cancel_and_close_cancel_precedes_replace(
    side: Direction,
) -> None:
    bar: Bar = (100.15, 100.2, 97.0, 100.15)
    detection = _tape(bid_candles([_QUIET, bar, _QUIET], side))
    spec = _Scheduled(0, 0, 0, side, shoulder=100.1, target=98.0, hypothesis=_FLIP)
    replay = _replay_controls(detection, (_scheduled(spec),), PRESET)
    assert [event.kind for event in replay.sim.events[:2]] == [
        "placed",
        "filled" if side == "short" else "cancelled",
    ]
    assert "replaced" not in [event.kind for event in replay.sim.events]


@pytest.mark.parametrize("side", SIDES)
def test_resting_close_actions_follow_formation_order(side: Direction) -> None:
    improvement: Bar = (99, 99.25, 97, 99)
    detection = _tape(bid_candles([_QUIET] * 4 + [improvement, _QUIET], side))
    older = _scheduled(
        _Scheduled(0, 0, 3, side, shoulder=102, target=98.5, hypothesis=_FLIP)
    )
    younger = _scheduled(
        _Scheduled(1, 1, 2, side, shoulder=101, target=97.5, hypothesis=_FLIP)
    )

    replay = _replay_controls(detection, (younger, older), PRESET)

    assert [item.origin.card_id for item in replay.placements] == [1, 0]
    first_events = replay.sim.events[:4]
    assert [(event.kind, event.bar, event.setup_id) for event in first_events] == [
        ("placed", 2, 0),
        ("placed", 3, 1),
        ("replaced", 4, 1),
        ("replaced", 4, 0),
    ]


@pytest.mark.parametrize("side", SIDES)
def test_target_replace_resets_priority_with_the_same_simulator_setup_id(
    side: Direction,
) -> None:
    rows = [_QUIET, _QUIET, (99, 99.25, 97.8, 99), _TOUCH, _QUIET]
    detection = _tape(bid_candles(rows, side))
    first = _scheduled(
        _Scheduled(0, 0, 0, side, shoulder=102.0, target=98.5, hypothesis=_FLIP)
    )
    second = _scheduled(
        _Scheduled(1, 1, 1, side, shoulder=101.0, target=97.5, hypothesis=_FLIP)
    )
    actual = _replay_controls(detection, (second, first), PRESET)
    assert [(event.kind, event.bar, event.setup_id) for event in actual.sim.events] == [
        ("placed", 0, 0),
        ("placed", 1, 1),
        ("replaced", 2, 0),
        ("filled", 3, 1),
        ("skipped_busy", 3, 0),
    ]


@pytest.mark.parametrize("side", SIDES)
def test_point_expiry_releases_overlap_on_the_same_row(side: Direction) -> None:
    detection = _tape(bid_candles([_QUIET] * 5, side))
    first = _scheduled(_Scheduled(0, 0, 0, side, life=2))
    second = _scheduled(_Scheduled(2, 2, 2, side))
    actual = _replay_controls(detection, (second, first), PRESET)
    assert [(event.kind, event.bar) for event in actual.sim.events] == [
        ("placed", 0),
        ("expired", 2),
        ("placed", 2),
        ("expired", 4),
    ]


def test_draw_pool_uses_observed_interval_and_stable_triples() -> None:
    window = _PlacementWindow.from_dates(
        build_h4(_boundary_tape([_QUIET] * 6, "short").candles).session_dates
    )
    assert window == _PlacementWindow(1, 4)
    before = _scheduled(_Scheduled(0, 0, 0, life=1))
    first = _scheduled(_Scheduled(1, 0, 0))
    shared_arm = tuple(
        _scheduled(_Scheduled(card_id, 2, 2, "long")) for card_id in (2, 3)
    )
    after = _scheduled(_Scheduled(4, 4, 4))
    assert family._draw_pool(
        (before, first, *shared_arm, after), window
    ) == family._SidePlans(shared_arm, (before, first))
    no_observed_window = _PlacementWindow.from_dates(
        np.array(["2004-12-31", "2026-01-01"], dtype="datetime64[D]")
    )
    assert family._draw_pool((before, first), no_observed_window).counts == (0, 0)
    assert family._draw_pool((before,), _PlacementWindow(2, 4)).counts == (0, 0)


@dataclass(frozen=True)
class _CalendarCase:
    submit: int
    touch: int | None
    credit: bool
    terminal: Literal["filled", "expired", "cancelled", "rejected"]
    exit: int | None = None
    replace: bool = False
    lifespan: int = 10


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "case",
    [
        _CalendarCase(0, 1, True, "filled"),
        _CalendarCase(2, 3, True, "filled", exit=4),
        _CalendarCase(3, 4, False, "filled"),
        _CalendarCase(0, None, False, "cancelled", replace=True),
        _CalendarCase(3, None, True, "expired"),
        _CalendarCase(2, 3, True, "rejected"),
        _CalendarCase(0, None, False, "expired", lifespan=2),
        _CalendarCase(3, None, True, "expired", lifespan=1),
    ],
)
def test_placement_dates_follow_fills_and_original_submissions(
    case: _CalendarCase, side: Direction
) -> None:
    rows = [_QUIET] * len(_BOUNDARY_LABELS)
    if case.touch is not None:
        rows[case.touch] = _TOUCH
    if case.exit is not None:
        rows[case.exit] = (99, 99.5, 89, 89)
    detection = _boundary_tape(rows, side)
    invalid = case.terminal == "rejected"
    spec = _Scheduled(
        11,
        case.submit,
        case.submit,
        side,
        entry=100.004 if invalid else 100.0,
        target=100.001 if invalid else 90.0,
        life=case.lifespan,
    )
    intent = _scheduled(spec).intent
    actions: tuple[ReplaceOrder | CancelOrder, ...] = ()
    if case.replace:
        actions = (
            ReplaceOrder(
                1,
                0,
                entry_level=intent.entry_level,
                stop_level=intent.stop_level,
                target_price=intent.target_price,
                pending_bars=9,
            ),
            CancelOrder(2, 0),
        )
    sim = run(
        detection.candles, [intent], detection.atr_values, PRESET, actions=actions
    )
    dates = build_h4(detection.candles).session_dates
    (item,) = _placement_ledger(sim, {0: _PlacementOrigin(11, side, 0)})
    assert (item.setup_id, item.origin.card_id, item.submission_bar) == (
        0,
        11,
        case.submit,
    )
    assert item.fill_bar == (case.touch if case.terminal == "filled" else None)
    assert all(event.setup_id == item.setup_id for event in sim.events)
    assert sim.setup_outcomes[0].kind == case.terminal
    assert (
        11
        in _credited_ids((item,), _PlacementWindow.from_dates(dates))[SIDES.index(side)]
    ) is case.credit
    assert len(_window_returns(sim.trades, dates)) == (
        1 if case.exit is not None else 0
    )
    if case.exit is not None:
        assert sim.trades[0].exits[-1].bar == case.exit


@pytest.mark.parametrize("side", SIDES)
def test_placement_join_includes_the_first_scoring_date(side: Direction) -> None:
    detection = _tape(bid_candles([_QUIET, _TOUCH, _QUIET], side))
    plan = _scheduled(_Scheduled(11, 0, 0, side))
    replay = _replay_controls(detection, (plan,), PRESET)
    (placement,) = replay.placements
    assert (placement.submission_bar, placement.fill_bar) == (0, 1)

    dates = np.array(["2004-12-31", "2005-01-01", "2005-01-01"], dtype="datetime64[D]")
    credited = _credited_ids(replay.placements, _PlacementWindow.from_dates(dates))
    assert credited[SIDES.index(side)] == frozenset({11})


def test_placement_join_rejects_actual_positions_without_a_fill_event() -> None:
    detection = _tape(bid_candles([_QUIET, _TOUCH, _QUIET], "short"))
    plan = _scheduled(_Scheduled(0, 0, 0))
    sim = _replay_controls(detection, (plan,), PRESET).sim
    broken = replace(
        sim, events=tuple(event for event in sim.events if event.kind != "filled")
    )
    with pytest.raises(ValueError, match="placement ledger.*actual fills"):
        _placement_ledger(broken, {0: _PlacementOrigin(0, "short", 0)})
