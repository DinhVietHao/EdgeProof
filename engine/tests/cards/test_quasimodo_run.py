"""Exercise Quasimodo formation and next-row CardIntent execution together."""

from dataclasses import replace
from fractions import Fraction
from math import nan
from typing import cast

import numpy as np
import pytest
from engine.cards import quasimodo as qm
from engine.cards._run import card_sim_config
from engine.cards._swing import Pivot
from engine.cards.engulfing import EngulfingCluster
from engine.cards.live_zones import first_touch_end_bar
from engine.cost_stress import stressed_costs
from engine.sim import CostModel, Direction, SimConfig

from ._fixtures import SIDES, Bar
from .test_engulfing import bid_candles, neighbors
from .test_quasimodo import (
    PIVOTS,
    QUIET,
    ROWS,
    TRIPLE,
    PivotRows,
    first_pattern,
    injected_detection,
)

UNBROKEN: Bar = (100.5, 101, 100, 100.5)
PRESET = card_sim_config(CostModel(0.30, 0.15, 0, 0, 0, None))


@pytest.mark.parametrize("hypothesis", ["base", "H-045@R12"])
@pytest.mark.parametrize(("side", "veto"), [("short", 59), ("long", 19)])
def test_structure_ends_clusterless_wait_on_the_violating_close(
    monkeypatch: pytest.MonkeyPatch, hypothesis: str, side: Direction, veto: int
) -> None:
    rows = [*ROWS[:6], *([UNBROKEN] * (veto - 6)), (109, 111, 108, 109)]
    for horizon in (veto, veto + 1, veto + 2):
        source, detection = injected_detection(
            monkeypatch, [*rows, UNBROKEN][:horizon], side, pivots=TRIPLE
        )
        (record,) = qm.run_quasimodo(source, detection, hypothesis=hypothesis).records
        assert record.pattern.completion is None and record.pattern.cluster is None
        assert (record.reason, record.decision_bar) == (
            ("awaiting_cluster", None)
            if horizon == veto
            else ("structure_broken", veto)
        )
        assert not record.eligible and record.events == ()


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("horizon", [9, 10, 15])
def test_structure_veto_does_not_wait_for_cluster_strength(
    monkeypatch: pytest.MonkeyPatch, side: Direction, horizon: int
) -> None:
    rows = [*ROWS[:6], (102, 111, 100.25, 102), *ROWS[6:]]
    source, detection = injected_detection(
        monkeypatch, rows[:horizon], side, pivots=TRIPLE
    )
    (record,) = qm.run_quasimodo(source, detection, hypothesis="base").records
    assert record.pattern.cluster is not None
    assert record.pattern.cluster.pair.c2_bar == 8
    assert record.pattern.cluster.strength_bar == (9 if horizon > 9 else None)
    assert (record.reason, record.decision_bar) == ("structure_broken", 8)
    assert record.form_bar is None


@pytest.mark.parametrize("side", SIDES)
def test_completed_clusterless_pattern_keeps_earlier_structure_veto(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = [*ROWS[:6], UNBROKEN, (109, 111, 108, 109), UNBROKEN, ROWS[9], QUIET]
    pivots = (*TRIPLE[:2], ("short", 5, 6))
    source, detection = injected_detection(monkeypatch, rows, side, pivots=pivots)
    (record,) = qm.run_quasimodo(source, detection, hypothesis="base").records
    assert record.pattern.cluster is None
    assert record.pattern.completion is not None and record.pattern.completion.bar == 9
    assert (record.reason, record.decision_bar) == ("structure_broken", 7)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("horizon", [9, 11])
def test_primary_break_veto_is_visible_before_follow_through(
    monkeypatch: pytest.MonkeyPatch, side: Direction, horizon: int
) -> None:
    rows = [*ROWS[:7], ROWS[6], (102, 102.125, 99.9, 100), ROWS[8], QUIET]
    values = np.full(horizon, 2.0)
    source, detection = injected_detection(
        monkeypatch, rows[:horizon], side, pivots=TRIPLE, atr_values=values
    )
    (record,) = qm.run_quasimodo(source, detection, hypothesis="H-045@R12").records
    assert record.pattern.completion is not None and record.pattern.completion.bar == 8
    assert record.pattern.cluster is not None and record.pattern.cluster.width_valid
    assert (record.reason, record.decision_bar) == ("unclean_break", 8)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("hypothesis", ["base", "H-045@R12"])
@pytest.mark.parametrize("outcome", ["touch", "expiry", "unknown"])
def test_run_records_stamped_fakeouts_and_swings_until_return(
    monkeypatch: pytest.MonkeyPatch, side: Direction, hypothesis: str, outcome: str
) -> None:
    rows = [QUIET] * 14 + [
        *ROWS[:13],
        (99.2, 99.25, 98.4, 98.8),
        (99.6, 100.06, 99.5, 99.8),
        ROWS[12],
        (99.6, 100.04, 99.5, 99.8),
        (100, 102.05, 99, 100) if outcome == "touch" else QUIET,
        (99, 100, 98, 98.5),
    ]
    pivots: tuple[PivotRows, ...] = (
        ("short", 15, 16),
        ("long", 17, 18),
        ("short", 19, 22),
        ("long", 23, 24),
        ("short", 25, 26),
        ("long", 27, 28),
        ("short", 28, 29),
        ("long", 29, 30),
        ("short", 30, 31),
        ("long", 32, 32),
    )
    if outcome == "expiry":
        rows.extend([QUIET] * (76 - len(rows)))
        rows[72] = rows[74] = rows[30]
        pivots += (("short", 72, 73), ("long", 73, 74), ("short", 74, 75))
    values = np.ones(len(rows))
    if outcome == "unknown":
        values[25] = nan
    source, detection = injected_detection(
        monkeypatch, rows, side, pivots=pivots, atr_values=values
    )
    record = qm.run_quasimodo(source, detection, hypothesis=hypothesis).records[0]
    completion = record.pattern.completion
    assert completion is not None and completion.bar == 23

    if outcome == "touch":
        assert record.events[1].kind == "filled" and record.events[1].bar == 31
        last = 30
    elif outcome == "expiry":
        assert (record.events[-1].kind, record.events[-1].bar) == ("expired", 73)
        last = 73
    elif hypothesis == "H-045@R12":
        assert (record.reason, record.decision_bar) == ("atr_unavailable_fakeout", 26)
        assert record.events == ()
        last = 26
    else:
        assert record.events[-1].reason == "end_of_data"
        last = 32

    assert record.arm_bar == (23 if hypothesis == "base" else 26)
    by_confirm = {pivot.confirm_index: pivot for _, pivot in detection.pivots}
    expected: tuple[qm.QuasimodoFakeout, ...] = (
        qm.QuasimodoFakeout(by_confirm[26], outcome != "unknown"),
        qm.QuasimodoFakeout(by_confirm[29], True),
        qm.QuasimodoFakeout(by_confirm[31], True),
    )
    if outcome == "expiry":
        expected += (qm.QuasimodoFakeout(by_confirm[73], True),)
    assert record.fakeouts_before_touch == tuple(
        fakeout for fakeout in expected if fakeout.pivot.confirm_index <= last
    )
    assert record.fakeouts_at_arm == (expected[:1] if hypothesis == "H-045@R12" else ())
    assert record.post_completion_swings == tuple(
        (kind, pivot)
        for kind, pivot in detection.pivots
        if 23 < pivot.confirm_index <= last
    )


@pytest.mark.parametrize("hypothesis", ["base", "H-045@R12"])
@pytest.mark.parametrize(
    ("field", "config"),
    [
        pytest.param(
            "start_balance", replace(PRESET, start_balance=20_000), id="start_balance"
        ),
        pytest.param(
            "contract_size", replace(PRESET, contract_size=10), id="contract_size"
        ),
        pytest.param("start_bar", replace(PRESET, start_bar=1), id="start_bar"),
        pytest.param(
            "max_hold_bars", replace(PRESET, max_hold_bars=1), id="max_hold_bars"
        ),
        pytest.param(
            "max_pending_bars",
            replace(PRESET, max_pending_bars=2),
            id="max_pending_bars",
        ),
        pytest.param(
            "breakeven_atr_multiple",
            replace(PRESET, breakeven_atr_multiple=1.0),
            id="breakeven_atr_multiple",
        ),
        pytest.param(
            "market_fill", replace(PRESET, market_fill="signal_close"), id="market_fill"
        ),
        pytest.param("gap_fill", replace(PRESET, gap_fill="at_level"), id="gap_fill"),
        pytest.param(
            "lots", replace(PRESET, lots=replace(PRESET.lots, min_lot=0.02)), id="lots"
        ),
        pytest.param("max_open", replace(PRESET, max_open=2), id="max_open"),
        pytest.param(
            "end_of_data",
            replace(PRESET, end_of_data="close_at_last_close"),
            id="end_of_data",
        ),
        pytest.param(
            "sizing_balance", replace(PRESET, sizing_balance=None), id="sizing_balance"
        ),
        pytest.param(
            "stop_on_ruin", replace(PRESET, stop_on_ruin=True), id="stop_on_ruin"
        ),
        pytest.param("digits", replace(PRESET, digits=3), id="digits"),
        pytest.param("digits", replace(PRESET, digits=0), id="digits_zero"),
    ],
)
def test_run_rejects_non_cost_overrides_naming_the_field(
    hypothesis: str, field: str, config: SimConfig
) -> None:
    source = bid_candles([], "short")
    detection = qm.detect_quasimodo(source)
    with pytest.raises(ValueError, match=rf"\b{field}="):
        qm.run_quasimodo(source, detection, hypothesis=hypothesis, config=config)


@pytest.mark.parametrize("hypothesis", ["base", "H-045@R12"])
def test_run_rejects_equal_fraction_lot_step(hypothesis: str) -> None:
    source = bid_candles([], "short")
    detection = qm.detect_quasimodo(source)
    step = PRESET.lots.lot_step
    assert step is not None
    fraction = Fraction.from_float(step)
    config = replace(PRESET, lots=replace(PRESET.lots, lot_step=cast(float, fraction)))
    assert config.lots == PRESET.lots
    with pytest.raises(ValueError, match=rf"^Quasimodo {hypothesis} requires lots="):
        qm.run_quasimodo(source, detection, hypothesis=hypothesis, config=config)


@pytest.mark.parametrize("hypothesis", ["base", "H-045@R12"])
def test_run_rejects_first_mismatch_in_declaration_order(hypothesis: str) -> None:
    source = bid_candles([], "short")
    detection = qm.detect_quasimodo(source)
    for field, config in (
        ("start_balance", replace(PRESET, digits=3, start_balance=20_000)),
        ("contract_size", replace(PRESET, gap_fill="at_level", contract_size=10)),
    ):
        with pytest.raises(
            ValueError, match=rf"^Quasimodo {hypothesis} requires {field}="
        ):
            qm.run_quasimodo(source, detection, hypothesis=hypothesis, config=config)


@pytest.mark.parametrize("hypothesis", ["base", "H-045@R12"])
def test_run_accepts_doubled_costs_with_rollover(hypothesis: str) -> None:
    source = bid_candles([UNBROKEN] * 2, "short")
    detection = qm.detect_quasimodo(source)
    costs = CostModel(np.full(2, 0.30), 0.15, 0.75, -1, -2, np.array([True, False]))
    config = card_sim_config(stressed_costs(costs))
    run = qm.run_quasimodo(source, detection, hypothesis=hypothesis, config=config)
    assert run.sim.config is config


@pytest.mark.parametrize("hypothesis", ["base", "H-045@R12"])
def test_run_uses_default_card_preset(hypothesis: str) -> None:
    source = bid_candles([UNBROKEN], "short")
    detection = qm.detect_quasimodo(source)
    assert (
        qm.run_quasimodo(source, detection, hypothesis=hypothesis).sim.config == PRESET
    )


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(("hypothesis", "arm"), [("base", 9), ("H-045@R12", 12)])
def test_orders_submit_exact_geometry_at_arm(
    monkeypatch: pytest.MonkeyPatch, side: Direction, hypothesis: str, arm: int
) -> None:
    rows = [*ROWS, (100, 102.05, 99, 100), (99, 100, 98, 98.5)]
    values = np.ones(len(rows))
    values[12] = 1.8
    source, detection = injected_detection(monkeypatch, rows, side, atr_values=values)
    run = qm.run_quasimodo(source, detection, hypothesis=hypothesis)
    record = run.records[0]
    intent = record.intent
    assert intent is not None and record.eligible
    sign = 1 if side == "short" else -1
    assert intent.bar == arm
    assert intent.entry_level == sign * 101.750001
    assert intent.stop_level == sign * (110 + 0.05 * values[arm])
    assert intent.target_price == sign * (98.9 if arm == 9 else 98.6)
    assert intent.pending_bars == 59 - arm
    assert intent.risk_fraction == 0.01
    assert (record.form_bar, record.end_bar) == (8, 14)
    assert record.pattern.earliest_bar == 1
    assert record.pattern.fakeout is not None
    assert record.fakeouts_at_arm == ((record.pattern.fakeout,) if arm == 12 else ())
    assert [(event.kind, event.bar) for event in record.events] == [
        ("placed", arm),
        ("filled", 14),
        ("closed", 15),
    ]
    assert first_touch_end_bar(source, intent, run.sim.config) == 14
    (trade,) = run.sim.trades
    assert trade.intent == intent
    assert trade.entry_price == sign * 101.75
    assert trade.setup_id == record.events[0].setup_id
    assert (run.sim.config.digits, run.sim.config.sizing_balance) == (2, 10_000)


@pytest.mark.parametrize("side", SIDES)
def test_base_replays_completion_and_waits_for_head_confirmation(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    source, detection = injected_detection(
        monkeypatch, ROWS, side, pivots=(*TRIPLE[:2], ("short", 5, 11))
    )
    record = qm.run_quasimodo(source, detection, hypothesis="base").records[0]
    assert record.intent is not None
    assert record.form_bar == record.intent.bar == 11
    assert record.pattern.completion is not None and record.pattern.completion.bar == 9


@pytest.mark.parametrize("side", SIDES)
def test_coincident_follow_and_fakeout_are_read_at_close(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = list(ROWS)
    rows[7] = (102, 102.125, 99, 99)
    rows[8] = (100.05, 100.1, 98.75, 98.75)
    pivots = (*TRIPLE[:2], ("short", 5, 6), ("long", 7, 7), ("short", 8, 8))
    source, detection = injected_detection(monkeypatch, rows, side, pivots=pivots)
    record = qm.run_quasimodo(source, detection, hypothesis="H-045@R12").records[0]
    assert record.intent is not None and record.intent.bar == 8
    assert record.form_bar == 8


@pytest.mark.parametrize("side", SIDES)
def test_wick_only_break_cannot_arm_primary(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = list(ROWS)
    rows[9] = (101.5, 101.5, 99.9, 100)
    source, detection = injected_detection(monkeypatch, rows, side)
    base = qm.run_quasimodo(source, detection, hypothesis="base").records[0]
    primary = qm.run_quasimodo(source, detection, hypothesis="H-045@R12").records[0]
    assert base.eligible
    assert primary.reason == "unclean_break" and primary.end_bar == 9
    assert primary.intent is None


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("missing", [6, 7, 8, 9, 11, 12])
def test_unavailable_atr_suppresses_at_the_relevant_close(
    monkeypatch: pytest.MonkeyPatch, side: Direction, missing: int
) -> None:
    values = np.ones(len(ROWS))
    values[missing] = nan
    source, detection = injected_detection(monkeypatch, ROWS, side, atr_values=values)
    record = qm.run_quasimodo(source, detection, hypothesis="H-045@R12").records[0]
    reasons = {
        6: ("ftr", 9),
        7: ("cluster", 8),
        8: ("follow_through", 8),
        9: ("clean_break", 9),
        11: ("fakeout", 12),
        12: ("stop", 12),
    }
    name, row = reasons[missing]
    assert record.reason == f"atr_unavailable_{name}" and record.decision_bar == row
    assert record.intent is None


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("high", neighbors(101.750001))
@pytest.mark.parametrize("row", [10, 12])
def test_freshness_is_inclusive_after_follow_through(
    monkeypatch: pytest.MonkeyPatch, side: Direction, high: float, row: int
) -> None:
    rows = list(ROWS)
    o, _, lo, c = rows[row]
    rows[row] = (o, high, lo, c)
    source, detection = injected_detection(monkeypatch, rows, side)
    record = qm.run_quasimodo(source, detection, hypothesis="H-045@R12").records[0]
    assert record.eligible == (high < 101.750001)
    if not record.eligible:
        assert record.reason == "stale_zone" and record.end_bar == row


@pytest.mark.parametrize("side", SIDES)
def test_return_on_follow_through_does_not_break_freshness(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = list(ROWS)
    rows[8] = (102, 102.25, 100.2, 100.2)
    source, detection = injected_detection(monkeypatch, rows, side)
    record = qm.run_quasimodo(source, detection, hypothesis="H-045@R12").records[0]
    assert record.eligible


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("high", neighbors(110.0))
def test_structure_veto_is_strict_prior_to_arm(
    monkeypatch: pytest.MonkeyPatch, side: Direction, high: float
) -> None:
    # The decisive high is before f, so only structure can reject it.
    rows = [*ROWS[:6], (102, high, 100.25, 102), *ROWS[6:]]
    pivots = (*TRIPLE, ("long", 10, 11), ("short", 12, 13))
    source, detection = injected_detection(monkeypatch, rows, side, pivots=pivots)
    record = qm.run_quasimodo(source, detection, hypothesis="base").records[0]
    assert record.eligible == (high <= 110)
    if not record.eligible:
        assert record.reason == "structure_broken"


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("delay", [-1, 0, 1])
def test_incomplete_timeout_wins_on_same_close_as_completion(
    monkeypatch: pytest.MonkeyPatch, side: Direction, delay: int
) -> None:
    b = 57 + delay
    rows = [*ROWS[:9], *([UNBROKEN] * (b - 9)), ROWS[9], QUIET, QUIET]
    source, detection = injected_detection(monkeypatch, rows, side, pivots=TRIPLE)
    record = qm.run_quasimodo(source, detection, hypothesis="base").records[0]
    assert record.form_bar == 8
    assert record.eligible == (delay < 0)
    if delay >= 0:
        assert (record.reason, record.end_bar) == ("incomplete_timeout", 57)
        assert (
            record.pattern.completion is not None and record.pattern.completion.bar == b
        )


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(("arm", "touch"), [(58, 59), (58, 60), (59, 60)])
def test_last_eligible_row_and_no_life_at_expiry(
    monkeypatch: pytest.MonkeyPatch, side: Direction, arm: int, touch: int
) -> None:
    rows = [*ROWS, *([QUIET] * (62 - len(ROWS)))]
    rows[touch] = (100, 102.05, 99, 100)
    pivots = (*PIVOTS[:-1], ("short", 11, arm))
    source, detection = injected_detection(monkeypatch, rows, side, pivots=pivots)
    times = source.ts.copy()
    times[59:] += np.timedelta64(5, "D")
    source = replace(source, ts=times)
    detection = replace(detection, candles=source)
    record = qm.run_quasimodo(source, detection, hypothesis="H-045@R12").records[0]
    assert record.end_bar == 59 and record.arm_bar == arm
    if arm == 58:
        assert record.intent is not None and record.intent.pending_bars == 1
        assert record.events[-1].kind == ("filled" if touch == 59 else "expired")
    else:
        assert record.reason == "expired_before_arm" and record.events == ()


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("final_bar", [7, 8, 9, 12])
def test_data_horizon_keeps_unknown_f_and_explicit_no_next_bar(
    monkeypatch: pytest.MonkeyPatch, side: Direction, final_bar: int
) -> None:
    pivots = (*TRIPLE[:2], ("short", 5, 7), *PIVOTS[3:])
    source, detection = injected_detection(
        monkeypatch, ROWS[: final_bar + 1], side, pivots=pivots
    )
    hypothesis = "base" if final_bar < 12 else "H-045@R12"
    record = qm.run_quasimodo(source, detection, hypothesis=hypothesis).records[0]
    cluster = record.pattern.cluster
    assert cluster is not None
    if final_bar == 7:
        assert cluster.strength == "unknown" and cluster.strength_bar is None
        assert record.form_bar is None
    elif final_bar == 8:
        assert record.reason == "awaiting_completion" and record.end_bar is None
    else:
        assert record.reason == "no_next_bar" and record.decision_bar == final_bar


@pytest.mark.parametrize("side", SIDES)
def test_fill_and_stop_on_a_close_cancel_row_stand(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = [*ROWS[:10], (100, 112, 98, 111), QUIET]
    source, detection = injected_detection(monkeypatch, rows, side)
    run = qm.run_quasimodo(source, detection, hypothesis="base")
    record = run.records[0]
    assert [event.kind for event in record.events] == ["placed", "filled", "closed"]
    assert record.events[-1].reason == "sl" and record.end_bar == 10
    assert run.sim.trades[0].exits[0].bar == 10


@pytest.mark.parametrize("close", neighbors(110.0))
def test_resting_cancel_is_strict_and_prevents_a_later_touch(
    monkeypatch: pytest.MonkeyPatch, close: float
) -> None:
    rows = [*ROWS[:10], (110, 110.15, 109.95, close), (110, 110.25, 99, 110), QUIET]
    source, detection = injected_detection(monkeypatch, rows, "long")
    pattern = first_pattern(detection)
    assert pattern.cluster is not None
    pair = replace(pattern.cluster.pair, bottom=-110, top=-109.9)
    pattern = replace(pattern, cluster=replace(pattern.cluster, pair=pair))
    (record,) = qm.run_quasimodo(
        source, replace(detection, patterns=(pattern,)), hypothesis="base"
    ).records
    assert record.end_bar == (10 if close > 110 else 11)
    assert record.events[1].kind == ("cancelled" if close > 110 else "filled")


def _schedule(
    seed: qm.QuasimodoPattern, form: int, b: int, bounds: tuple[float, float]
) -> qm.QuasimodoPattern:
    side = seed.side
    k = form - 1
    pair = EngulfingCluster(side, form - 2, form - 1, *bounds, None)
    return qm.QuasimodoPattern(
        side,
        seed.shoulder,
        seed.trough,
        replace(seed.head, confirm_index=k),
        qm.QuasimodoBreak(b, max(b, k), 0, True, 6, None),
        qm.QuasimodoCluster(pair, k, True, "strong", form),
        None,
        None,
        None,
    )


@pytest.mark.parametrize("touch", [None, 11])
@pytest.mark.parametrize("bottom", neighbors(102.25))
def test_live_zone_uses_closed_overlap_and_actual_touch_before_formation(
    monkeypatch: pytest.MonkeyPatch, touch: int | None, bottom: float
) -> None:
    rows = [*ROWS[:11], QUIET, QUIET]
    if touch is not None:
        rows[touch] = (100, 101.75, 99, 100)
    source, detection = injected_detection(monkeypatch, rows, "short")
    seed = first_pattern(detection)
    old = _schedule(seed, 8, 9, (101.75, 102.25))
    new = _schedule(seed, 11, 11, (bottom, 102.5))
    old_record, new_record = qm.run_quasimodo(
        source, replace(detection, patterns=(old, new)), hypothesis="base"
    ).records
    should_form = touch == 11 or bottom > 102.25
    assert new_record.form_bar == (11 if should_form else None)
    assert new_record.reason == (None if should_form else "overlap")
    assert old_record.end_bar == touch


def test_blocked_zone_never_blocks_a_later_edge_touch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, detection = injected_detection(monkeypatch, ROWS, "short")
    seed = first_pattern(detection)
    old = _schedule(seed, 8, 9, (101.75, 102.25))
    blocked = _schedule(seed, 10, 10, (102.25, 102.5))
    next_zone = _schedule(seed, 11, 11, (102.5, 103))
    run = qm.run_quasimodo(
        source,
        replace(detection, patterns=(old, blocked, next_zone)),
        hypothesis="base",
    )
    assert [record.form_bar for record in run.records] == [8, None, 11]


def test_simulator_t1_ends_both_zones_without_reforming_the_blocked_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, detection = injected_detection(monkeypatch, ROWS, "short")
    seed = first_pattern(detection)
    long = replace(seed, side="long", head=Pivot(96, 5, 8))
    patterns = (
        _schedule(seed, 8, 10, (101.75, 102.25)),
        _schedule(long, 9, 10, (98.4, 98.7)),
        _schedule(seed, 10, 10, (102.25, 102.5)),
        _schedule(seed, 11, 11, (102.25, 102.5)),
    )
    # Give the long a target above its exact entry on the arm row.
    run = qm.run_quasimodo(
        source, replace(detection, patterns=patterns), hypothesis="base"
    )
    assert [record.reason for record in run.records] == [
        "both_sides",
        "both_sides",
        "overlap",
        None,
    ]
    assert [record.end_bar for record in run.records[:3]] == [10, 10, None]
    assert [event.intent_index for event in run.sim.events[:2]] == [0, 1]


def test_opposite_resting_touches_use_up_both_orders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [*ROWS[:11], (100, 102, 98.3, 100), QUIET]
    source, detection = injected_detection(monkeypatch, rows, "short")
    seed = first_pattern(detection)
    long = replace(seed, side="long", head=Pivot(96, 5, 8))
    patterns = (
        _schedule(seed, 8, 9, (101.75, 102.25)),
        _schedule(long, 9, 10, (98.3, 98.6)),
    )
    run = qm.run_quasimodo(
        source, replace(detection, patterns=patterns), hypothesis="base"
    )
    assert all(record.eligible and record.end_bar == 11 for record in run.records)
    assert [record.events[-1].kind for record in run.records] == ["both_sides"] * 2


def test_frozen_busy_consumes_touch_on_the_exit_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [*ROWS[:10], (100, 102, 99, 100), (100, 103, 98, 100), QUIET]
    source, detection = injected_detection(monkeypatch, rows, "short")
    seed = first_pattern(detection)
    patterns = (
        _schedule(seed, 8, 9, (101.75, 102.25)),
        _schedule(seed, 9, 10, (102.5, 103)),
    )
    run = qm.run_quasimodo(
        source, replace(detection, patterns=patterns), hypothesis="base"
    )
    old, new = run.records
    assert old.events[-1].kind == "closed" and old.events[-1].bar == 11
    assert new.events[-1].kind == "skipped_busy" and new.end_bar == 11
    assert len(run.sim.trades) == 1


@pytest.mark.parametrize(("opening", "winner"), [(101.5, 0), (102, 1)])
def test_same_side_touch_uses_distance_then_earlier_arm(
    monkeypatch: pytest.MonkeyPatch, opening: float, winner: int
) -> None:
    rows = [*ROWS[:11], (opening, 102.5, 99, 100), QUIET]
    source, detection = injected_detection(monkeypatch, rows, "short")
    seed = first_pattern(detection)
    patterns = (
        _schedule(seed, 8, 9, (101, 101.1)),
        _schedule(seed, 9, 10, (102, 102.1)),
    )
    run = qm.run_quasimodo(
        source, replace(detection, patterns=patterns), hypothesis="base"
    )
    assert run.records[winner].events[1].kind == "filled"
    assert run.records[1 - winner].events[1].kind == "skipped_busy"


@pytest.mark.parametrize("side", SIDES)
def test_rejected_nearest_touch_falls_through_to_the_next_order(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = [
        *ROWS[:9],
        (101.8, 101.9, 101.7500009, 101.8),
        QUIET,
        (101.75 if side == "short" else 102.05, 102.05, 99, 100),
        QUIET,
    ]
    source, detection = injected_detection(monkeypatch, rows, side)
    seed = first_pattern(detection)
    bounds = [(101.750001, 101.8), (101.5, 101.6)]
    if side == "long":
        bounds = [(-hi, -lo) for lo, hi in bounds]
    patterns = tuple(
        _schedule(seed, 8 + i, 9 + i, interval) for i, interval in enumerate(bounds)
    )
    run = qm.run_quasimodo(
        source, replace(detection, patterns=patterns), hypothesis="base"
    )
    rejected, filled = run.records
    assert rejected.events[-1].kind == "rejected" and rejected.end_bar == 11
    assert rejected.end_reason == "gap_invalid"
    assert filled.events[1].kind == "filled" and filled.end_bar == 11


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("target", neighbors(101.75))
def test_exact_target_geometry_before_submission(
    monkeypatch: pytest.MonkeyPatch, side: Direction, target: float
) -> None:
    rows = [*ROWS[:9], (102, 102.125, target, 102), QUIET]
    source, detection = injected_detection(monkeypatch, rows, side)
    seed = first_pattern(detection)
    bounds = (101.75, 102.25) if side == "short" else (-102.25, -101.75)
    setup = _schedule(seed, 8, 9, bounds)
    (record,) = qm.run_quasimodo(
        source, replace(detection, patterns=(setup,)), hypothesis="base"
    ).records
    assert record.eligible == (target < 101.75)
    assert record.reason == (None if record.eligible else "invalid_geometry")


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("entry", neighbors(110.05))
def test_exact_stop_geometry_before_submission(
    monkeypatch: pytest.MonkeyPatch, side: Direction, entry: float
) -> None:
    source, detection = injected_detection(monkeypatch, ROWS, side)
    seed = first_pattern(detection)
    bounds = (entry, 111) if side == "short" else (-111, -entry)
    setup = _schedule(seed, 8, 9, bounds)
    (record,) = qm.run_quasimodo(
        source, replace(detection, patterns=(setup,)), hypothesis="base"
    ).records
    assert record.eligible == (entry < 110.05)
    assert record.reason == (None if record.eligible else "invalid_geometry")


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("has_cluster", [True, False])
def test_base_keeps_weak_and_cluster_free_detections(
    monkeypatch: pytest.MonkeyPatch, side: Direction, has_cluster: bool
) -> None:
    rows = list(ROWS)
    rows[8] = (101.2, 101.5, 100.2, 101.3)
    if not has_cluster:
        rows[7] = (101.9, 102.125, 101.8, 101.9)
    source, detection = injected_detection(monkeypatch, rows, side)
    record = qm.run_quasimodo(source, detection, hypothesis="base").records[0]
    assert record.pattern.completion is not None
    assert record.reason == ("weak_cluster" if has_cluster else "no_cluster")
    assert not record.eligible and record.form_bar is None


@pytest.mark.parametrize("side", SIDES)
def test_structure_veto_is_visible_on_head_confirmation_during_replay(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = [*ROWS[:6], (102, 111, 100.25, 102), *ROWS[6:]]
    changed = rows.copy()
    changed[9] = UNBROKEN
    records = []
    for prices in (rows, changed):
        source, detection = injected_detection(monkeypatch, prices, side, pivots=TRIPLE)
        (record,) = qm.run_quasimodo(source, detection, hypothesis="base").records
        assert record.pattern.structure_break_bar == 6
        assert record.decision_bar == 8 and record.form_bar is None
        records.append(record)
    original, perturbed = records
    assert original.reason == perturbed.reason == "structure_broken"
    assert _visible(original, 9) == _visible(perturbed, 9)


@pytest.mark.parametrize("hypothesis", ["base", "H-045@R12"])
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("cut", [9, 13, 15])
def test_future_ohlc_changes_leave_visible_decisions_unchanged(
    monkeypatch: pytest.MonkeyPatch, side: Direction, cut: int, hypothesis: str
) -> None:
    rows = [*ROWS, (100, 102.05, 99, 100), QUIET, QUIET]
    changed = [*rows[:cut], *([(110, 115, 95, 112)] * (len(rows) - cut))]
    results = []
    for prices in (rows, changed):
        source, detection = injected_detection(monkeypatch, prices, side)
        run = qm.run_quasimodo(source, detection, hypothesis=hypothesis)
        results.append(
            [
                _visible(record, cut)
                for record in run.records
                if record.pattern.card_id < cut
            ]
        )
    assert results[0] == results[1]


def _visible(record: qm.QuasimodoRecord, cut: int) -> tuple[object, ...]:
    pattern = record.pattern
    completion, cluster = pattern.completion, pattern.cluster
    fakeout = pattern.fakeout
    decision, form, end = record.decision_bar, record.form_bar, record.end_bar
    return (
        (pattern.shoulder, pattern.trough, pattern.head)
        if pattern.card_id < cut
        else None,
        completion if completion is not None and completion.visible_bar < cut else None,
        cluster.pair if cluster is not None and cluster.visible_bar < cut else None,
        cluster.strength
        if cluster is not None
        and cluster.strength_bar is not None
        and cluster.strength_bar < cut
        else None,
        fakeout if fakeout is not None and fakeout.pivot.confirm_index < cut else None,
        (record.intent, record.reason)
        if decision is not None and decision < cut
        else None,
        form if form is not None and form < cut else None,
        (end, record.end_reason) if end is not None and end < cut else None,
        tuple(
            evidence
            for evidence in record.fakeouts_before_touch
            if evidence.pivot.confirm_index < cut
        ),
        tuple(
            (side, pivot)
            for side, pivot in record.post_completion_swings
            if pivot.confirm_index < cut
        ),
        tuple(event for event in record.events if event.bar < cut),
    )


@pytest.mark.parametrize(
    "hypothesis", ["base", "H-045@R12", "H-045D@R12", "H-045E@R12"]
)
def test_empty_run_and_input_binding(hypothesis: str) -> None:
    source = bid_candles([], "short")
    detection = qm.detect_quasimodo(source)
    run = qm.run_quasimodo(source, detection, hypothesis=hypothesis)
    assert not run.records and not run.sim.events and not run.sim.trades
    with pytest.raises(ValueError, match="different Candles"):
        qm.run_quasimodo(replace(source), detection, hypothesis=hypothesis)


@pytest.mark.parametrize("hypothesis", ["H-045D", "H-045E", "C"])
def test_only_supported_hypotheses_can_run(hypothesis: str) -> None:
    source = bid_candles([], "short")
    with pytest.raises(ValueError, match="unsupported Quasimodo hypothesis"):
        qm.run_quasimodo(source, qm.detect_quasimodo(source), hypothesis=hypothesis)
