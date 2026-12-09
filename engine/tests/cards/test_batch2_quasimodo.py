"""Verify the @R12 Quasimodo inputs from control plans through claim evidence."""

from dataclasses import replace
from datetime import datetime
from fractions import Fraction
from math import inf, nan, nextafter
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from engine.cards import (
    Batch2BaselineEvidence,
    BookClaimCounts,
    BookClaimPopulation,
    batch2_verdicts,
    build_batch2_quasimodo_inputs,
)
from engine.cards import (
    _batch2_quasimodo as family,
)
from engine.cards._batch2_placement import (
    _control_intent,
    _control_plans,
    _PlacementWindow,
    _primary_placements,
    _replay_controls,
)
from engine.cards._quasimodo_policy import _run_weak_base
from engine.cards.quasimodo import (
    Hypothesis,
    QuasimodoDetection,
    QuasimodoPriorHighRecord,
    QuasimodoRun,
    run_quasimodo,
)
from engine.sim import Direction

from ._batch2_fixtures import annual_candles, family_with, trade
from ._fixtures import SIDES, Bar, candles
from .test_batch2_placements import _Scheduled, _scheduled
from .test_engulfing import bid_candles
from .test_quasimodo import QUIET, ROWS, TRIPLE, first_pattern, injected_detection
from .test_quasimodo_flip_run import BREAK, FOLLOW
from .test_quasimodo_run import PRESET
from .test_quasimodo_variants import (
    _B,
    _D_ARM,
    _E_ARM,
    _J,
    _K,
    _LOOKBACK,
    _P,
    _PIVOTS,
    _SECOND_FAKEOUT,
    _atr,
    _bullish,
    _prepare,
    _rows,
)

C, B, D, E = family._HYPOTHESES

_C_PAD: Bar = (100.9, 101.25, 100.75, 100.9)
_C_ATR_WARMUP = (_C_PAD,) * 14
_C_SETUP_ROWS: tuple[Bar, ...] = (
    _C_PAD,
    ROWS[1],
    _C_PAD,
    ROWS[3],
    _C_PAD,
    *ROWS[5:7],
    (102, 102.125, 101, 101.95),
    (102.1, 102.125, 100.15, 100.15),
    (100.4, 100.5, 97.5, 97.5),
    # Give H-001 three post-break bars before the fakeout high.
    QUIET,
    QUIET,
    QUIET,
    ROWS[11],
    ROWS[12],
    QUIET,
)


def _sign(side: Direction) -> int:
    return 1 if side == "short" else -1


def _with_first(detection: QuasimodoDetection) -> QuasimodoDetection:
    return replace(detection, patterns=(first_pattern(detection),))


def _prepared(detection: QuasimodoDetection) -> family._PreparedFamily:
    return replace(family._prepare_family(detection.candles), detection=detection)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("clustered", [False, True])
def test_controls_keep_every_detected_triple_independent_of_mpl(
    monkeypatch: pytest.MonkeyPatch, side: Direction, clustered: bool
) -> None:
    rows = list(ROWS)
    if not clustered:
        rows[7] = (101.6, 101.75, 101.25, 101.6)
        rows[8] = (101.3, 101.5, 100.2, 101.2)
    _, detection = injected_detection(monkeypatch, rows, side)
    pattern = first_pattern(detection)
    assert (pattern.cluster is not None) is clustered
    (plan,) = _control_plans(_with_first(detection), C)
    assert (plan.zone.form_bar, plan.zone.origin_bar, plan.zone.setup_id) == (9, 1, 8)
    assert (
        plan.zone.bottom
        == plan.zone.top
        == plan.intent.entry_level
        == _sign(side) * 102
    )
    assert plan.intent.bar == 12
    if clustered:
        (actual,) = run_quasimodo(
            detection.candles, _with_first(detection), hypothesis=C
        ).records
        assert actual.intent is not None
        assert actual.intent.entry_level != plan.intent.entry_level


@pytest.mark.parametrize("side", SIDES)
def test_real_pivot_control_does_not_need_a_completed_mpl_pair(side: Direction) -> None:
    pad: Bar = (102, 102.125, 101.75, 102)
    rows = [pad] * 14 + [
        (102, 103, 101.8, 102.8),
        (101, 102, 100, 101),
        (102, 103.5, 100.75, 102.5),
        (108, 110, 102, 109),
        (102.75, 103, 102.5, 102.625),
        (102.875, 103, 101.5, 101.625),
        (101.5, 101.6, 100.5, 100.5),
        (100.25, 100.5, 98.75, 99),
        QUIET,
    ]
    source = bid_candles(rows, side)
    prepared = family._prepare_family(replace(source, volume=np.full(len(rows), nan)))
    (plan,) = _control_plans(prepared.detection, "base")
    assert (plan.zone.origin_bar, plan.zone.setup_id, plan.zone.form_bar) == (
        14,
        20,
        21,
    )
    assert plan.intent.bar == 21 and plan.intent.entry_level == _sign(side) * 103
    assert plan.intent.stop_level == _sign(side) * (
        110 + 0.05 * prepared.detection.atr_values[21]
    )


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "structure_at_arm",
        "structure_before_arm",
        "stale_at_arm",
        "inside_raw_level",
        "flat",
        "unknown_atr",
        "zero_atr",
        "head_cancel",
        "final_arm",
    ],
)
def test_common_control_arm_uses_raw_freshness_geometry_life_and_head_cancel(
    monkeypatch: pytest.MonkeyPatch, side: Direction, case: str
) -> None:
    rows = list(ROWS)
    rows[9] = (102.1, 102.2, 98.9, 99)
    hypothesis: Hypothesis = (
        "base" if case in ("structure_at_arm", "head_cancel") else C
    )
    overrides: dict[str, tuple[int, Bar]] = {
        "structure_at_arm": (9, (103, 111, 98.9, 99)),
        "structure_before_arm": (8, (102, 111, 100.2, 100.2)),
        "stale_at_arm": (12, (99.4, 102, 98.6, 98.7)),
        "inside_raw_level": (12, (99.4, nextafter(102.0, -inf), 98.6, 98.7)),
        "flat": (12, (99, 99, 99, 99)),
        "head_cancel": (9, (109, 111, 98.9, 110.5)),
    }
    if case in overrides:
        index, bar = overrides[case]
        rows[index] = bar
    if case == "final_arm":
        rows = rows[:13]
    vol = np.ones(len(rows))
    vol[12] = {"unknown_atr": nan, "zero_atr": 0.0}.get(case, 2.0)
    _, detection = injected_detection(monkeypatch, rows, side, atr_values=vol)
    plans = _control_plans(_with_first(detection), hypothesis)
    if case == "structure_at_arm":
        assert len(plans) == 1 and plans[0].intent.bar == 9
    elif case in ("valid", "inside_raw_level"):
        (plan,) = plans
        assert (plan.intent.bar, plan.intent.pending_bars, plan.last_live_bar) == (
            12,
            47,
            59,
        )
        assert plan.intent.stop_level == _sign(side) * 110.1
        assert plan.intent.target_price == _sign(side) * 98.6
    else:
        assert plans == ()


@pytest.mark.parametrize("side", SIDES)
def test_common_control_rejects_zero_reward_and_arms_only_before_life_end(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = list(ROWS) + [QUIET] * 52
    late_pivots = (*TRIPLE, ("long", 9, 10), ("short", 11, 59))
    _, detection = injected_detection(monkeypatch, rows, side, pivots=late_pivots)
    assert _control_plans(_with_first(detection), C) == ()
    pattern = first_pattern(detection)
    invalid = replace(
        pattern, shoulder=replace(pattern.shoulder, price=_sign(side) * 98.9)
    )
    assert _control_intent(detection, invalid, 9, 59, False) is None


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "unclean",
        "break_atr",
        "missing_ftr",
        "ftr_atr",
        "fakeout_atr",
        "outside_band",
    ],
)
def test_c_control_uses_clean_ftr_and_first_known_fakeout(
    monkeypatch: pytest.MonkeyPatch, side: Direction, case: str
) -> None:
    rows = list(ROWS)
    overrides: dict[str, tuple[int, Bar]] = {
        "unclean": (9, (102, 102, 99.9, 100)),
        "missing_ftr": (6, (101.9, 102.25, 101.750001, 102.125)),
        "outside_band": (11, (99.8, 100.11, 99.5, 99.8)),
    }
    if case in overrides:
        index, bar = overrides[case]
        rows[index] = bar
    vol = np.ones(len(rows))
    missing = {"break_atr": 9, "ftr_atr": 6, "fakeout_atr": 11}
    if case in missing:
        vol[missing[case]] = nan
    _, detection = injected_detection(monkeypatch, rows, side, atr_values=vol)
    plans = _control_plans(_with_first(detection), C)
    assert tuple(plan.intent.bar for plan in plans) == (
        (12,) if case == "valid" else ()
    )


@pytest.mark.parametrize("side", SIDES)
def test_control_pool_orders_actual_plans_by_arm_and_triple(side: Direction) -> None:
    source = bid_candles(_C_ATR_WARMUP + _C_SETUP_ROWS * 3, side)
    prepared = family._prepare_family(source)
    detection = replace(prepared.detection, patterns=prepared.detection.patterns[::-1])

    pool = family._draw_pool(_control_plans(detection, C), prepared.window)
    plans = pool.long if side == "long" else pool.short

    assert [
        (plan.intent.bar, plan.zone.origin_bar, plan.zone.setup_id) for plan in plans
    ] == [
        (28, 15, 22),
        (44, 31, 38),
        (60, 47, 54),
    ]


@pytest.mark.parametrize("side", SIDES)
def test_b_control_targets_f_and_replaces_before_the_first_touch(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = [
        *ROWS[:7],
        BREAK,
        FOLLOW,
        QUIET,
        (99, 99.5, 98.1, 99),
        (99.5, 100.5, 97.7, 99.5),
        QUIET,
    ]
    pivots = (*TRIPLE[:2], ("short", 5, 9))
    values = np.array([1.0] * 7 + [2.0, 1.2, 0.8, 25.0, 1.0, 1.0])
    _, detection = injected_detection(
        monkeypatch, rows, side, pivots=pivots, atr_values=values
    )
    (plan,) = _control_plans(detection, B)
    sign = _sign(side)
    assert (plan.zone.form_bar, plan.zone.bottom, plan.zone.top) == (
        9,
        sign * 102,
        sign * 102,
    )
    assert plan.intent.bar == 9 and plan.intent.pending_bars == 48
    assert (plan.intent.entry_level, plan.intent.stop_level) == (
        sign * 100,
        sign * 102.04,
    )
    assert plan.intent.target_price == sign * 98.25
    actual = _replay_controls(detection, (plan,), PRESET)
    assert [(e.kind, e.bar, e.setup_id) for e in actual.sim.events] == [
        ("placed", 9, 0),
        ("replaced", 10, 0),
        ("filled", 11, 0),
        ("closed", 11, 0),
    ]
    (trade_record,) = actual.sim.trades
    assert trade_record.intent.pending_bars == 47
    assert trade_record.entry_price == sign * 100
    assert trade_record.intent.stop_level == sign * 102.04
    assert trade_record.intent.target_price == sign * 98.1


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("high", [nextafter(100.0, -inf), 100.0, 101.0, 102.0])
def test_b_control_checks_both_raw_freshness_levels(
    monkeypatch: pytest.MonkeyPatch, side: Direction, high: float
) -> None:
    rows = [*ROWS[:7], BREAK, (99.9, high, 98.25, 98.3), QUIET, QUIET]
    _, detection = injected_detection(monkeypatch, rows, side, pivots=TRIPLE)
    assert bool(_control_plans(_with_first(detection), B)) is (high < 100.0)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("price", [101.49, 101.5, 102.5, 102.51])
def test_d_control_requires_two_visible_prior_highs_in_the_full_window(
    monkeypatch: pytest.MonkeyPatch, side: Direction, price: float
) -> None:
    rows = _rows()
    rows[_LOOKBACK] = (101, price, 100.5, 101)
    values = _atr(rows)
    values[_J], values[_LOOKBACK] = 4.0, 0.5
    detection = _prepare(monkeypatch, rows, side, values)
    plans = _control_plans(detection, D)
    assert bool(plans) is (101.5 <= price <= 102.5)
    if plans:
        (plan,) = plans
        assert plan.intent.bar == _D_ARM and plan.zone.origin_bar > _LOOKBACK
        prior = plan.branch.prior_highs
        assert prior is not None and prior.matches is not None
        assert prior.atr_bar == _K and len(prior.matches) == 2
        assert prior.gap_start_bar == _LOOKBACK
        replay = _replay_controls(detection, (plan,), PRESET)
        assert replay.placements[0].origin.history_bar == _LOOKBACK


@pytest.mark.parametrize("side", SIDES)
def test_d_control_requires_the_lookback_even_when_c_can_arm(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    _, detection = injected_detection(monkeypatch, ROWS, side)
    assert _control_plans(_with_first(detection), C)
    assert _control_plans(_with_first(detection), D) == ()


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "case", ["known", "anchor_atr", "trigger_atr", "stale_at_trigger"]
)
def test_e_control_uses_previous_latest_confirmation_and_consumes_first_trigger(
    monkeypatch: pytest.MonkeyPatch, side: Direction, case: str
) -> None:
    rows = _rows()
    rows[_B] = (101.5, 101.5, 99.95, 100.0)
    rows[_D_ARM] = _bullish(100.5)
    rows[_E_ARM + 1] = _bullish(100.6)
    values = _atr(rows)
    if case == "stale_at_trigger":
        rows[_E_ARM] = _bullish(102)
    elif case == "anchor_atr":
        values[_P] = nan
    elif case == "trigger_atr":
        values[_E_ARM] = nan
    detection = _prepare(monkeypatch, rows, side, values)
    assert _control_plans(detection, C) == ()
    assert tuple(plan.intent.bar for plan in _control_plans(detection, E)) == (
        (_E_ARM,) if case == "known" else ()
    )


@pytest.mark.parametrize("side", SIDES)
def test_e_control_replaces_its_anchor_only_after_the_new_confirmation(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = _rows()
    rows[_E_ARM] = (99.75, 99.9, 99.5, 99.75)
    rows[_E_ARM + 1] = rows[_E_ARM + 2] = _bullish(100.0)
    detection = _prepare(monkeypatch, rows, side, pivots=(*_PIVOTS, *_SECOND_FAKEOUT))
    (plan,) = _control_plans(detection, E)
    assert plan.intent.bar == _E_ARM + 2


def _pool() -> family._SidePlans:
    return family._SidePlans(
        tuple(_scheduled(_Scheduled(i, 0, 0, "long")) for i in range(10, 15)),
        tuple(_scheduled(_Scheduled(i, 0, 0)) for i in range(20, 26)),
    )


def test_child_draw_schedules_selected_indices_in_pool_order() -> None:
    (child,) = np.random.SeedSequence(2026).spawn(1)
    # The child draws indices (3, 0, 1) for longs and (2, 4, 1, 3) for shorts.
    draw = family._draw(np.random.default_rng(child), _pool(), (3, 4))

    assert tuple(plan.zone.setup_id for plan in draw.long) == (10, 11, 13)
    assert tuple(plan.zone.setup_id for plan in draw.short) == (21, 22, 23, 24)


def test_seeded_replicates_draw_sides_in_order_and_replenish_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = family._prepare_family(annual_candles())
    pool = _pool()
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def replay(
        _: family._PreparedFamily,
        hypothesis: family._QuasimodoId,
        draw: family._SidePlans,
    ) -> family._DrawReplay:
        assert hypothesis == B
        long, short = family._plan_ids(draw.long), family._plan_ids(draw.short)
        calls.append((long, short))
        credited_long = long[:1] if len(calls) in (1, 4, 5) else long
        return family._DrawReplay(
            (frozenset(credited_long), frozenset(short)), Fraction(1)
        )

    monkeypatch.setattr(family, "_BASELINE_REPLICATES", 3)
    monkeypatch.setattr(family, "_replay_draw", replay)
    evidence, diagnostics = family._baseline(
        prepared, B, pool, family._PrimarySample(Fraction(1), (2, 1)), 2026
    )
    assert calls == [
        ((11, 12), (20,)),
        ((11, 13), (20,)),
        ((12, 13), (20,)),
        ((10, 12), (21,)),
        ((10, 14), (21,)),
    ]
    assert evidence == Batch2BaselineEvidence(2, 2, True, False)
    assert diagnostics.replenishment_passes == 2
    assert diagnostics.completed == (
        family._CompletedDraw(*calls[1], True),
        family._CompletedDraw(*calls[2], False),
    )
    assert diagnostics.shortage == family._Shortage("replay", (1, 1), (3, 5), 2)


def test_replenishment_blocks_when_exact_draw_exhausts_the_relevant_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = family._prepare_family(annual_candles())
    source = _pool()
    pool = replace(source, long=source.long[:1])
    count = 0

    def replay(
        _: family._PreparedFamily, __: family._QuasimodoId, draw: family._SidePlans
    ) -> family._DrawReplay:
        nonlocal count
        count += 1
        return family._DrawReplay(
            (frozenset(), frozenset(family._plan_ids(draw.short))), None
        )

    monkeypatch.setattr(family, "_replay_draw", replay)
    evidence, diagnostics = family._baseline(
        prepared, B, pool, family._PrimarySample(Fraction(1), (1, 1)), 2026
    )
    assert evidence == Batch2BaselineEvidence(0, 0, True, False)
    assert (count, diagnostics.replenishment_passes) == (1, 0)
    assert diagnostics.shortage == family._Shortage(
        "replenishment_capacity", (0, 1), (0, 5), 0
    )


def test_baseline_routes_empty_short_and_scored_samples_and_compares_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = family._prepare_family(annual_candles(2004, 2027))
    pool = _pool()
    adjacent = nextafter(1.0, inf)
    returns = (trade(0, 10.0), trade(1, 1.0), trade(2, adjacent), trade(22, 10.0))
    score = family._sample_score(returns, prepared.dates)
    assert score is not None and score == (Fraction(1) + Fraction(adjacent)) / 2
    assert score > 1
    empty, diagnostics = family._baseline(
        prepared, C, pool, family._PrimarySample(None, (7, 0)), 2026
    )
    assert (
        empty == Batch2BaselineEvidence(0, 0, False, True)
        and diagnostics.shortage is None
    )
    blocked, diagnostics = family._baseline(
        prepared, C, pool, family._PrimarySample(score, (7, 0)), 2026
    )
    assert blocked == Batch2BaselineEvidence(0, 0, True, False)
    assert diagnostics.shortage == family._Shortage("pool", (0, 0), (5, 6))
    with pytest.raises(
        ValueError, match=r"H-045@R12.*scored trade.*eligible placement"
    ):
        family._baseline(prepared, C, pool, family._PrimarySample(score, (0, 0)), 2026)

    scores = iter((None, score, Fraction(1)))

    def replay(
        _: family._PreparedFamily, __: family._QuasimodoId, draw: family._SidePlans
    ) -> family._DrawReplay:
        return family._DrawReplay(
            (frozenset(family._plan_ids(draw.long)), frozenset()), next(scores)
        )

    monkeypatch.setattr(family, "_replay_draw", replay)
    monkeypatch.setattr(family, "_BASELINE_REPLICATES", 3)
    ordinary, diagnostics = family._baseline(
        prepared, C, pool, family._PrimarySample(score, (1, 0)), 2026
    )
    assert ordinary == Batch2BaselineEvidence(2, 3)
    assert len(diagnostics.completed) == 3 and diagnostics.shortage is None


@pytest.mark.parametrize("side", SIDES)
def test_primary_draw_request_counts_eligible_never_filled_placements(
    side: Direction,
) -> None:
    touch: Bar = (100, 104, 96, 97)
    rows = (
        _C_ATR_WARMUP
        + _C_SETUP_ROWS[:-1]
        + (touch,)
        + (QUIET,) * 30
        + _C_SETUP_ROWS
        + (QUIET,) * 50
    )
    prepared = family._prepare_family(bid_candles(rows, side))
    primary = family._primary_runs(prepared, C)
    placements = _primary_placements(primary.x1)
    placement_rows = [(item.submission_bar, item.fill_bar) for item in placements]
    assert placement_rows == [(28, 29), (74, None)]

    sample = family._primary_sample(prepared, primary, placements)
    assert sample.score is not None
    assert sample.requested == ((2, 0) if side == "long" else (0, 2))


@pytest.mark.parametrize("cost_x2", [False, True])
def test_family_validates_off_window_trade_returns_before_scoring(
    monkeypatch: pytest.MonkeyPatch, cost_x2: bool
) -> None:
    source = annual_candles(2004, 2005)
    prepared = family._prepare_family(source)

    def bad_run(*args: object, **kwargs: object) -> QuasimodoRun:
        result = run_quasimodo(
            source, prepared.detection, hypothesis=C, config=prepared.x1
        )
        if kwargs["config"] is (prepared.x2 if cost_x2 else prepared.x1):
            return replace(result, sim=replace(result.sim, trades=(trade(0, inf),)))
        return result

    monkeypatch.setattr(family, "run_quasimodo", bad_run)
    label = "×2" if cost_x2 else "×1"
    with pytest.raises(ValueError, match=rf"H-045@R12.*{label}.*fill bar 0"):
        family._primary_runs(prepared, C)


def test_control_replay_validates_nonfinite_trade_even_before_placement_credit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = annual_candles(2004, 2005)
    prepared = family._prepare_family(source)
    ordinary = _replay_controls(prepared.detection, (), prepared.x1)
    broken = replace(ordinary, sim=replace(ordinary.sim, trades=(trade(0, inf),)))
    monkeypatch.setattr(family, "_replay_controls", lambda *_: broken)
    with pytest.raises(ValueError, match=r"H-045B@R12.*Baseline B ×1.*fill bar 0"):
        family._replay_draw(prepared, B, family._SidePlans((), ()))


@pytest.mark.parametrize("side", SIDES)
def test_shared_strong_and_weak_base_require_known_width_and_strength(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = list(ROWS) + [(101, 103, 99.5, 101)] + [QUIET] * 205
    _, detection = injected_detection(monkeypatch, rows, side)
    strong = first_pattern(detection)
    assert strong.cluster is not None and strong.cluster.strength_bar is not None
    weak = replace(
        strong,
        head=replace(strong.head, confirm_index=9),
        cluster=replace(strong.cluster, strength="weak", strength_bar=9),
    )
    detection = replace(detection, patterns=(strong, weak))
    prepared = _prepared(detection)
    primary = {item: family._primary_runs(prepared, item) for item in (C, D)}
    claims = family._claim_populations(prepared, primary)
    for pop in (claims.strong, claims.weak):
        assert getattr(pop, side).cases == 1 and pop.pooled.cases == 1
    strong_sim = run_quasimodo(
        detection.candles, detection, hypothesis="base", config=PRESET
    ).sim
    weak_sim = _run_weak_base(detection, PRESET)
    assert next(event.bar for event in strong_sim.events if event.kind == "placed") == 9
    assert next(event.bar for event in weak_sim.events if event.kind == "placed") == 9

    weak_only = _prepared(replace(detection, patterns=(weak,)))
    weak_primary = {item: family._primary_runs(weak_only, item) for item in (C, D)}
    weak_claims = family._claim_populations(weak_only, weak_primary)
    assert weak_claims.strong.pooled.cases == 0 and weak_claims.weak.pooled.cases == 1


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "reason", ["unknown_strength", "unseen_f", "unknown_width", "wide"]
)
def test_weak_base_excludes_unknown_strength_and_invalid_first_pair_width(
    monkeypatch: pytest.MonkeyPatch, side: Direction, reason: str
) -> None:
    rows = list(ROWS) + [(101, 103, 99.5, 101), QUIET]
    _, detection = injected_detection(monkeypatch, rows, side)
    pattern = first_pattern(detection)
    cluster = pattern.cluster
    assert cluster is not None
    weakened = {
        "unknown_strength": replace(cluster, strength="unknown"),
        "unseen_f": replace(cluster, strength="weak", strength_bar=None),
        "unknown_width": replace(cluster, strength="weak", width_valid=None),
        "wide": replace(cluster, strength="weak", width_valid=False),
    }[reason]
    modified = replace(detection, patterns=(replace(pattern, cluster=weakened),))
    assert _run_weak_base(modified, PRESET).events == ()


@pytest.mark.parametrize("side", SIDES)
def test_shared_cluster_free_claim_replays_all_base_controls(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = list(ROWS) + [(101, 103, 99.5, 101)] + [QUIET] * 205
    rows[7] = (101.6, 101.75, 101.25, 101.6)
    rows[8] = (101.3, 101.5, 100.2, 101.2)
    rows[9] = (100.25, 100.5, 99.0, 100)
    _, detection = injected_detection(monkeypatch, rows, side, pivots=TRIPLE)
    detection = _with_first(detection)
    assert detection.patterns[0].cluster is None
    prepared = _prepared(detection)
    (plan,) = _control_plans(detection, "base")
    assert (plan.intent.bar, plan.intent.entry_level, plan.intent.stop_level) == (
        9,
        _sign(side) * 102,
        _sign(side) * 110.05,
    )
    assert plan.intent.target_price == _sign(side) * 99.0
    assert not _control_plans(detection, C)
    primary = {item: family._primary_runs(prepared, item) for item in (C, D)}
    claims = family._claim_populations(prepared, primary)
    assert getattr(claims.cluster_free, side).cases == 1
    assert claims.strong.pooled.cases == claims.weak.pooled.cases == 0


@pytest.mark.parametrize("side", SIDES)
def test_claim_replay_keeps_prewindow_controls_that_make_later_fills_busy(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    touch: Bar = (100.0, 101.0, 99.0, 100.0)
    source = bid_candles([QUIET, touch, QUIET, touch] + [QUIET] * 200, side)
    prepared = family._prepare_family(source)
    prepared = replace(prepared, window=_PlacementWindow(2, len(source.ts)))
    before = _scheduled(_Scheduled(0, 0, 0, side, life=1))
    inside = _scheduled(_Scheduled(2, 2, 2, side))
    monkeypatch.setattr(family, "_control_plans", lambda *_: (before, inside))
    primary = {item: family._primary_runs(prepared, item) for item in (C, D)}
    result = family._claim_populations(prepared, primary)
    assert result.cluster_free.pooled == BookClaimCounts()
    replay = _replay_controls(prepared.detection, (inside,), prepared.x1)
    assert family._race_population(prepared, replay.sim).pooled.cases == 1


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "scenario",
    [
        (0, 200, 0.0, 0.0, "s5"),
        (0, 200, -0.01, -0.5e-9, "success"),
        (0, 200, -0.5e-9, 0.01, "failure"),
        (199, 200, -0.01, 0.0, "success"),
        (200, 201, -0.01, 0.0, "failure"),
        (0, 199, 0.0, 0.0, "excluded"),
    ],
)
def test_fill_race_uses_executable_quotes_and_requires_the_full_window(
    side: Direction, scenario: tuple[int, int, float, float, str]
) -> None:
    hit_offset, remaining, high_offset, low_offset, expected = scenario
    row = 1
    spread = 0.30 if side == "short" else 0
    high, low = 101 - spread + high_offset, 99 - spread + low_offset
    open_ = (high + low) / 2
    rows: list[Bar] = [(100, 100.1, 99.9, 100)] * (row + remaining)
    rows[row + hit_offset] = (open_, high, low, open_)
    prepared = family._prepare_family(bid_candles(rows, side))
    case = family._Fill(row, side, _sign(side) * 100, _sign(side) * 101)
    assert family._race_outcome(prepared, case) == expected


def test_race_population_keeps_an_open_fill_with_later_rows_outside_the_window() -> (
    None
):
    rows = [QUIET, (100, 100.5, 99.7, 100), (99, 99.1, 98.6, 99)] + [QUIET] * 200
    source = candles(
        rows, start=datetime(2025, 12, 31, 15, tzinfo=ZoneInfo("America/New_York"))
    )
    prepared = family._prepare_family(source)
    controls = (_scheduled(_Scheduled(0, 0, 0, stop=101.0)),)
    replay = _replay_controls(prepared.detection, controls, prepared.x1)
    assert prepared.window.contains(1) and not prepared.window.contains(2)
    assert len(replay.sim.open_at_end) == 1
    result = family._race_population(prepared, replay.sim)
    assert result.short == BookClaimCounts(cases=1, successes=1)


def _population(long: tuple[int, int], short: tuple[int, int]) -> BookClaimPopulation:
    return BookClaimPopulation(BookClaimCounts(*long), BookClaimCounts(*short))


@pytest.mark.parametrize(
    ("primary", "other", "expected"),
    [
        ((29, 29), (45, 1), "inconclusive"),
        ((45, 40), (29, 0), "inconclusive"),
        ((30, 15), (40, 20), "fail"),
        ((30, 15), (40, 19), "pass"),
        ((30, 15), (40, 21), "fail"),
    ],
)
def test_claim_parts_use_both_floors_and_strict_pooled_comparison(
    primary: tuple[int, int], other: tuple[int, int], expected: str
) -> None:
    long_successes = min(5, primary[1])
    a = _population((5, long_successes), (primary[0] - 5, primary[1] - long_successes))
    b = _population((0, 0), other)
    assert family._claim_part("comparison", a, b).status == expected


def test_c_and_d_report_only_parts_follow_the_two_deciding_parts() -> None:
    strong = _population((0, 0), (35, 20))
    weak = _population((32, 11), (0, 0))
    free = _population((0, 0), (29, 14))
    complete = _population((31, 21), (0, 0))
    prior = _population((0, 0), (30, 19))
    empty = _population((0, 0), (0, 0))
    claims = family._ClaimPopulations(
        strong,
        weak,
        free,
        complete,
        prior,
        family._FlipHold(empty, empty, "inconclusive"),
    )
    parts = family._book_claims_by_id(claims)
    shared = (
        family._claim_part("strong_vs_weak", strong, weak),
        family._claim_part("strong_vs_baseline_b", strong, free),
    )
    c, d = parts[C], parts[D]
    assert isinstance(c, tuple) and isinstance(d, tuple)
    assert c[:2] == d[:2] == parts[E] == shared
    assert c[2].name == "c_vs_base" and d[2].name == "d_vs_c"
    assert c[2].status == d[2].status == "report_only"
    assert dict(c[2].evidence)["control_short_cases"] == 35
    assert dict(d[2].evidence)["control_long_cases"] == 31
    assert dict(d[2].evidence)["comparison_status"] == "fail"


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "kind",
    ["single", "multi", "weak_single", "gap", "multi_gap_open", "multi_equal_open"],
)
def test_b_hold_uses_clean_and_multibar_breaks_with_the_raw_return_clock(
    monkeypatch: pytest.MonkeyPatch, side: Direction, kind: str
) -> None:
    rows = list(ROWS)
    rows[9] = {
        "single": ROWS[9],
        "multi": (100.4, 100.5, 98.9, 100),
        "weak_single": (100.4, 101, 98.9, 99.9),
        "gap": (99.8, 100.1, 98.9, 99.9),
        "multi_gap_open": (99.8, 100.5, 98.9, 100),
        "multi_equal_open": (100, 100.5, 98.9, 100),
    }[kind]
    rows[10] = (99.75, 99.9, 98.7, 99.75)
    rows[11] = (99.8, 100.0, 99.5, 99.8)
    rows[12:] = [(100.2, 100.3, 99.9, 100.0)] * 2
    _, detection = injected_detection(monkeypatch, rows, side, pivots=TRIPLE)
    result = family._hold_population(_prepared(detection))
    assert result.single.pooled.cases == (kind == "single")
    assert result.multi.pooled.cases == (kind == "multi")
    if kind in ("single", "multi"):
        assert getattr(getattr(result, kind), side) == BookClaimCounts(
            cases=1, successes=1
        )


@pytest.mark.parametrize("side", SIDES)
def test_b_hold_checks_horizon_before_outcome_and_touch_before_cancel(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = list(ROWS[:10]) + [(102.5, 103, 99.0, 102.5), QUIET, QUIET]
    for n in (12, 13):
        _, detection = injected_detection(monkeypatch, rows[:n], side, pivots=TRIPLE)
        result = family._hold_population(_prepared(_with_first(detection)))
        assert result.single.pooled == (
            BookClaimCounts(excluded_past_end=1)
            if n == 12
            else BookClaimCounts(cases=1, successes=1)
        )


@pytest.mark.parametrize("side", SIDES)
def test_b_hold_rejects_a_raw_return_before_delayed_readiness(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = [*ROWS, QUIET, QUIET]
    pivots = (*TRIPLE[:2], ("short", 5, 12))
    _, detection = injected_detection(monkeypatch, rows, side, pivots=pivots)
    result = family._hold_population(_prepared(detection))
    assert result.single.pooled == result.multi.pooled == BookClaimCounts()


@pytest.mark.parametrize("side", SIDES)
def test_b_hold_applies_the_window_to_the_return_row(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    _, detection = injected_detection(monkeypatch, ROWS, side, pivots=TRIPLE)
    prepared = _prepared(detection)
    break_only = replace(prepared, window=_PlacementWindow(9, 11))
    return_only = replace(prepared, window=_PlacementWindow(11, 12))
    assert family._hold_population(break_only).single.pooled.cases == 0
    assert family._hold_population(return_only).single.pooled.cases == 1


def test_family_inputs_keep_b_v5_literal_and_hold_companion() -> None:
    source = annual_candles()
    result = build_batch2_quasimodo_inputs(source, root_seed=2026)
    assert tuple(item.hypothesis_id for item in result.inputs) == (C, B, D, E)
    assert result.root_seed == 2026
    assert result.inputs[1].book_claim == "not_applicable"
    assert result.claims.flip_hold.status == "inconclusive"
    assert all(
        item.baseline == Batch2BaselineEvidence(0, 0, False, True)
        for item in result.inputs
    )
    verdicts = batch2_verdicts(source, family_with(*result.inputs))
    assert tuple(verdict.hypothesis_id for verdict in verdicts[:4]) == (C, B, D, E)


def test_family_inputs_use_full_independent_runs_and_keep_source_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [*ROWS[:7], BREAK, FOLLOW, QUIET, (99, 100.45, 98.1, 99), QUIET]
    pivots = (*TRIPLE[:2], ("short", 5, 9))
    source, detection = injected_detection(monkeypatch, rows, "long", pivots=pivots)
    (pattern,) = detection.patterns
    assert pattern.cluster is not None
    result = build_batch2_quasimodo_inputs(source, root_seed=2026)
    flip = result.inputs[1]
    evidence = result.cards[1]
    assert len(flip.cost_x1) == 1 and flip.cost_x2 == ()
    assert flip.baseline.replicates == 2_000
    assert (evidence.placements_x1[0].fill_bar, evidence.placements_x2[0].fill_bar) == (
        10,
        None,
    )

    d_rows = _rows()
    d_rows[_E_ARM + 1] = (101, 102.5, 99.5, 101)
    d_detection = _prepare(monkeypatch, d_rows, "short")
    d_run = run_quasimodo(d_detection.candles, d_detection, hypothesis=D)
    (record,) = d_run.records
    assert isinstance(record, QuasimodoPriorHighRecord)
    (placement,) = _primary_placements(d_run)
    assert placement.origin.history_bar == _LOOKBACK < record.pattern.earliest_bar


@pytest.mark.parametrize("seed", [-1, True])
def test_family_seed_is_an_explicit_nonnegative_integer(seed: int) -> None:
    with pytest.raises(ValueError, match="root_seed.*nonnegative integer"):
        build_batch2_quasimodo_inputs(annual_candles(), root_seed=seed)
