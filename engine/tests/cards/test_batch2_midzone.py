"""H-046 batch-2 lifecycle, matched controls and independent claim populations."""

from collections.abc import Sequence
from dataclasses import replace
from math import inf, nextafter
from sys import float_info
from typing import cast

import numpy as np
import pytest
from engine.cards import (
    Batch2BaselineEvidence,
    Batch2BookClaimPart,
    BookClaimCounts,
    BookClaimPopulation,
    build_batch2_midzone_input,
    card_sim_config,
    midzone,
)
from engine.cards import _batch2_midzone as mz
from engine.cards._batch2_placement import (
    _credited_ids,
    _Placement,
    _PlacementOrigin,
    _PlacementWindow,
)
from engine.cards._swing import DOWN, UNDEFINED, UP, SwingSeries
from engine.cards.live_zones import ZoneCandidate
from engine.clock import build_h4
from engine.data import Candles
from engine.sim import CardIntent, CostModel, Direction, SimConfig, TradeRecord
from engine.sim.simulator import _Bar
from numpy.random import Generator, SeedSequence, default_rng
from numpy.typing import NDArray

from ._batch2_fixtures import (
    annual_candles,
    evaluate,
    passing_trades,
    raw_candles,
    supplied,
    trade,
    yearly_trades,
)
from ._fixtures import SIDES, Bar, candles
from .test_engulfing import bid_candles
from .test_midzone import (
    C2,
    LEG_END,
    REST,
    F,
    boundary_rows,
    selected,
    wilder_rows,
    with_atr,
)
from .test_midzone_run import planned_zone

SUBJECT = "H-046@R12"
QUIET: Bar = (99, 99.25, 98.75, 99)
TOUCH: Bar = (100, 100.25, 98.50, 100)
CLOCK_LABELS = (
    "2004-12-31T23",
    "2005-01-03T01",
    "2025-12-31T22",
    "2025-12-31T23",
    "2026-01-01T00",
    "2026-01-01T01",
)


def _execution(
    source: Candles,
    *,
    spread: float = 0,
    detection: midzone.MidzoneDetection | None = None,
    dates: NDArray[np.datetime64] | None = None,
) -> mz._Execution:
    if detection is None:
        detection = midzone.MidzoneDetection(source, np.full(len(source.ts), 2.0), ())
    if dates is None:
        dates = build_h4(source).session_dates
    config = card_sim_config(CostModel(spread, 0.15, 0, 0, 0, None))
    return mz._Execution(detection, dates, _PlacementWindow.from_dates(dates), config)


def _zone(
    card_id: int, row: int, bounds: tuple[float, float], *, side: Direction = "short"
) -> ZoneCandidate:
    return ZoneCandidate(
        bottom=bounds[0],
        top=bounds[1],
        side=side,
        form_bar=row,
        origin_bar=max(0, row - 11),
        setup_id=card_id,
    )


def _plan(
    card_id: int,
    row: int,
    bounds: tuple[float, float] = (100, 100.5),
    *,
    side: Direction = "short",
    target: float | None = None,
) -> mz._ControlPlan:
    zone = _zone(card_id, row, bounds, side=side)
    if side == "short":
        entry, stop = zone.bottom, zone.top + 0.05
        if target is None:
            target = entry - 5
    else:
        entry, stop = zone.top, zone.bottom - 0.05
        if target is None:
            target = entry + 5
    return mz._ControlPlan(
        zone,
        CardIntent(
            row, side, "limit", entry, stop, 0.01, target_price=target, pending_bars=50
        ),
    )


def _run_with_trades(
    execution: mz._Execution, trades: tuple[TradeRecord[CardIntent], ...]
) -> midzone.MidzoneRun:
    sim = mz._replay_controls(execution, ()).sim
    return midzone.MidzoneRun((), replace(sim, trades=trades))


def _resolved_body_groups(
    long: tuple[int, int], short: tuple[int, int]
) -> BookClaimPopulation:
    return BookClaimPopulation(BookClaimCounts(*long), BookClaimCounts(*short))


def test_builder_runs_detector_once_and_uses_card_presets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = bid_candles([*wilder_rows(), *([REST] * 8)], "short")
    detected = []
    primary_calls = []
    claim_costs = []
    baseline_costs = []
    real_detect = midzone.detect_midzone
    real_run = midzone.run_midzone

    def trace_detector(candles_: Candles) -> midzone.MidzoneDetection:
        assert candles_ is source
        result = real_detect(candles_)
        detected.append(result)
        return result

    def trace_run(
        candles_: Candles, detection: midzone.MidzoneDetection, *, config: SimConfig
    ) -> midzone.MidzoneRun:
        assert candles_ is source and detection is detected[0]
        report = real_run(candles_, detection, config=config)
        primary_calls.append(report)
        return report

    def baseline(
        execution: mz._Execution,
        primary: midzone.MidzoneRun,
        placements: Sequence[_Placement],
    ) -> Batch2BaselineEvidence:
        assert primary is primary_calls[0] and len(placements) == 1
        baseline_costs.append(execution.config.costs.spread_at(0))
        return Batch2BaselineEvidence(0, 0, blocked=True)

    def claims(
        execution: mz._Execution,
    ) -> tuple[Batch2BookClaimPart, Batch2BookClaimPart]:
        claim_costs.append(execution.config.costs.spread_at(0))
        return Batch2BookClaimPart("trend", "inconclusive"), Batch2BookClaimPart(
            "follow", "inconclusive"
        )

    monkeypatch.setattr(mz, "detect_midzone", trace_detector)
    monkeypatch.setattr(mz, "run_midzone", trace_run)
    monkeypatch.setattr(mz, "_baseline", baseline)
    monkeypatch.setattr(mz, "_book_claims", claims)
    item = build_batch2_midzone_input(source)
    assert len(detected) == 1 and len(primary_calls) == 2
    assert item.hypothesis_id == SUBJECT and item.twin_p is None
    assert item.cost_x1 is primary_calls[0].sim.trades
    assert item.cost_x2 is primary_calls[1].sim.trades
    x1, x2 = (run.sim.config for run in primary_calls)
    assert (x1.costs.spread_at(0), x1.costs.slippage, x1.costs.commission_per_lot) == (
        0.30,
        0.15,
        0,
    )
    assert (x2.costs.spread_at(0), x2.costs.slippage, x2.costs.commission_per_lot) == (
        0.60,
        0.30,
        0,
    )
    assert (
        x1.digits == x2.digits == 2 and x1.sizing_balance == x2.sizing_balance == 10_000
    )
    assert x1.lots.min_lot == x1.lots.lot_step == 0.01
    assert x1.gap_fill == "at_open" and x1.max_open == 1
    assert x1.costs.rollover is not None
    rollover = np.flatnonzero(x1.costs.rollover)
    assert len(rollover) == 1
    row = int(rollover[0])
    swap = -(0.075 * float(source.close[row]) * 100 / 365)
    assert x1.costs.swap_at(row, "long") == swap
    assert x2.costs.swap_at(row, "long") == 2 * swap
    assert x1.costs.swap_at(row, "short") == x2.costs.swap_at(row, "short") == 0
    assert primary_calls[0].sim.trades[0].intent.risk_fraction == 0.01
    assert baseline_costs == claim_costs == [0.30]


def test_family_routes_real_closes_by_fill_date_at_both_costs() -> None:
    source = raw_candles(CLOCK_LABELS)
    prior = trade(0, -50.0)
    early = trade(1, 2.0)
    late = trade(3, 4.0)
    late = replace(late, exits=(replace(late.exits[0], bar=4),))
    other = replace(early, exits=(replace(early.exits[0], reason="max_hold"),))
    after = trade(4, -50.0)
    report = evaluate(
        source,
        replace(
            supplied(SUBJECT),
            cost_x1=(prior, early, late, other, after),
            cost_x2=(prior, late, other, after),
        ),
    )
    assert (report.sample.n, report.sample.m) == (2, 3.0)
    assert (report.cost_stress.n, report.cost_stress.m) == (1, 4.0)
    assert report.yearly.recent_years.n == 1


@pytest.mark.parametrize("cost", (1, 2))
def test_builder_rejects_nonfinite_trade_even_outside_window(
    monkeypatch: pytest.MonkeyPatch, cost: int
) -> None:
    source = raw_candles(CLOCK_LABELS)
    execution = _execution(source)
    bad = _run_with_trades(execution, (trade(0, inf),))
    empty = _run_with_trades(execution, ())
    runs = iter((bad, empty) if cost == 1 else (empty, bad))
    monkeypatch.setattr(mz, "run_midzone", lambda *_args, **_kwargs: next(runs))
    with pytest.raises(
        ValueError, match=rf"{SUBJECT}: ×{cost} trade with fill bar 0.*non-finite"
    ):
        build_batch2_midzone_input(source)


@pytest.mark.parametrize(
    ("returns", "status"),
    (
        ([], "inconclusive"),
        ([-1.0], "fail"),
        ([1.0] * 99, "inconclusive"),
        ([1.0] * 100, "pass"),
        ([1.0] * 99 + [-98.0], "inconclusive"),
    ),
)
def test_family_uses_sample_floor_deviation_and_yearly_worst_of(
    returns: list[float], status: str
) -> None:
    source = annual_candles()
    item = supplied(SUBJECT)
    sample = evaluate(
        source, replace(item, cost_x1=yearly_trades(source, {2024: returns}))
    )
    assert sample.sample.status == status
    balanced_years = {
        year: [1.0 if year < 2017 else -1.0] * 10 for year in range(2011, 2021)
    }
    recent_pool = {2023: [1.0] * 5, 2024: [1.0] * 4, 2025: [1.0]}
    payload = yearly_trades(source, balanced_years | recent_pool)
    yearly = evaluate(source, replace(item, cost_x1=payload)).yearly
    assert (yearly.qualifying_years.qualifying, yearly.qualifying_years.positive) == (
        10,
        6,
    )
    assert (
        yearly.qualifying_years.status
        == yearly.recent_years.status
        == yearly.status
        == "pass"
    )
    exactly_eight = {year: [1.0] * 10 for year in range(2012, 2020)}
    at_floor = evaluate(
        source,
        replace(item, cost_x1=yearly_trades(source, exactly_eight | recent_pool)),
    )
    assert at_floor.yearly.status == "pass"
    short_years = yearly_trades(source, {2023: [-1.0] * 10})
    worst = evaluate(source, replace(item, cost_x1=short_years)).yearly
    assert (worst.qualifying_years.status, worst.recent_years.status, worst.status) == (
        "inconclusive",
        "fail",
        "fail",
    )


def test_sample_precision_uses_sample_deviation_at_threshold() -> None:
    source = annual_candles()
    item = supplied(SUBJECT)
    # At mean one, the population variance meets the threshold exactly.
    # Dividing by n - 1 makes the sample variance larger.
    at_population_boundary = yearly_trades(source, {2024: [6.0, -4.0] * 50})
    within_sample_boundary = yearly_trades(source, {2024: [5.9, -3.9] * 50})
    assert (
        evaluate(source, replace(item, cost_x1=at_population_boundary)).sample.status
        == "inconclusive"
    )
    assert (
        evaluate(source, replace(item, cost_x1=within_sample_boundary)).sample.status
        == "pass"
    )


@pytest.mark.parametrize(
    ("submission", "fill", "expected"),
    (
        (0, None, False),
        (0, 1, True),
        (2, None, True),
        (2, 3, True),
        (2, 4, False),
        (4, None, False),
    ),
)
def test_replay_credits_fill_or_original_submission_once_across_et_cutoffs(
    submission: int, fill: int | None, expected: bool
) -> None:
    bars = [QUIET] * len(CLOCK_LABELS)
    if fill is not None:
        bars[fill] = TOUCH
    execution = _execution(raw_candles(CLOCK_LABELS, bars))
    replay = mz._replay_controls(execution, (_plan(16, submission, target=98.9),))
    (placement,) = replay.placements
    assert (placement.setup_id, placement.origin.card_id) == (0, 16)
    assert (placement.submission_bar, placement.fill_bar) == (submission, fill)
    assert replay.credits == (frozenset(), frozenset({16} if expected else ()))
    if fill is None and submission == 2:
        assert [
            (e.bar, e.setup_id) for e in replay.sim.events if e.kind == "replaced"
        ] == [(3, 0)]


def test_placement_date_contains_exact_lower_cutoff_and_excludes_upper_cutoff() -> None:
    dates = np.array(
        ["2004-12-31", "2005-01-01", "2025-12-31", "2026-01-01"], dtype="datetime64[D]"
    )
    placements = tuple(
        _Placement(row, _PlacementOrigin(row, "short", 0), row)
        for row in range(len(dates))
    )
    assert _credited_ids(placements, _PlacementWindow.from_dates(dates)) == (
        frozenset(),
        frozenset({1, 2}),
    )


def test_primary_placements_join_open_fills_and_exclude_unarmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [*boundary_rows(), TOUCH, REST]
    source, detection = with_atr(monkeypatch, rows, "short")
    short = selected(detection)
    long = planned_zone(short, F, "long", (98, 99, 101))
    long = replace(long, pair=replace(long.pair, c1_bar=C2 - 2, c2_bar=C2 - 1))
    later = planned_zone(short, F + 1, "short", (100, 101, 95))
    detection = replace(detection, observations=(short, long, later))
    execution = _execution(source, detection=detection)
    primary = midzone.run_midzone(source, detection, config=execution.config)
    assert not primary.sim.trades and len(primary.sim.open_at_end) == 1
    (placement,) = mz._primary_placements(primary)
    assert (placement.setup_id, placement.origin.card_id, placement.origin.side) == (
        2,
        C2 + 1,
        "short",
    )
    assert (placement.submission_bar, placement.fill_bar) == (F + 1, F + 2)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("signed", (False, True))
def test_profiles_use_follow_atr_and_preserve_signed_mirrored_distances(
    monkeypatch: pytest.MonkeyPatch, side: Direction, signed: bool
) -> None:
    source, detection = with_atr(monkeypatch, boundary_rows(), side)
    run = midzone.run_midzone(source, detection)
    (placement,) = mz._primary_placements(run)
    record = next(r for r in run.records if r.observation.pair.c2_bar == C2)
    observation = record.observation
    follow = observation.follow
    assert follow is not None
    follow = replace(follow, atr=4)
    if signed:
        if side == "short":
            follow = replace(follow, close=104.25, low=103.25, high=105.25)
        else:
            follow = replace(follow, close=-104.25, low=-105.25, high=-103.25)
    profile = mz._profile(
        replace(record, observation=replace(observation, follow=follow)), placement
    )
    assert profile == mz._Profile(
        C2, side, -1.0 if signed else 0.4375, 0.25, -0.25 if signed else 0.9375
    )


def _set_states(monkeypatch: pytest.MonkeyPatch, states: Sequence[int]) -> None:
    monkeypatch.setattr(
        mz,
        "swing_series",
        lambda *_: SwingSeries(
            np.array(states, dtype=np.int8),
            np.zeros(len(states), dtype=np.bool_),
            (),
            (),
        ),
    )


def test_anchor_pool_uses_post_close_state_range_and_observed_calendar_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [QUIET] * 70
    rows[14] = (99, 99, 99, 99)
    source = candles(rows)
    dates = np.array(
        ["2004-12-31"] * 62 + ["2005-01-01"] * 6 + ["2026-01-01"] * 2,
        dtype="datetime64[D]",
    )
    execution = _execution(source, dates=dates)
    execution.detection.atr_values[[15, 16, 17]] = (0, inf, np.nan)
    states = [DOWN] * len(rows)
    states[13] = UP
    states[18] = UNDEFINED
    _set_states(monkeypatch, states)
    anchors = mz._side_anchors(execution)
    assert tuple(anchors["short"].rows) == (12, *range(19, 68))
    assert tuple(anchors["long"].rows) == (13,)
    inside = replace(execution, window=_PlacementWindow(0, len(rows)))
    assert tuple(mz._side_anchors(inside)["short"].rows)[-1] == len(rows) - 2
    empty = replace(execution, window=_PlacementWindow(62, 62))
    assert not len(mz._side_anchors(empty)["short"].rows)


@pytest.mark.parametrize("side", SIDES)
def test_leg_screen_includes_twelve_rows_and_equality_at_anchor_atr(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    source = bid_candles([(101, 104, 100, 101), *([(101, 102, 100, 101)] * 13)], side)
    execution = _execution(source)
    _set_states(monkeypatch, [DOWN if side == "short" else UP] * len(source.ts))
    anchors = mz._side_anchors(execution)[side]
    assert tuple(anchors.rows) == (11, 12)
    assert tuple(anchors.leg_sizes) == (4, 2)
    pool = mz._match_anchors(
        mz._Profile(7, side, 0, 0, 2), anchors, execution.detection.atr_values
    )
    assert tuple(pool.rows) == (11,)
    assert tuple(pool.far_edges) == ((104 if side == "short" else -104),)


@pytest.mark.parametrize("side", SIDES)
def test_control_band_uses_raw_ordered_arithmetic_and_strict_far_edge(
    side: Direction,
) -> None:
    short = side == "short"
    sign = 1 if short else -1
    profile = mz._Profile(10, side, 0.005, 0.125, 0)
    near, far = 99.125 + 0.005 * 2, (99.125 + 0.005 * 2) + 0.125 * 2
    assert mz._raw_band(profile, sign * 99.125, 2, sign * far) is None
    assert mz._raw_band(profile, sign * 99.125, 2, sign * nextafter(far, inf)) == (
        (near, far) if short else (-far, -near)
    )
    ordered = replace(profile, offset_atr=1, width_atr=1)
    assert (
        mz._raw_band(ordered, sign * 1e16, 1, sign * (1e16 + 4)) == (sign * 1e16,) * 2
    )
    assert (
        mz._raw_band(replace(profile, width_atr=inf), sign * 99, 2, sign * 101) is None
    )


@pytest.mark.parametrize("side", SIDES)
def test_clearance_checks_closed_bands_on_both_sides(side: Direction) -> None:
    band = (100.0, 101.0)
    assert mz._clears_primary(
        band, 1, (_zone(0, 0, (98, 99), side=side), _zone(1, 0, (102, 103), side=side))
    )
    assert not mz._clears_primary(band, 1, (_zone(0, 0, (101.5, 102), side=side),))
    assert not mz._clears_primary(band, 1, (_zone(0, 0, (101, 102), side=side),))
    assert not mz._clears_primary(band, 1, (_zone(0, 0, (100.25, 100.75), side=side),))


@pytest.mark.parametrize("end", (F + 1, F + 50))
def test_primary_snapshot_includes_formations_excludes_terminals_at_same_close(
    monkeypatch: pytest.MonkeyPatch, end: int
) -> None:
    rows = [*boundary_rows()[: F + 1], *([REST] * (end - F + 2))]
    if end == F + 1:
        rows[end] = TOUCH
    source, detection = with_atr(monkeypatch, rows, "short")
    first = selected(detection)
    new = planned_zone(first, end, "short", (100.25, 101.25, 95))
    blocked = planned_zone(first, end + 1, "short", (100.25, 101.25, 95))
    detection = replace(detection, observations=(first, new, blocked))
    execution = _execution(source, detection=detection)
    run = midzone.run_midzone(source, detection, config=execution.config)
    live = mz._primary_live_zones(run, len(source.ts))
    assert [zone.setup_id for zone in live[F]] == [C2]
    assert [zone.setup_id for zone in live[end - 1]] == [C2]
    assert [zone.setup_id for zone in live[end]] == [end - 1]
    assert [zone.setup_id for zone in live[end + 1]] == [end - 1]


@pytest.mark.parametrize("side", SIDES)
def test_control_plan_rejects_opposite_live_primary_zone(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    anchor = F + 1
    primary_side: Direction = "long" if side == "short" else "short"
    source, detection = with_atr(
        monkeypatch, [*boundary_rows(), REST], primary_side, {anchor: 2.0}
    )
    execution = _execution(source, detection=detection)
    primary = midzone.run_midzone(source, detection, config=execution.config)
    live = mz._primary_live_zones(primary, len(source.ts))
    assert [zone.side for zone in live[anchor]] == [primary_side]

    # The raw bands are disjoint with a 1-unit gap against an ATR of 2.
    profile = mz._Profile(20, side, -0.125, 0.25, 0)
    far_edge = float(source.high[F] if side == "short" else source.low[F])
    assert mz._control_plan(execution, profile, anchor, far_edge, {}) is not None
    assert mz._control_plan(execution, profile, anchor, far_edge, live) is None


def test_joint_replay_blocks_full_same_side_overlap_and_retires_on_terminal() -> None:
    execution = _execution(candles([QUIET, QUIET, TOUCH, QUIET, QUIET]))
    earlier = _plan(1, 0, (100, 102), target=98.75)
    blocked = _plan(2, 1, (102, 103))
    new = _plan(3, 2, (102, 103))
    opposite = _plan(4, 3, (102, 103), side="long")
    replay = mz._replay_controls(execution, (opposite, new, blocked, earlier))
    assert [p.origin.card_id for p in replay.placements] == [1, 3, 4]
    assert [(p.submission_bar, p.fill_bar) for p in replay.placements] == [
        (0, 2),
        (2, None),
        (3, 4),
    ]


@pytest.mark.parametrize("side", SIDES)
def test_joint_target_replaces_raw_extremes_until_the_bar_before_fill(
    side: Direction,
) -> None:
    tiny = nextafter(98.5, -inf)
    sign = 1 if side == "short" else -1
    source = bid_candles(
        [
            (99, 99.5, 98.5, 99),
            (99, 99.5, tiny, 99),
            (99, 99.5, 98.49, 99),
            (99, 99.5, 98.49, 99),
            (100, 100.25, 97, 100),
        ],
        side,
    )
    band = (100.25, 101.25) if side == "short" else (-101.25, -100.25)
    replay = mz._replay_controls(
        _execution(source), (_plan(12, 0, band, side=side, target=sign * 98.5),)
    )
    assert [(e.kind, e.bar, e.setup_id) for e in replay.sim.events] == [
        ("placed", 0, 0),
        ("replaced", 1, 0),
        ("replaced", 2, 0),
        ("filled", 4, 0),
        ("closed", 4, 0),
    ]
    (closed,) = replay.sim.trades
    assert closed.intent.target_price == sign * 98.49
    assert closed.intent.pending_bars == 48


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("improve", (False, True))
def test_control_geometry_is_raw_and_grid_validity_is_deferred(
    side: Direction, improve: bool
) -> None:
    rows = [(100.005, 100.02, 100.002, 100.005)]
    if improve:
        rows.append((99.99, 99.99, 99.98, 99.99))
    rows.append((100, 100.00, 99.95, 100))
    execution = _execution(bid_candles(rows, side))
    level = 100.009 if side == "short" else -100.009
    zone = _zone(20, 0, (level, level), side=side)
    intent = mz._control_intent(execution.candles, zone, 2)
    assert intent is not None
    assert intent.target_price == (100.002 if side == "short" else -100.002)
    replay = mz._replay_controls(execution, (mz._ControlPlan(zone, intent),))
    assert replay.placements[0].fill_bar == (2 if improve else None)
    assert tuple(event.kind for event in replay.sim.setup_outcomes) == (
        ("filled",) if improve else ("rejected",)
    )
    flat = _zone(20, 0, (intent.target_price, intent.target_price), side=side)
    assert mz._control_intent(execution.candles, flat, 2) is None


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("improve", (False, True), ids=("same-tick", "improved"))
def test_control_keeps_subtick_reward_until_first_touch(
    side: Direction, improve: bool
) -> None:
    entry = 100.0
    target = nextafter(entry, -inf)
    anchor = 11
    rows = [QUIET] * anchor + [(entry, 101.0, target, entry)]
    if improve:
        rows.append((99.99, 99.99, 99.98, 99.99))
    rows.append(TOUCH)
    execution = _execution(bid_candles(rows, side))
    sign = 1 if side == "short" else -1
    profile = mz._Profile(20, side, 0, 0.25, 0)
    plan = mz._control_plan(execution, profile, anchor, sign * 101.0, {})
    assert plan is not None
    assert (plan.intent.entry_level, plan.intent.target_price) == (
        sign * entry,
        sign * target,
    )

    replay = mz._replay_controls(execution, (plan,))
    (outcome,) = replay.sim.setup_outcomes
    assert outcome.bar == len(rows) - 1
    if improve:
        assert outcome.kind == "filled"
        (closed,) = replay.sim.trades
        assert closed.intent.target_price == sign * 99.98
    else:
        assert (outcome.kind, outcome.reason) == ("rejected", "gap_invalid")


def test_control_replay_rejects_nonfinite_return_before_window() -> None:
    source = raw_candles(
        ("2004-12-31T21", "2004-12-31T22", *CLOCK_LABELS[:2]),
        (QUIET, TOUCH, (100.75, 101, 99, 100.75), QUIET),
    )
    execution = _execution(source)
    plans = (_plan(16, 0, target=95),)
    (closed,) = mz._replay_controls(execution, plans).sim.trades
    assert (closed.fill_bar, closed.exits[-1].bar, closed.exits[-1].reason) == (
        1,
        2,
        "sl",
    )
    assert closed.fill_bar < execution.window.first
    assert closed.initial_lot > 1

    # The finite per-lot commission overflows only when the position closes.
    costs = replace(execution.config.costs, commission_per_lot=float_info.max)
    overflow = replace(execution, config=replace(execution.config, costs=costs))
    with pytest.raises(
        ValueError, match=rf"{SUBJECT}: ×1 control trade with fill bar 1.*non-finite"
    ):
        mz._replay_controls(overflow, plans)


@pytest.mark.parametrize("touch_final", (False, True))
def test_joint_replay_keeps_final_eligible_touch_and_no_close_cancel(
    touch_final: bool,
) -> None:
    rows = [QUIET] + [(99.8, 100.2, 99.7, 99.7)] * 50
    hit = (99.8, 102, 99.6, 99.8)
    rows[50] = hit if touch_final else rows[50]
    rows.append(hit)
    replay = mz._replay_controls(
        _execution(candles(rows), spread=0.4),
        (_plan(1, 0, (99.75, 100), side="long", target=101),),
    )
    (terminal,) = replay.sim.setup_outcomes
    assert (terminal.kind, terminal.bar) == ("filled" if touch_final else "expired", 50)
    assert [
        (e.kind, e.bar)
        for e in replay.sim.events
        if e.kind in ("cancelled", "replaced")
    ] == []


def test_joint_replay_uses_t1_t2_nearest_and_stop_first() -> None:
    two_sides = (_plan(1, 0), _plan(2, 0, (97, 98), side="long"))
    source = candles([QUIET, QUIET, (101.75, 102.6, 94, 101), QUIET])
    execution = _execution(source)
    t1 = mz._replay_controls(execution, two_sides)
    assert not t1.placements and [e.kind for e in t1.sim.setup_outcomes] == [
        "both_sides",
        "both_sides",
    ]
    late_buy = _plan(2, 1, (97, 98), side="long")
    t2 = mz._replay_controls(execution, (two_sides[0], late_buy))
    assert len(t2.placements) == 2 and [e.kind for e in t2.sim.setup_outcomes] == [
        "both_sides",
        "both_sides",
    ]
    nearer = _plan(3, 1, (102, 102.25))
    nearest = mz._replay_controls(execution, (two_sides[0], nearer))
    (closed,) = nearest.sim.trades
    assert (closed.setup_id, closed.fill_bar, closed.entry_price) == (1, 2, 102)
    assert (closed.exits[0].reason, closed.exits[0].price) == (
        "sl",
        closed.initial_stop,
    )

    busy_source = candles([QUIET, TOUCH, (101, 103, 97, 101), QUIET])
    busy = mz._replay_controls(_execution(busy_source), (two_sides[0], late_buy))
    assert [(e.kind, e.bar) for e in busy.sim.setup_outcomes] == [
        ("filled", 1),
        ("skipped_busy", 2),
    ]
    assert busy.sim.trades[0].exits[0].bar == 2


def test_joint_replay_uses_replace_priority_and_rejection_fallback() -> None:
    priority_source = candles(
        [QUIET, QUIET, (99, 99.25, 98, 99), (101, 102.1, 97, 101)]
    )
    first = _plan(5, 0, (100, 100.25), target=98.5)
    second = _plan(6, 1, (102, 102.25), target=96)
    priority = mz._replay_controls(_execution(priority_source), (first, second))
    assert [
        (e.kind, e.bar, e.setup_id)
        for e in priority.sim.events
        if e.kind in ("replaced", "filled")
    ] == [("replaced", 2, 0), ("filled", 3, 1)]
    assert [p.submission_bar for p in priority.placements] == [0, 1]

    rejected = _plan(9, 1, (100.009, 100.03), target=100.002)
    winner = _plan(8, 0, (101, 101.15))
    fallback_source = candles([QUIET, QUIET, (100.1, 101.4, 99, 101)])
    fallback = mz._replay_controls(_execution(fallback_source), (winner, rejected))
    assert [
        (e.kind, e.setup_id)
        for e in fallback.sim.events
        if e.kind in ("rejected", "filled")
    ] == [("rejected", 1), ("filled", 0)]


def _pool(card_id: int, side: Direction, rows: Sequence[int]) -> mz._MatchedAnchors:
    return mz._MatchedAnchors(
        mz._Profile(card_id, side, 0, 0, 0),
        np.array(rows, dtype=np.intp),
        np.full(len(rows), 110.0),
    )


class _FirstDraw:
    def integers(self, high: int) -> int:
        assert high > 0
        return 0


@pytest.mark.parametrize("accept_last", (False, True))
def test_draw_reserves_failed_anchors_across_profiles_and_stops_at_attempt_100(
    monkeypatch: pytest.MonkeyPatch, accept_last: bool
) -> None:
    execution = _execution(candles([QUIET] * 126))
    state = mz._DrawState(cast(Generator, _FirstDraw()), np.zeros(126, dtype=np.bool_))
    tried = []

    def plan(
        context: mz._Execution,
        profile: mz._Profile,
        row: int,
        edge: float,
        live: mz._LiveZones,
    ) -> mz._ControlPlan | None:
        assert context is execution
        tried.append(row)
        if len(tried) == 100 and accept_last:
            return _plan(profile.card_id, row)
        return None

    monkeypatch.setattr(mz, "_control_plan", plan)
    first = mz._draw_control(execution, _pool(1, "long", range(11, 112)), {}, state)
    assert first.attempts == len(set(tried)) == 100
    assert (first.plan is not None) == accept_last
    assert set(np.flatnonzero(state.used)) == set(tried)
    (unused,) = set(range(11, 112)) - set(tried)
    second = mz._draw_control(execution, _pool(2, "short", range(11, 112)), {}, state)
    assert second.attempts == 1 and tried[-1] == unused


def test_credited_profiles_are_sorted_long_first_by_c2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, detection = with_atr(
        monkeypatch, [*boundary_rows(), REST, REST, REST], "short"
    )
    template = selected(detection)
    choices = (
        planned_zone(template, F + 3, "long", (95, 96, 105)),
        planned_zone(template, F + 1, "long", (90, 91, 105)),
        planned_zone(template, F + 2, "short", (103, 104, 95)),
        planned_zone(template, F, "short", (100, 101, 95)),
    )
    detection = replace(detection, observations=choices)
    execution = _execution(source, detection=detection)
    run = midzone.run_midzone(source, detection, config=execution.config)
    placements = mz._primary_placements(run)
    profiles = mz._credited_profiles(placements[::-1], run, execution.window)
    assert [(p.side, p.card_id) for p in profiles] == [
        ("long", F),
        ("long", F + 2),
        ("short", F - 1),
        ("short", F + 1),
    ]


def test_baseline_uses_all_child_rngs_in_order_and_resets_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execution = _execution(candles([QUIET] * 15))
    primary = _run_with_trades(execution, (trade(2, 1.0),))
    profile = mz._Profile(20, "short", 0, 0, 0)
    anchors = mz._SideAnchors(np.array([11, 12]), np.ones(2), np.ones(2))
    drawn = []

    def plan(*args: object) -> mz._ControlPlan:
        row = cast(int, args[2])
        drawn.append(row)
        return _plan(profile.card_id, row)

    empty = replace(primary.sim, trades=())
    replay = mz._ControlReplay(empty, (), (frozenset(), frozenset({profile.card_id})))
    monkeypatch.setattr(mz, "_credited_profiles", lambda *_: (profile,))
    monkeypatch.setattr(mz, "_side_anchors", lambda *_: {"short": anchors})
    monkeypatch.setattr(mz, "_control_plan", plan)
    monkeypatch.setattr(mz, "_replay_draws", lambda *_: replay)
    evidence = mz._baseline(execution, primary, ())
    expected = [
        11 + int(default_rng(child).integers(2))
        for child in SeedSequence(2026).spawn(2000)
    ]
    assert drawn == expected
    assert evidence == Batch2BaselineEvidence(2000, 2000)


def test_replica_replenishes_once_only_for_lost_profiles_with_remaining_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execution = _execution(candles([QUIET] * 18))
    picks = {11: (100, 102), 12: (102, 103), 15: (110, 111)}
    trace = []
    bundles = []
    original_draw = mz._draw_control
    original_replay = mz._replay_draws

    def plan(*args: object) -> mz._ControlPlan:
        profile = cast(mz._Profile, args[1])
        row = cast(int, args[2])
        return _plan(profile.card_id, row, picks[row])

    def draw(
        context: mz._Execution,
        pool: mz._MatchedAnchors,
        live: mz._LiveZones,
        state: mz._DrawState,
        attempts: int = 0,
    ) -> mz._Draw:
        trace.append(
            (
                pool.profile.card_id,
                attempts,
                tuple(map(int, np.flatnonzero(state.used))),
            )
        )
        return original_draw(context, pool, live, state, attempts)

    def replay(context: mz._Execution, draws: Sequence[mz._Draw]) -> mz._ControlReplay:
        bundles.append(tuple(draw.plan for draw in draws))
        return original_replay(context, draws)

    monkeypatch.setattr(mz, "_control_plan", plan)
    monkeypatch.setattr(mz, "_draw_control", draw)
    monkeypatch.setattr(mz, "_replay_draws", replay)
    pools = (_pool(1, "short", (11,)), _pool(2, "short", (12, 15)))
    result = mz._replica(execution, pools, {}, cast(Generator, _FirstDraw()))
    assert result is not None and result.credits == (frozenset(), frozenset({1, 2}))
    assert trace == [(1, 0, ()), (2, 0, (11,)), (2, 1, (11, 12))]
    assert len(bundles) == 2 and bundles[0][0] is bundles[1][0]
    assert [p.submission_bar for p in result.placements] == [11, 15]


@pytest.mark.parametrize("cap_drop", (False, True))
def test_replica_cap_drop_is_short_and_second_replay_must_be_complete(
    monkeypatch: pytest.MonkeyPatch, cap_drop: bool
) -> None:
    execution = _execution(candles([QUIET] * 20))
    replay = mz._replay_controls(execution, ())
    credits = iter(({1}, {2}))
    calls = []

    def plan(*args: object) -> mz._ControlPlan | None:
        profile = cast(mz._Profile, args[1])
        row = cast(int, args[2])
        if cap_drop and profile.card_id == 2:
            return None
        return _plan(profile.card_id, row)

    def replay_draws(_: mz._Execution, draws: Sequence[mz._Draw]) -> mz._ControlReplay:
        calls.append(len(draws))
        return replace(replay, credits=(frozenset(), frozenset(next(credits))))

    monkeypatch.setattr(mz, "_control_plan", plan)
    monkeypatch.setattr(mz, "_replay_draws", replay_draws)
    pools = (_pool(1, "short", (11,)), _pool(2, "short", (12, 13)))
    assert mz._replica(execution, pools, {}, cast(Generator, _FirstDraw())) is None
    assert calls == ([2] if cap_drop else [2, 2])


def test_empty_sample_skips_draws_and_real_shortage_keeps_completed_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execution = _execution(candles([QUIET] * 14))
    empty = _run_with_trades(execution, ())
    scored = _run_with_trades(execution, (trade(1, 1.0),))
    repl = mz._ControlReplay(scored.sim, (), (frozenset(), frozenset()))
    outcomes = iter((repl, None))
    invocations = []

    def replica(*_: object) -> mz._ControlReplay | None:
        invocations.append(True)
        return next(outcomes)

    monkeypatch.setattr(mz, "_replica", replica)
    assert mz._baseline(execution, empty, ()) == Batch2BaselineEvidence(
        0, 0, inconclusive=True
    )
    assert not invocations
    assert mz._baseline(execution, scored, ()) == Batch2BaselineEvidence(
        1, 1, blocked=True
    )
    assert len(invocations) == 2


def test_empty_sample_with_credited_placement_skips_anchor_screening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, detection = with_atr(monkeypatch, boundary_rows(), "short")
    execution = _execution(source, detection=detection)
    primary = midzone.run_midzone(source, detection, config=execution.config)
    assert not primary.sim.trades
    placements = mz._primary_placements(primary)
    assert _credited_ids(placements, execution.window) == (frozenset(), frozenset({C2}))

    def unexpected_screen(_: mz._Execution) -> None:
        pytest.fail("Anchor screening ran with empty V1 and a credited placement")

    monkeypatch.setattr(mz, "_side_anchors", unexpected_screen)
    assert mz._baseline(execution, primary, placements) == Batch2BaselineEvidence(
        0, 0, blocked=False, inconclusive=True
    )


@pytest.mark.parametrize("spread", (0.30, 0.60))
def test_scoring_fill_without_eligible_original_placement_raises(
    monkeypatch: pytest.MonkeyPatch,
    spread: float,
) -> None:
    source = bid_candles(wilder_rows(), "short")
    original = mz._primary_placements

    def without_placement(run: midzone.MidzoneRun) -> tuple[_Placement, ...]:
        return () if run.sim.config.costs.spread_at(0) == spread else original(run)

    monkeypatch.setattr(mz, "_primary_placements", without_placement)
    with pytest.raises(
        ValueError, match="fill at row .* has no eligible original placement"
    ):
        build_batch2_midzone_input(source)


def test_baseline_compares_exact_scores_counts_ties_and_empty_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execution = _execution(candles([QUIET] * 14))
    just_above = nextafter(1.0, inf)
    primary = _run_with_trades(execution, (trade(1, just_above), trade(2, 1.0)))
    samples = (
        (trade(1, 1.0), trade(2, 1.0)),
        (trade(1, 1.0), trade(2, just_above)),
        (),
    )
    replay = iter(
        mz._ControlReplay(
            replace(primary.sim, trades=trades), (), (frozenset(), frozenset())
        )
        for trades in samples
    )
    monkeypatch.setattr(mz, "_BASELINE_REPLICATES", 3)
    monkeypatch.setattr(mz, "_replica", lambda *_: next(replay))
    assert mz._baseline(execution, primary, ()) == Batch2BaselineEvidence(2, 3)


def test_family_receives_baseline_evidence_without_reweighting_stress() -> None:
    source = annual_candles()
    item = replace(supplied(SUBJECT), cost_x1=passing_trades(source))
    original = evaluate(source, item)
    stress = evaluate(
        source, replace(item, cost_x2=yearly_trades(source, {2024: [-1.0] * 20}))
    )
    assert original.holm.p_used == pytest.approx(1 / 2001)
    assert original.holm.adjusted_p == pytest.approx(20 / 2001)
    assert stress.cost_stress.n == 20
    assert (stress.verdict, stress.deciding_checks, stress.holm) == (
        original.verdict,
        original.deciding_checks,
        original.holm,
    )
    nonpositive = replace(item, cost_x1=yearly_trades(source, {2024: [-1.0]}))
    assert evaluate(source, nonpositive).holm.p_used == pytest.approx(1 / 2001)
    blocked = replace(item, baseline=Batch2BaselineEvidence(0, 1, blocked=True))
    assert evaluate(source, blocked).holm.p_used == 1.0


@pytest.mark.parametrize("side", SIDES)
def test_strong_claim_cohort_reuses_detector_filters_and_post_follow_state(
    side: Direction,
) -> None:
    source = bid_candles(wilder_rows(), side)
    detection = midzone.detect_midzone(source)
    execution = _execution(source, detection=detection)
    candidates = mz._claim_zones(execution, "strong")
    assert set(candidates) == {C2}
    claim = candidates[C2]
    assert claim.zone.origin_bar == C2 - 11 and claim.zone.form_bar == F
    assert (claim.zone.bottom, claim.zone.top) == (
        (100, 100.125) if side == "short" else (-100.125, -100)
    )
    assert claim.trend == (DOWN if side == "short" else UP)
    assert claim.touch == F + 1


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("witness", ("leg", "c2", "width", "follow", "trend"))
def test_claim_cohort_uses_primary_pair_witnesses(
    monkeypatch: pytest.MonkeyPatch, side: Direction, witness: str
) -> None:
    values = {
        "leg": {F - 3: 2.125},
        "c2": {C2: 2.125},
        "width": {C2: 1.875},
        "follow": {F: 2.125},
        "trend": {},
    }
    source, detection = with_atr(monkeypatch, boundary_rows(), side, values[witness])
    original = selected(detection)
    follow = original.follow
    assert follow is not None
    if witness == "trend":
        original = replace(original, follow=replace(follow, trend=-follow.trend))
    execution = _execution(
        source, detection=replace(detection, observations=(original,))
    )
    assert (C2 in mz._claim_zones(execution, "strong")) == (witness == "trend")
    assert (C2 in mz._claim_zones(execution, "weak")) == (witness == "follow")


@pytest.mark.parametrize("side", SIDES)
def test_known_weak_claim_candidate_requires_common_leg_witness(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    source, detection = with_atr(
        monkeypatch, boundary_rows(), side, {LEG_END: 2.125, F: 2.125}
    )
    observation = selected(detection)
    assert observation.follow is not None and observation.follow.strength == "weak"
    assert observation.c2_marubozu and observation.width_valid
    assert observation.leg_in.valid is False
    execution = _execution(
        source, detection=replace(detection, observations=(observation,))
    )
    assert mz._claim_zones(execution, "weak") == {}


def _with_follow(
    observation: midzone.MidzoneObservation,
    strength: midzone.Strength,
    *,
    trend: int = DOWN,
    atr: float | None = 2.0,
) -> midzone.MidzoneObservation:
    assert observation.follow is not None
    return replace(
        observation,
        follow=replace(observation.follow, strength=strength, trend=trend, atr=atr),
    )


def test_claim_cohorts_exclude_unknown_keep_undefined_and_form_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [*boundary_rows(), REST, REST, REST, (100, 101, 98.5, 100), *([REST] * 199)]
    source, detection = with_atr(monkeypatch, rows, "short")
    template = selected(detection)
    strong = planned_zone(template, F, "short", (100.25, 101.25, 95))
    weak = _with_follow(
        planned_zone(template, F + 1, "short", (100.5, 101.5, 95)), "weak"
    )
    undefined = _with_follow(
        planned_zone(template, F + 2, "short", (100, 100.125, 95)),
        "weak",
        trend=UNDEFINED,
    )
    unobserved = replace(
        planned_zone(template, F + 3, "short", (101, 101.25, 95)), follow=None
    )
    missing_atr = _with_follow(
        planned_zone(template, F + 4, "short", (101, 101.25, 95)), "weak", atr=None
    )
    unknown = _with_follow(
        planned_zone(template, F + 5, "short", (100, 100.25, 95)), "unknown"
    )
    observations = (strong, weak, undefined, unobserved, missing_atr, unknown)
    execution = _execution(
        source, detection=replace(detection, observations=observations)
    )
    assert set(mz._claim_zones(execution, "weak")) == {F, F + 1}
    strong_fills = tuple(mz._cohort_fills(execution, "strong"))
    weak_fills = tuple(mz._cohort_fills(execution, "weak"))
    assert [(fill.row, mz._trend_group(fill)) for fill in strong_fills] == [
        (F + 5, "with_trend")
    ]
    assert [(fill.row, mz._trend_group(fill)) for fill in weak_fills] == [
        (F + 5, "with_trend"),
        (F + 5, "unclassified"),
    ]
    trend, follow = mz._book_claims(execution)
    assert dict(trend.evidence)["counter_trend_short_cases"] == 0
    assert (
        dict(follow.evidence)["strong_short_cases"]
        == dict(follow.evidence)["weak_short_cases"]
        == 1
    )
    assert dict(follow.evidence)["weak_unclassified_short_cases"] == 1


def test_claim_first_touches_are_independent_and_use_raw_physical_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [*boundary_rows(), REST, REST, (101, 103, 98.5, 101), (101, 103, 98.5, 101)]
    source, detection = with_atr(monkeypatch, rows, "short")
    template = selected(detection)
    first = planned_zone(template, F, "short", (100, 101, 95))
    blocked = planned_zone(template, F + 1, "short", (101, 101.25, 95))
    independent = planned_zone(template, F + 2, "short", (102, 103, 95))
    new = planned_zone(template, F + 4, "short", (101, 101.25, 95))
    execution = _execution(
        source,
        detection=replace(detection, observations=(first, blocked, independent, new)),
    )
    fills = tuple(mz._cohort_fills(execution, "strong"))
    assert [(fill.row, fill.entry) for fill in fills] == [
        (F + 4, 100),
        (F + 4, 102),
        (F + 5, 101),
    ]


@pytest.mark.parametrize("improved", (False, True))
def test_independent_rejected_touch_never_reenters(
    monkeypatch: pytest.MonkeyPatch, improved: bool
) -> None:
    waiting = (99.9, 99.99, 99.8, 99.9)
    returned = (100, 100, 99.95, 100)
    suffix = [waiting, returned] if improved else [returned]
    rows = [*boundary_rows()[: F + 1], *suffix, waiting, TOUCH]
    source, detection = with_atr(monkeypatch, rows, "short")
    observation = planned_zone(
        selected(detection), F, "short", (100.009, 100.03, 100.002)
    )
    execution = _execution(
        source, detection=replace(detection, observations=(observation,))
    )
    candidate = mz._claim_zones(execution, "strong")[C2]
    assert candidate.touch == (F + 2 if improved else F + 1)
    assert candidate.zone.end_bar == candidate.touch
    fills = tuple(mz._cohort_fills(execution, "strong"))
    assert [fill.row for fill in fills] == ([F + 2] if improved else [])


@pytest.mark.parametrize("at_life_end", (False, True))
def test_independent_first_return_includes_row_f_plus_50(
    monkeypatch: pytest.MonkeyPatch, at_life_end: bool
) -> None:
    rows = [*boundary_rows()[: F + 1], *([REST] * 50), TOUCH]
    if at_life_end:
        rows[F + 50] = TOUCH
    source, detection = with_atr(monkeypatch, rows, "short")
    observation = selected(detection)
    execution = _execution(
        source, detection=replace(detection, observations=(observation,))
    )
    zones = mz._claim_zones(execution, "strong")
    assert zones[C2].zone.end_bar == F + 50
    assert zones[C2].touch == (F + 50 if at_life_end else None)


def test_claim_census_requires_et_fill_and_complete_200_row_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    favorable: Bar = (100, 101, 100, 100)
    source = candles([favorable] * 204)
    dates = np.array(
        ["2004-12-31", "2005-01-01", *(["2025-12-31"] * 4), *(["2026-01-01"] * 198)],
        dtype="datetime64[D]",
    )
    execution = _execution(source, dates=dates)
    fills = (
        mz._ClaimFill(0, "long", 100, 99, UP),
        mz._ClaimFill(1, "long", 100, 99, UP),
        mz._ClaimFill(4, "long", 100, 99, DOWN),
        mz._ClaimFill(5, "long", 100, 99, DOWN),
        mz._ClaimFill(6, "long", 100, 99, UP),
    )
    touched = []
    original = mz._Execution.quote

    def quote(context: mz._Execution, row: int, *, ask: bool) -> _Bar:
        touched.append(row)
        return original(context, row, ask=ask)

    monkeypatch.setattr(mz._Execution, "quote", quote)
    monkeypatch.setattr(mz, "_cohort_fills", lambda *_: iter(fills))
    result = mz._claim_census(execution, "strong")
    assert result.with_trend.long == BookClaimCounts(cases=1, successes=1)
    assert result.counter_trend.long == BookClaimCounts(
        cases=1, successes=1, excluded_past_end=1
    )
    assert touched == [1, 4]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("trial", "outcome"),
    (
        ("s5", "s5"),
        ("stop", "failure"),
        ("fill", "success"),
        ("last", "success"),
        ("late", "failure"),
    ),
)
def test_symmetric_race_uses_executable_quotes_stop_first_and_last_row(
    side: Direction, trial: str, outcome: str
) -> None:
    if side == "long":
        entry, stop = 100.01, 99.99
        quiet = (100.01, 100.01, 100.01, 100.01)
        favorable = (100.01, 100.0251, 100.01, 100.01)
        adverse = (100.01, 100.01, 99.9949, 100.01)
        both = (100.01, 100.0251, 99.9949, 100.01)
    else:
        entry, stop = 100.01, 100.03
        quiet = (99.71, 99.71, 99.71, 99.71)
        favorable = (99.71, 99.71, 99.6949, 99.71)
        adverse = (99.71, 99.7251, 99.71, 99.71)
        both = (99.71, 99.7251, 99.6949, 99.71)
    bars = [quiet] * 201
    if trial == "s5":
        bars[0] = both
    elif trial == "stop":
        bars[0], bars[1] = adverse, favorable
    else:
        bars[{"fill": 0, "last": 199, "late": 200}[trial]] = favorable
    execution = _execution(candles(bars), spread=0.30)
    assert (
        mz._race_outcome(execution, mz._ClaimFill(0, side, entry, stop, UP)) == outcome
    )


def test_claim_comparison_pools_sides_requires_both_floors_and_is_strict() -> None:
    left = _resolved_body_groups((15, 15), (15, 0))
    right = _resolved_body_groups((1, 1), (29, 14))
    better = _resolved_body_groups((15, 15), (15, 1))
    thin = _resolved_body_groups((15, 15), (14, 14))
    comparisons = (
        (left, right, "fail"),
        (better, right, "pass"),
        (right, better, "fail"),
        (thin, right, "inconclusive"),
        (better, thin, "inconclusive"),
    )
    for first, second, status in comparisons:
        part = mz._claim_part("part", ("a", first), ("b", second))
        assert part.status == status
        assert dict(part.evidence) == {
            "a_long_cases": first.long.cases,
            "a_short_cases": first.short.cases,
            "b_long_cases": second.long.cases,
            "b_short_cases": second.short.cases,
            "a_long_s5": 0,
            "a_short_s5": 0,
            "b_long_s5": 0,
            "b_short_s5": 0,
            "a_long_excluded_past_end": 0,
            "a_short_excluded_past_end": 0,
            "b_long_excluded_past_end": 0,
            "b_short_excluded_past_end": 0,
        }


def test_builder_input_reaches_merged_family_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = candles([QUIET] * 15)
    empty = _resolved_body_groups((0, 0), (0, 0))
    strong = _resolved_body_groups((20, 10), (10, 5))
    weak = _resolved_body_groups((0, 0), (30, 16))
    claims = {
        "strong": mz._ClaimCensus(strong, empty, empty),
        "weak": mz._ClaimCensus(weak, empty, empty),
    }
    monkeypatch.setattr(mz, "_claim_census", lambda _, strength: claims[strength])
    item = build_batch2_midzone_input(source)
    assert item.hypothesis_id == SUBJECT and item.twin_p is None
    assert isinstance(item.book_claim, tuple)
    assert tuple(p.name for p in item.book_claim) == (
        "with_trend_vs_counter_trend",
        "strong_vs_weak_with_trend",
    )
    result = evaluate(source, item)
    assert result.sample.n == 0 and result.book_claim is item.book_claim
    assert result.book_claim_status == result.verdict == "fail"
    assert result.deciding_checks == ("V5",)
