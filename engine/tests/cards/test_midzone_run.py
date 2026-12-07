"""H-046 order and live-zone behavior through the R12 simulator."""

from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from math import inf, nextafter
from typing import cast

import numpy as np
import pytest
from engine.cards import card_costs, card_sim_config, midzone
from engine.cards._swing import DOWN, UP
from engine.cards.live_zones import first_touch_end_bar
from engine.clock import build_h4
from engine.cost_stress import stressed_costs
from engine.sim import (
    CardIntent,
    CostModel,
    Direction,
    OrderEvent,
    ReplaceOrder,
    SimConfig,
)

from ._fixtures import SIDES, Bar
from .test_engulfing import bid_candles, neighbors
from .test_midzone import (
    C2,
    FOLLOW,
    REST,
    F,
    boundary_rows,
    selected,
    wilder_rows,
    with_atr,
)

E = F + 50
TOUCH: Bar = (100, 100.25, 98.6, 100)
CONFIG = card_sim_config(CostModel(0, 0.15, 0, 0, 0, None))


def record_for(run: midzone.MidzoneRun, c2: int = C2) -> midzone.MidzoneRecord:
    return next(r for r in run.records if r.observation.pair.c2_bar == c2)


def rest_low(low: float) -> Bar:
    return 99, 99.5, low, 99


@pytest.mark.parametrize("side", SIDES)
def test_real_h1_style_candles_fill_after_f_and_stop_first(side: Direction) -> None:
    rows = wilder_rows()
    rows[F + 1] = (101, 101.4, 97, 100)  # Opens through the stop and touches TP too.
    source = bid_candles(rows, side)
    config = card_sim_config(card_costs(source, build_h4(source).session_dates))
    run = midzone.run_midzone(source, midzone.detect_midzone(source), config=config)
    record = record_for(run)
    assert (record.reason, record.decision_bar, record.form_bar, record.arm_bar) == (
        None,
        F,
        F,
        F,
    )
    assert record.intent is not None
    assert first_touch_end_bar(source, replace(record.intent, bar=F - 1), config) == F
    assert first_touch_end_bar(source, record.intent, config) == F + 1
    (trade,) = run.sim.trades
    (exit_fill,) = trade.exits
    assert (trade.fill_bar, trade.entry_price) == (
        F + 1,
        100 if side == "short" else -100,
    )
    assert (record.end_bar, record.end_reason) == (trade.fill_bar, "filled")
    assert (exit_fill.price, exit_fill.reason) == (trade.initial_stop, "sl")
    assert record.replacements == ()


@pytest.mark.parametrize("side", SIDES)
def test_exact_replacements_and_fill_excludes_fill_row_extreme(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    tiny = nextafter(98.5, -inf)
    assert 0 < 98.5 - tiny < 1e-9
    rows = [
        *boundary_rows(),
        rest_low(tiny),
        rest_low(98.49),
        rest_low(98.49),
        (100, 100.25, 97, 100),
        rest_low(96),
    ]
    source, detection = with_atr(monkeypatch, rows, side)
    run = midzone.run_midzone(source, detection, config=CONFIG)
    record = record_for(run)
    sign = 1 if side == "short" else -1
    assert record.intent == CardIntent(
        F,
        side,
        "limit",
        sign * 100.25,
        sign * 101.35,
        0.01,
        target_price=sign * 98.5,
        pending_bars=50,
    )
    assert record.replacements == tuple(
        ReplaceOrder(
            row,
            0,
            entry_level=sign * 100.25,
            stop_level=sign * 101.35,
            target_price=sign * target,
            pending_bars=E - row,
        )
        for row, target in ((F + 2, tiny), (F + 3, 98.49))
    )
    assert record.events == (
        OrderEvent("placed", 0, F, setup_id=0),
        OrderEvent("replaced", 0, F + 2, setup_id=0),
        OrderEvent("replaced", 0, F + 3, setup_id=0),
        OrderEvent("filled", 0, F + 5, sign * 100.25, setup_id=0),
        OrderEvent("closed", 0, F + 5, sign * 98.49, "tp", setup_id=0),
    )
    assert record.terminal == record.events[3]
    assert record.placement == record.events[0]
    assert record.end_bar == F + 5
    (trade,) = run.sim.trades
    assert trade.intent.target_price == sign * 98.49
    assert (trade.setup_id, trade.exits[0].price) == (0, sign * 98.49)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("touch_at_e", [False, True])
def test_replacements_keep_expiry_and_final_touch_wins_across_gaps(
    monkeypatch: pytest.MonkeyPatch, side: Direction, touch_at_e: bool
) -> None:
    rows = [*boundary_rows(), *([REST] * (E - F))]
    rows[F + 1] = rest_low(98)
    rows[E - 1] = rest_low(97)
    rows[E] = TOUCH if touch_at_e else rest_low(96)
    rows[E + 1] = TOUCH
    source, _ = with_atr(monkeypatch, rows, side)
    times = source.ts.copy()
    times[F + 2 :] += np.timedelta64(96, "h")
    source = replace(source, ts=times)
    run = midzone.run_midzone(source, midzone.detect_midzone(source), config=CONFIG)
    record = record_for(run)
    assert [(a.bar, a.pending_bars) for a in record.replacements] == [
        (F + 1, 49),
        (E - 1, 1),
    ]
    assert (record.end_bar, record.end_reason) == (
        E,
        "filled" if touch_at_e else "expired",
    )
    assert record.terminal is not None and record.terminal.reason is None


@pytest.mark.parametrize("low", neighbors(100.25))
def test_buy_touch_uses_spread_and_executable_equality(
    monkeypatch: pytest.MonkeyPatch, low: float
) -> None:
    rows = boundary_rows()
    rows[F + 1] = (100, low, 98.6, 100)
    config = card_sim_config(CostModel(0.30, 0.15, 0, 0, 0, None))
    # Short coordinates for the fixture. The bid extreme needs another 0.30
    # for buy execution. Shift the entry so the probe remains around 100.25.
    source, detection = with_atr(monkeypatch, rows, "long")
    observation = selected(detection)
    pair = replace(observation.pair, top=-99.95)
    detection = replace(detection, observations=(replace(observation, pair=pair),))
    run = midzone.run_midzone(source, detection, config=config)
    record = record_for(run)
    assert record.intent is not None
    expected = F + 1 if low >= 100.25 - 1e-9 else None
    assert first_touch_end_bar(source, record.intent, config) == expected
    assert record.end_bar == expected


@pytest.mark.parametrize("side", SIDES)
def test_horizon_preserves_live_zone_and_final_row_cannot_replace(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    source, detection = with_atr(monkeypatch, [*boundary_rows(), rest_low(97)], side)
    record = record_for(midzone.run_midzone(source, detection, config=CONFIG))
    assert record.end_bar is None and record.end_reason is None
    assert record.terminal == OrderEvent(
        "expired", 0, F + 2, reason="end_of_data", setup_id=0
    )
    assert record.replacements == ()


@pytest.mark.parametrize("side", SIDES)
def test_rounded_reward_collapse_consumes_the_touch(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = boundary_rows()
    raw_target = nextafter(100.25, -inf)
    rows[F + 1] = (100, 100.25, 98, 100)
    source, detection = with_atr(monkeypatch, rows, side)
    # The real recognition proof guarantees positive raw reward. Inject the
    # narrow positive geometry to isolate execution's two-digit snap.
    observation = selected(detection)
    assert observation.follow is not None
    follow = (
        replace(observation.follow, low=raw_target)
        if side == "short"
        else replace(observation.follow, high=-raw_target)
    )
    detection = replace(detection, observations=(replace(observation, follow=follow),))
    record = record_for(midzone.run_midzone(source, detection, config=CONFIG))
    assert record.intent is not None
    assert abs(record.intent.target_price or 0) == raw_target < 100.25
    assert (record.end_bar, record.end_reason) == (F + 1, "gap_invalid")
    assert record.terminal is not None and record.terminal.kind == "rejected"
    assert record.replacements == ()


@pytest.mark.parametrize(
    ("problem", "reason"),
    [
        ("last", "no_next_bar"),
        ("atr", "atr_unavailable_stop"),
        ("stop", "invalid_stop"),
        ("target", "no_positive_reward_target"),
    ],
)
def test_order_only_veto_does_not_erase_formation(
    monkeypatch: pytest.MonkeyPatch, problem: str, reason: str
) -> None:
    rows = boundary_rows()[: F + 1] if problem == "last" else boundary_rows()
    source, detection = with_atr(monkeypatch, rows, "short")
    observation = selected(detection)
    follow = observation.follow
    assert follow is not None
    if problem == "atr":
        observation = replace(observation, follow=replace(follow, atr=None))
    if problem == "stop":
        # A positive buffer can round back to the exact price at binary64 precision.
        pair = replace(observation.pair, bottom=101.25)
        observation = replace(observation, pair=pair, follow=replace(follow, atr=1e-18))
    if problem == "target":
        observation = replace(observation, follow=replace(follow, low=100.25))
    run = midzone.run_midzone(
        source, replace(detection, observations=(observation,)), config=CONFIG
    )
    (record,) = run.records
    assert (record.form_bar, record.end_bar, record.end_reason) == (F, F, reason)
    assert record.reason == reason and record.arm_bar is None and record.intent is None


def planned_zone(
    template: midzone.MidzoneObservation,
    bar: int,
    side: Direction,
    levels: tuple[float, float, float],
) -> midzone.MidzoneObservation:
    """Inject candle-independent zone evidence for policy ordering tests."""
    bottom, top, target = levels
    pair = replace(
        template.pair, side=side, c1_bar=bar - 2, c2_bar=bar - 1, bottom=bottom, top=top
    )
    assert template.follow is not None
    follow = replace(
        template.follow,
        bar=bar,
        trend=DOWN if side == "short" else UP,
        low=target if side == "short" else bottom,
        high=target if side == "long" else top,
    )
    leg = replace(template.leg_in, bar=bar - 3, origin_bar=bar - 12)
    return replace(template, pair=pair, follow=follow, leg_in=leg)


@pytest.mark.parametrize("end", ["filled", "expired"])
@pytest.mark.parametrize("side", SIDES)
def test_terminal_close_releases_overlap_before_new_formation(
    monkeypatch: pytest.MonkeyPatch, end: str, side: Direction
) -> None:
    bar = F + 3 if end == "filled" else E
    rows = [*boundary_rows()[:F], FOLLOW, *([REST] * (bar - F + 1))]
    if end == "filled":
        rows[bar] = TOUCH
    source, detection = with_atr(monkeypatch, rows, side)
    base = selected(detection)
    assert base.follow is not None
    target = base.follow.low if side == "short" else base.follow.high
    levels = (base.pair.bottom, base.pair.top, target)
    blocked = planned_zone(base, bar - 1, side, levels)
    admitted = planned_zone(base, bar, side, levels)
    run = midzone.run_midzone(
        source,
        replace(detection, observations=(base, blocked, admitted)),
        config=CONFIG,
    )
    first, second, third = run.records
    assert (first.end_bar, first.end_reason) == (bar, end)
    assert (second.form_bar, second.reason) == (None, "live_overlap")
    assert (third.form_bar, third.arm_bar, third.reason) == (bar, bar, None)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("edge_delta", ["overlap", "equal", "subtick", "tick"])
def test_policy_filters_exact_closed_overlap(
    monkeypatch: pytest.MonkeyPatch, side: Direction, edge_delta: str
) -> None:
    rows = [*boundary_rows(), REST, REST]
    source, detection = with_atr(monkeypatch, rows, side)
    first = selected(detection)
    top = first.pair.top
    bottom = {
        "overlap": nextafter(top, -inf),
        "equal": top,
        "subtick": nextafter(top, inf),
        "tick": top + 0.01,
    }[edge_delta]
    if edge_delta in ("overlap", "subtick"):
        assert 0 < abs(bottom - top) < 1e-9
    target = bottom - 2 if side == "short" else bottom + 2
    candidate = planned_zone(first, F + 2, side, (bottom, bottom + 0.5, target))
    run = midzone.run_midzone(
        source, replace(detection, observations=(first, candidate)), config=CONFIG
    )
    assert (run.records[1].reason == "live_overlap") == (bottom <= top)
    assert (run.records[1].form_bar is not None) == (bottom > top)


def test_synthetic_opposing_arms_end_on_the_submission_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, detection = with_atr(monkeypatch, [*boundary_rows(), REST, REST], "short")
    short = selected(detection)
    long = planned_zone(short, F, "long", (98, 99, 101))
    # A natural follow row cannot be both bullish and bearish. Give these
    # synthetic simultaneous arms distinct structural IDs to exercise T1.
    long = replace(long, pair=replace(long.pair, c1_bar=C2 - 2, c2_bar=C2 - 1))
    later = planned_zone(short, F + 1, "short", (100.25, 101.25, 98.5))
    run = midzone.run_midzone(
        source, replace(detection, observations=(short, long, later)), config=CONFIG
    )
    for record in run.records[:2]:
        assert (record.reason, record.end_bar, record.end_reason) == (
            "both_sides",
            F,
            "both_sides",
        )
        assert record.placement is None and record.intent is not None
    assert run.records[2].placement == OrderEvent("placed", 2, F + 1, setup_id=2)


def test_target_only_replace_resets_priority_and_keeps_setup_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [*boundary_rows(), rest_low(98), TOUCH, REST]
    source, detection = with_atr(monkeypatch, rows, "short")
    template = selected(detection)
    # Two disjoint raw zones can have equal rounded entries.
    older = planned_zone(template, F, "short", (100.251, 100.252, 98.5))
    newer = planned_zone(template, F + 1, "short", (100.253, 100.254, 97))
    detection = replace(detection, observations=(older, newer))
    first, second = midzone.run_midzone(source, detection, config=CONFIG).records
    assert first.replacements == (
        ReplaceOrder(
            F + 2,
            0,
            entry_level=100.251,
            stop_level=100.252 + 0.1,
            target_price=98,
            pending_bars=48,
        ),
    )
    assert first.terminal == OrderEvent("skipped_busy", 0, F + 3, setup_id=0)
    assert second.terminal == OrderEvent("filled", 1, F + 3, 100.25, setup_id=1)


def test_opposing_resting_touches_are_consumed_before_formation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [*boundary_rows(), (99, 100.25, 98.4, 99), REST]
    source, detection = with_atr(monkeypatch, rows, "short")
    first = selected(detection)
    second = planned_zone(first, F + 1, "long", (98, 99, 101))
    later = planned_zone(first, F + 2, "short", (100.25, 101.25, 98.4))
    detection = replace(detection, observations=(first, second, later))
    short, long, new = midzone.run_midzone(source, detection, config=CONFIG).records
    for index, record in enumerate((short, long)):
        assert record.placement == OrderEvent(
            "placed", index, F + index, setup_id=index
        )
        assert record.terminal == OrderEvent("both_sides", index, F + 2, setup_id=index)
        assert record.reason is None and record.end_reason == "both_sides"
        assert record.replacements == ()
    assert new.placement == OrderEvent("placed", 2, F + 2, setup_id=2)


@pytest.mark.parametrize("side", SIDES)
def test_initial_target_can_come_from_c2(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = boundary_rows()
    rows[F] = (101.2, 101.2, 99.2, 99.2)
    source, detection = with_atr(monkeypatch, rows, side)
    record = record_for(midzone.run_midzone(source, detection, config=CONFIG))
    assert record.intent is not None
    assert record.intent.target_price == (
        source.low[C2] if side == "short" else source.high[C2]
    )


@pytest.mark.parametrize("side", SIDES)
def test_future_perturbation_preserves_visible_facts_actions_and_events(
    side: Direction,
) -> None:
    rows = wilder_rows()
    rows[F + 1] = (98, 98.5, 97, 98)
    early = [*rows, (98, 98.5, 97, 98), (98, 98.5, 97, 98)]
    late = [*early[: F + 3], (109, 110, 79, 80), (80, 125, 79, 120)]
    runs = []
    for bars in (early[: F + 1], early[: F + 3], early, late):
        source = bid_candles(bars, side)
        runs.append(
            record_for(
                midzone.run_midzone(
                    source, midzone.detect_midzone(source), config=CONFIG
                )
            )
        )
    anchor, truncated, original, changed = runs
    assert all(record.observation == anchor.observation for record in runs)
    assert anchor.reason == "no_next_bar"
    assert truncated.intent == original.intent == changed.intent
    assert len(truncated.replacements) == 1
    assert (
        truncated.replacements == original.replacements[:1] == changed.replacements[:1]
    )
    assert truncated.events[:2] == original.events[:2] == changed.events[:2]
    assert truncated.end_bar is None and changed.end_bar == F + 3


@pytest.mark.parametrize(
    ("field", "config"),
    [
        pytest.param(
            "start_balance", replace(CONFIG, start_balance=20_000), id="start_balance"
        ),
        pytest.param(
            "contract_size", replace(CONFIG, contract_size=10), id="contract_size"
        ),
        pytest.param("start_bar", replace(CONFIG, start_bar=1), id="start_bar"),
        pytest.param(
            "max_hold_bars", replace(CONFIG, max_hold_bars=1), id="max_hold_bars"
        ),
        pytest.param(
            "max_pending_bars",
            replace(CONFIG, max_pending_bars=2),
            id="max_pending_bars",
        ),
        pytest.param(
            "breakeven_atr_multiple",
            replace(CONFIG, breakeven_atr_multiple=1.0),
            id="breakeven_atr_multiple",
        ),
        pytest.param(
            "market_fill", replace(CONFIG, market_fill="signal_close"), id="market_fill"
        ),
        pytest.param("gap_fill", replace(CONFIG, gap_fill="at_level"), id="gap_fill"),
        pytest.param(
            "lots", replace(CONFIG, lots=replace(CONFIG.lots, min_lot=0.02)), id="lots"
        ),
        pytest.param("max_open", replace(CONFIG, max_open=2), id="max_open"),
        pytest.param(
            "end_of_data",
            replace(CONFIG, end_of_data="close_at_last_close"),
            id="end_of_data",
        ),
        pytest.param(
            "sizing_balance", replace(CONFIG, sizing_balance=None), id="sizing_balance"
        ),
        pytest.param(
            "stop_on_ruin", replace(CONFIG, stop_on_ruin=True), id="stop_on_ruin"
        ),
        pytest.param("digits", replace(CONFIG, digits=3), id="digits"),
        pytest.param("digits", replace(CONFIG, digits=None), id="digits_none"),
    ],
)
def test_run_rejects_non_cost_overrides_naming_the_field(
    field: str, config: SimConfig
) -> None:
    source = bid_candles([], "short")
    with pytest.raises(ValueError, match=rf"\b{field}="):
        midzone.run_midzone(source, midzone.detect_midzone(source), config=config)


def test_run_rejects_equal_fraction_lot_step() -> None:
    rows = wilder_rows()
    rows[F + 1] = (101, 101.4, 97, 100)
    source = bid_candles(rows, "short")
    detection = midzone.detect_midzone(source)
    run = midzone.run_midzone(source, detection, config=CONFIG)
    (trade,) = run.sim.trades
    assert trade.fill_bar == F + 1
    step = CONFIG.lots.lot_step
    assert step is not None
    fraction = Fraction.from_float(step)
    config = replace(CONFIG, lots=replace(CONFIG.lots, lot_step=cast(float, fraction)))
    assert config.lots == CONFIG.lots
    with pytest.raises(ValueError, match=r"^H-046@R12 requires lots="):
        midzone.run_midzone(source, detection, config=config)


def test_run_rejects_first_mismatch_in_declaration_order() -> None:
    source = bid_candles([], "short")
    detection = midzone.detect_midzone(source)
    for field, config in (
        ("start_balance", replace(CONFIG, digits=3, start_balance=20_000)),
        ("contract_size", replace(CONFIG, gap_fill="at_level", contract_size=10)),
    ):
        with pytest.raises(ValueError, match=rf"^H-046@R12 requires {field}="):
            midzone.run_midzone(source, detection, config=config)


def test_run_rejects_other_equal_non_cost_values_with_different_types() -> None:
    source = bid_candles([], "short")
    detection = midzone.detect_midzone(source)
    step = CONFIG.lots.lot_step
    assert step is not None
    for field, config in (
        ("start_bar", replace(CONFIG, start_bar=False)),
        ("max_pending_bars", replace(CONFIG, max_pending_bars=True)),
        ("start_balance", replace(CONFIG, start_balance=float(CONFIG.start_balance))),
        (
            "lots",
            replace(
                CONFIG,
                lots=replace(CONFIG.lots, min_lot=np.float64(CONFIG.lots.min_lot)),
            ),
        ),
        (
            "lots",
            replace(
                CONFIG,
                lots=replace(
                    CONFIG.lots, lot_step=cast(float, Decimal.from_float(step))
                ),
            ),
        ),
    ):
        assert config == CONFIG
        with pytest.raises(ValueError, match=rf"^H-046@R12 requires {field}="):
            midzone.run_midzone(source, detection, config=config)


def test_run_accepts_doubled_costs_with_rollover() -> None:
    source = bid_candles([REST] * 2, "short")
    detection = midzone.detect_midzone(source)
    costs = CostModel(np.full(2, 0.30), 0.15, 0.75, -1, -2, np.array([True, False]))
    config = card_sim_config(stressed_costs(costs))
    run = midzone.run_midzone(source, detection, config=config)
    assert run.sim.config is config


def test_run_uses_default_card_preset() -> None:
    source = bid_candles([REST], "short")
    run = midzone.run_midzone(source, midzone.detect_midzone(source))
    assert run.sim.config == card_sim_config(CostModel(0.30, 0.15, 0, 0, 0, None))


def test_empty_run_and_source_identity() -> None:
    source = bid_candles([], "short")
    detection = midzone.detect_midzone(source)
    assert midzone.run_midzone(source, detection).records == ()
    with pytest.raises(ValueError, match="different Candles instance"):
        midzone.run_midzone(bid_candles([], "short"), detection)
