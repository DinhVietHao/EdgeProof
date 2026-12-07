"""H-054 formation and real CardIntent execution with independent ledger checks."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import inf, nan, nextafter, ulp
from sys import float_info
from typing import cast

import numpy as np
import pytest
from engine.cards import _zone_strength_policy as zs_policy
from engine.cards import card_costs, card_sim_config
from engine.cards import zone_strength as zs
from engine.cards._swing import Pivot
from engine.cards._zone_strength_absorption import _pivots_by_close
from engine.clock import build_h4
from engine.cost_stress import stressed_costs
from engine.data import Candles
from engine.sim import CardIntent, CostModel, OrderEvent, SimConfig
from engine.sim.simulator import _price_at_least

from ._fixtures import Bar, candles
from .test_engulfing import neighbors
from .test_zone_strength import bid, injected_atr
from .test_zone_strength_absorption import (
    ARM,
    FLAT,
    FORM,
    B,
    execute,
    observation,
    pattern,
)

F = 6
E = F + 100
REST: Bar = (110, 110, 110, 110)
TOUCH: Bar = (101, 101, 99, 101)
A = "H-054A@R12"
ZERO = card_sim_config(CostModel(0, 0, 0, 0, 0, None))
SPREAD = card_sim_config(CostModel(0.30, 0.15, 0, 0, 0, None))


@dataclass(frozen=True)
class _Case:
    form: int = F
    bottom: float = 99
    top: float = 100
    side: zs.ZoneSide = "support"
    is_v: bool = False
    length: int = 5

    def observation(self, value: float = 1) -> zs.ZoneStrengthObservation:
        # Inject recognised observations to isolate execution and D-131 ordering.
        # The independent recognition suite constructs these from real OHLC.
        last = self.form - (5 if self.is_v else 1)
        first = last if self.is_v else self.form - self.length
        span = zs.ZoneSpan(first, last, first, first, self.bottom, self.top)
        origin: zs.BaseOrigin | zs.VOrigin = zs.BaseOrigin(110, (span,), span)
        if self.is_v:
            origin = zs.VOrigin(max(0, first - 5), first - 1, 2, first + 1, 2, span)
        key = 4 * self.form + 2 * self.is_v + (self.side == "resistance")
        return zs.ZoneStrengthObservation(
            key, self.form, self.side, origin, last, value, None
        )


def _run(
    source: Candles,
    cases: Sequence[_Case],
    *,
    config: SimConfig = ZERO,
    overrides: dict[int, float] | None = None,
) -> zs.ZoneStrengthRun:
    observations = tuple(
        sorted((case.observation() for case in cases), key=lambda o: o.setup_id)
    )
    atr_overrides = overrides or {}
    values = np.array([atr_overrides.get(row, 1.0) for row in range(len(source.ts))])
    detection = zs.ZoneStrengthDetection(source, values, observations)
    return zs.run_zone_strength(source, detection, hypothesis=A, config=config)


def _simple_lifecycle_oracle(
    rows: Sequence[Bar], *, form: int, bid_touch: float
) -> tuple[tuple[str, int], ...]:
    # Independent for on-grid fixtures with one live order and no competing arms.
    # The input is oriented as a long, equivalent to its zero-spread reflection.
    if form == len(rows) - 1:
        return ()
    events = [("placed", form)]
    for index, (_, high, low, _) in enumerate(rows[form + 1 :], start=form + 1):
        if index > form + 100:
            break
        if low > bid_touch:
            continue
        events.append(("filled", index))
        if low <= 98.95 or high >= 102.1:
            events.append(("closed", index))
        return tuple(events)
    events.append(("expired", min(form + 100, len(rows) - 1)))
    return tuple(events)


@pytest.mark.parametrize("reflected", [False, True])
@pytest.mark.parametrize("age", [0, 1, 99, 100, 101])
def test_fill_window_by_observed_rows_limit_price_and_stop_first(
    reflected: bool, age: int
) -> None:
    rows = [REST] * (E + 2)
    rows[F + age] = (98, 104, 97, 101)
    source = bid(rows, reflected)
    times = source.ts.copy()
    times[F + 1 :] += np.timedelta64(96, "h")
    raw = replace(source, ts=times)
    # Zero spread mirrors exactly. The gap open precedes the limit fill.
    orientation = (
        _Case(bottom=-100, top=-99, side="resistance") if reflected else _Case()
    )
    (record,) = _run(raw, (orientation,)).records
    assert tuple(
        (event.kind, event.bar) for event in record.events
    ) == _simple_lifecycle_oracle(
        rows,
        form=F,
        bid_touch=100,
    )
    assert record.life_end == E
    assert record.evidence is not None
    if age in (1, 99, 100):
        sign = -1 if reflected else 1
        assert record.events[1].price == sign * 100
        assert record.events[2].price == sign * 98.95
        assert record.events[2].reason == "sl"
        assert record.fill_target == sign * 102.1
        assert record.evidence.executable_return is not None
        assert record.evidence.executable_return.bar == F + age
    else:
        assert record.outcome == OrderEvent("expired", 0, E, setup_id=0)
        assert record.evidence.executable_return is None
        assert record.evidence.raw_hits == ()


def test_real_wilder_orders_through_default_and_full_registered_style_costs() -> None:
    rows: list[Bar] = [(101, 102, 100, 101)] * 15
    rows.extend([(102, 103, 102, 103), (99, 108, 98, 101)])
    source = candles(rows)
    detection = zs.detect_zone_strength(source)
    default = zs.run_zone_strength(source, detection, hypothesis=A)
    config = card_sim_config(card_costs(source, build_h4(source).session_dates))
    full = zs.run_zone_strength(source, detection, hypothesis=A, config=config)
    for run in (default, full):
        record = next(r for r in run.records if r.form_bar == 15)
        (trade,) = run.sim.trades
        assert record.intent == CardIntent(
            15,
            "long",
            "limit",
            102,
            100 - 0.05 * detection.atr_values[15],
            0.01,
            target_multiple=2,
            pending_bars=100,
        )
        assert trade.intent is record.intent
        assert (trade.fill_bar, trade.entry_price, trade.initial_stop) == (
            16,
            102,
            99.90,
        )
        assert record.evidence is not None and record.evidence.departure.strong is None
        assert record.evidence.formation_atr == 2.0
        assert record.evidence.actual_risk == 102 - 99.90
        assert record.evidence.control_s == (102 - 99.90) / 2.0
        assert trade.exits[0].price == trade.initial_stop
        assert trade.exits[0].reason == "sl"


def test_run_accepts_doubled_costs_and_rollover() -> None:
    rows: list[Bar] = [(101, 102, 100, 101)] * 15
    rows.extend([(102, 103, 102, 103), (102, 103, 101, 102), (98, 99, 97, 98)])
    source = candles(rows)
    detection = zs.detect_zone_strength(source)
    rollover = np.arange(len(rows)) == 16
    costs = CostModel(np.full(len(rows), 0.30), 0.15, 0.75, -1, -2, rollover)
    config = replace(ZERO, costs=stressed_costs(costs))
    result = zs.run_zone_strength(source, detection, hypothesis=A, config=config)
    assert result.sim.config == config
    (trade,) = result.sim.trades
    assert trade.swap_total == -2 * trade.initial_lot
    (exit_fill,) = trade.exits
    assert (exit_fill.bar, exit_fill.reason, exit_fill.price) == (17, "sl", 98)


@pytest.mark.parametrize("reflected", [False, True])
def test_v_revisit_uses_preconfirmation_excursion_and_excludes_touch_row(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    v = 14
    f = v + 5
    rows: list[Bar] = [(2, 2, 2, 2)] * v
    rows.extend(
        [
            (0, 1, 0, 0),
            (2, 4, 2, 4),
            (4, 4, 2, 2),
            (3, 3, 3, 3),
            (3, 3, 3, 3),
            (3, 3, 3, 3),
            (2, 8, 1, 2),
        ]
    )
    injected_atr(monkeypatch, {v: 2.0, f: 1.0, f + 1: 12.0})
    source = bid(rows, reflected)
    detection = zs.detect_zone_strength(source)
    run = zs.run_zone_strength(source, detection, hypothesis=A, config=ZERO)
    record = next(
        r
        for r in run.records
        if r.form_bar == f and isinstance(r.observation.origin, zs.VOrigin)
    )
    assert record.evidence is not None
    evidence = record.evidence
    assert (evidence.time_grade, evidence.short_base) == ("1", True)
    assert evidence.departure == zs.ZoneDeparture(v + 3, 3, (v + 1, v + 2), True)
    sign = -1 if reflected else 1
    witness = zs.ZoneReturn(f + 1, v + 1, sign * 4, 3, 3)
    assert evidence.raw_revisits == (witness,) and evidence.executable_return == witness


@pytest.mark.parametrize("reflected", [False, True])
def test_later_stop_gap_uses_own_exit_quote_open(reflected: bool) -> None:
    rows = [REST] * (F + 1) + [(100.3, 100.4, 99.7, 100.3), (98, 99, 97, 98.8)]
    orientation = (
        _Case(bottom=-100, top=-99, side="resistance") if reflected else _Case()
    )
    result = _run(bid(rows, reflected), (orientation,), config=SPREAD)
    (trade,) = result.sim.trades
    (exit_fill,) = trade.exits
    assert trade.fill_bar == F + 1 and trade.entry_price == (-100 if reflected else 100)
    assert (exit_fill.bar, exit_fill.reason, exit_fill.price) == (
        F + 2,
        "sl",
        -97.7 if reflected else 98,
    )


def test_raw_far_edge_close_cannot_consume_and_revisits_are_episodes() -> None:
    rows = [REST] * (F + 11)
    rows[F] = (101, 102, 101, 102)
    rows[F + 1] = (100.11, 100.17, 100.11, 100.11)  # Below far edge, but ask misses.
    rows[F + 2] = (100.2, 103, 100.2, 103)  # Raw equality, same episode.
    rows[F + 3] = (103, 104.2, 103, 104.2)
    rows[F + 4] = (101, 101, 99.90, 101)  # Ask equals 100.20.
    rows[F + 5] = rows[F + 8] = (103, 104.2, 103, 103)
    rows[F + 6] = rows[F + 7] = rows[F + 9] = TOUCH
    case = _Case(bottom=100.12, top=100.20)
    (record,) = _run(
        candles(rows), (case,), config=SPREAD, overrides={F: 1, F + 1: 12, F + 4: 0.5}
    ).records
    assert [(e.kind, e.bar) for e in record.events] == [
        ("placed", F),
        ("filled", F + 4),
        ("closed", F + 4),
    ]
    assert record.placement is not None and record.end_bar == F + 4
    assert record.evidence is not None
    evidence = record.evidence
    assert evidence.raw_hits == (F + 1, F + 2, F + 4, F + 6, F + 7, F + 9)
    assert [(r.bar, r.extreme_bar) for r in evidence.raw_revisits] == [
        (F + 1, F),
        (F + 4, F + 3),
        (F + 6, F + 3),
        (F + 9, F + 3),
    ]
    raw = evidence.raw_revisits[0]
    assert (raw.extreme, raw.excursion, raw.distance_atr) == (
        102,
        102 - 100.2,
        102 - 100.2,
    )
    executable = evidence.executable_return
    assert executable is not None
    assert (executable.bar, executable.distance_atr, executable.distance_grade) == (
        F + 4,
        4,
        "2_to_4",
    )
    assert evidence.control_d == 4
    assert evidence.intended_risk == 100.20 - (100.12 - 0.05)
    assert evidence.actual_risk == evidence.control_s == 100.20 - 100.07


@pytest.mark.parametrize("raw", neighbors(100.0))
def test_raw_touch_takes_exact_bid_while_short_execution_normalizes(raw: float) -> None:
    rows = [REST] * (F + 2)
    rows[F + 1] = (99, raw, 99, 99)
    (record,) = _run(
        candles(rows), (_Case(bottom=100, top=101, side="resistance"),), config=SPREAD
    ).records
    assert record.evidence is not None and record.outcome is not None
    assert record.evidence.raw_hits == ((F + 1,) if raw >= 100 else ())
    assert record.outcome.kind == ("filled" if round(raw, 2) >= 100 else "expired")
    assert (record.evidence.executable_return is not None) == (round(raw, 2) >= 100)


@pytest.mark.parametrize("offset", (*neighbors(1e-9)[1:-1], 0.01))
def test_executable_tolerance_includes_exact_epsilon(offset: float) -> None:
    assert _price_at_least(-offset, 0.0, 2) == (offset <= 1e-9)
    assert not _price_at_least(-offset, 0.0, 2, strict=True)


@pytest.mark.parametrize(
    "entry", neighbors(0.0) + (nextafter(1e-9, 0), 1e-9, nextafter(1e-9, inf))
)
def test_submission_rounds_against_trade_except_tick_snap(entry: float) -> None:
    rows = [REST] * (F + 2)
    rows[-1] = (-0.3, 0.02, -0.3, 0.02)
    (record,) = _run(
        candles(rows), (_Case(bottom=-1, top=entry),), config=SPREAD
    ).records
    assert record.intent is not None and record.intent.entry_level == entry
    assert record.outcome is not None
    if entry == -0.01:
        assert record.outcome.kind == "expired"
    else:
        expected = 0.01 if Fraction(entry) > Fraction(1, 10**9) else 0.0
        assert record.outcome.kind == "filled"
        assert record.outcome.price == expected


@pytest.mark.parametrize("bottom", neighbors(100.0))
def test_closed_overlap_uses_exact_geometry_and_no_cross_side_veto(
    bottom: float,
) -> None:
    cases = (
        _Case(),
        _Case(F + 1, bottom, 101),
        _Case(F + 1, bottom, 101, "resistance"),
    )
    source = candles([REST] * (F + 3))
    older, newer, opposite = _run(source, cases).records
    assert opposite.form_bar == F + 1
    assert newer.blocking_ids == (
        (older.observation.setup_id,) if bottom <= 100 else ()
    )
    assert newer.reason == (
        "live_overlap" if bottom <= 100 else "both_sides_submission"
    )


@pytest.mark.parametrize("reflected", [False, True], ids=["long", "short"])
def test_same_close_invalid_v_does_not_block_real_atr_base(reflected: bool) -> None:
    # In adjacent-float units at the binary64 bound, the V stop overflows
    # while the later-origin base still has a finite stop.
    limit = -float_info.max
    step = ulp(limit)
    offsets = [(60, 120, 10, 60)] * 20 + [
        (60, 110, 0, 60),
        (60, 120, 10, 60),
        (60, 250, 10, 60),
        (60, 66, 55, 60),
        (60, 65, 55, 60),
        (60, 105, 50, 100),
        (100, 106, 96, 100),
    ]
    rows: list[Bar] = [
        (limit + o * step, limit + hi * step, limit + lo * step, limit + c * step)
        for o, hi, lo, c in offsets
    ]
    source = bid(rows, reflected)
    detection = zs.detect_zone_strength(source)
    result = zs.run_zone_strength(source, detection, hypothesis=A)
    f = 25
    base, v = (r for r in result.records if r.observation.form_bar == f)
    assert isinstance(v.observation.origin, zs.VOrigin)
    assert (v.form_bar, v.reason, v.end_bar, v.end_reason) == (
        f,
        "invalid_order_geometry",
        f,
        "invalid_order_geometry",
    )
    assert v.intent is None and v.events == ()
    assert isinstance(base.observation.origin, zs.BaseOrigin)
    assert (base.form_bar, base.reason, base.blocking_ids) == (f, None, ())
    assert base.placement is not None and base.placement.bar == f


def test_overlap_witnesses_exclude_accepted_zones_ending_at_the_close() -> None:
    cases = (
        _Case(bottom=101, top=102),
        _Case(F + 1, 100, 101, length=2),
        _Case(F + 1, 100, 100, is_v=True),
    )
    live, blocked, ended = _run(
        candles([REST] * (F + 3)), cases, overrides={F + 1: ulp(100.0)}
    ).records
    assert ended.reason == "invalid_order_geometry" and ended.end_bar == F + 1
    assert blocked.reason == "live_overlap"
    assert blocked.blocking_ids == (live.observation.setup_id,)


@pytest.mark.parametrize("base_length", [4, 5, 6])
def test_overlap_filters_same_close_before_t1_and_uses_physical_origin(
    base_length: int,
) -> None:
    cases = (
        _Case(length=base_length),
        _Case(bottom=99.5, top=100, is_v=True),
        _Case(bottom=104, top=105, side="resistance"),
        _Case(form=F + 1),
    )
    base, opposite, v, later = _run(candles([REST] * (F + 3)), cases).records
    winner, blocked = (base, v) if base_length >= 5 else (v, base)
    assert blocked.form_bar is None and blocked.reason == "live_overlap"
    assert blocked.blocking_ids == (winner.observation.setup_id,)
    for survivor in (winner, opposite):
        assert survivor.placement is None and survivor.end_bar == F
        assert survivor.reason == "both_sides_submission"
        assert (
            survivor.evidence is not None
            and survivor.evidence.executable_return is None
        )
    assert later.placement is not None


@pytest.mark.parametrize("expiry", [False, True])
def test_terminal_releases_zone_before_same_close_formation(expiry: bool) -> None:
    later = E if expiry else F + 1
    rows = [REST] * (later + 2)
    if not expiry:
        rows[later] = TOUCH
    prior, new = _run(candles(rows), (_Case(), _Case(form=later))).records
    assert prior.end_bar == later
    assert new.placement is not None and new.placement.bar == later


def test_resting_order_touches_before_opposing_new_arm_veto() -> None:
    rows = [REST] * (F + 3)
    rows[F + 1] = TOUCH
    cases = (_Case(), _Case(F + 1), _Case(F + 1, 103, 104, "resistance"))
    prior, new, opposite = _run(candles(rows), cases).records
    assert prior.outcome is not None and prior.outcome.kind == "filled"
    assert new.reason == opposite.reason == "both_sides_submission"


def test_opposing_resting_touches_end_both_with_executable_returns() -> None:
    rows = [REST] * (F + 3)
    rows[F + 2] = (101, 104, 99, 101)
    cases = (_Case(), _Case(F + 1, 103, 104, "resistance"))
    run = _run(candles(rows), cases)
    assert not run.sim.trades and not run.sim.open_at_end
    for record in run.records:
        assert record.placement is not None
        assert record.outcome is not None and record.outcome.kind == "both_sides"
        assert (
            record.evidence is not None
            and record.evidence.executable_return is not None
        )
        assert record.end_bar == record.evidence.executable_return.bar == F + 2


def test_busy_at_open_consumes_touch_even_when_existing_position_exits() -> None:
    rows = [REST] * (F + 4)
    rows[F + 1] = (100.5, 101, 100, 100.5)
    rows[F + 2] = (98, 98, 97, 98)
    prior, later = _run(candles(rows), (_Case(), _Case(F + 1, 97, 98))).records
    assert prior.events[-1].reason == "sl" and prior.events[-1].bar == F + 2
    assert later.outcome == OrderEvent("skipped_busy", 1, F + 2, setup_id=1)
    assert later.evidence is not None and later.evidence.executable_return is not None


def test_same_side_near_tie_prefers_older_order_even_if_slightly_farther() -> None:
    rows = [REST] * (F + 3)
    rows[F + 2] = (100.1, 100.3, 99.95, 100.1)
    assert 0 < (100.2 - 100.1) - (100.1 - 100) < 1e-9
    older, newer = _run(
        candles(rows), (_Case(F, 100.15, 100.2), _Case(F + 1, 99.9, 100))
    ).records
    assert older.outcome == OrderEvent("filled", 0, F + 2, 100.2, setup_id=0)
    assert newer.outcome == OrderEvent("skipped_busy", 1, F + 2, setup_id=1)


def test_rejected_nearest_order_consumes_touch_then_next_order_fills() -> None:
    rows = [REST] * (F + 3)
    rows[F + 2] = (100, 100.1, 98.8, 100)
    cases = (_Case(F, 100, 100), _Case(F + 1, 98, 99))
    narrow, fallback = _run(candles(rows), cases, overrides={F: 1e-10}).records
    assert narrow.outcome == OrderEvent(
        "rejected", 0, F + 2, reason="gap_invalid", setup_id=0
    )
    assert fallback.outcome == OrderEvent("filled", 1, F + 2, 99, setup_id=1)
    assert narrow.evidence is not None and narrow.evidence.executable_return is not None
    assert narrow.evidence.actual_risk is None


@pytest.mark.parametrize("value", [nan, 0.0, -1.0, inf, 1e-20, 1.0])
def test_order_veto_precedence_and_final_row_nominal_arm(value: float) -> None:
    source = candles([REST] * (F + 1))
    (record,) = _run(source, (_Case(bottom=100),), overrides={F: value}).records
    expected = (
        "no_next_bar"
        if value == 1
        else "invalid_order_geometry"
        if value == 1e-20
        else "atr_unavailable_at_arm"
    )
    assert record.reason == expected
    assert record.form_bar == F and record.placement is None and record.events == ()
    assert record.end_bar == (None if expected == "no_next_bar" else F)
    assert record.arm_bar == (F if expected == "no_next_bar" else None)


def test_prefix_keeps_arm_and_realized_returns_but_horizon_is_not_a_logical_end() -> (
    None
):
    rows = [REST] * (E + 2)
    rows[E] = TOUCH
    (full,) = _run(candles(rows), (_Case(),)).records
    for cut in (F + 1, F + 2, F + 3, E, E + 1, E + 2):
        (prefix,) = _run(candles(rows[:cut]), (_Case(),)).records
        assert prefix.intent == full.intent and prefix.arm_bar == full.arm_bar
        if cut == F + 1:
            assert prefix.reason == "no_next_bar" and prefix.events == ()
        elif cut <= E:
            assert prefix.outcome == OrderEvent(
                "expired", 0, cut - 1, reason="end_of_data", setup_id=0
            )
            assert prefix.end_bar is None and prefix.end_reason is None
        else:
            assert prefix.events == tuple(
                event for event in full.events if event.bar < cut
            )
            assert prefix.evidence == full.evidence


@pytest.mark.parametrize("hypothesis", [A, B])
def test_run_rejects_different_source_and_hypothesis(hypothesis: str) -> None:
    source = candles([])
    detection = zs.detect_zone_strength(source)
    assert zs.run_zone_strength(source, detection, hypothesis=hypothesis).records == ()
    with pytest.raises(ValueError, match="different Candles"):
        zs.run_zone_strength(candles([]), detection, hypothesis=hypothesis)
    with pytest.raises(ValueError, match="unsupported.*H-054B@R13"):
        zs.run_zone_strength(source, detection, hypothesis="H-054B@R13")


@pytest.mark.parametrize(
    ("field", "config"),
    [
        ("start_balance", replace(ZERO, start_balance=20_000)),
        ("contract_size", replace(ZERO, contract_size=10)),
        ("start_bar", replace(ZERO, start_bar=1)),
        ("max_hold_bars", replace(ZERO, max_hold_bars=1)),
        ("max_pending_bars", replace(ZERO, max_pending_bars=2)),
        ("breakeven_atr_multiple", replace(ZERO, breakeven_atr_multiple=1.0)),
        ("market_fill", replace(ZERO, market_fill="signal_close")),
        ("gap_fill", replace(ZERO, gap_fill="at_level")),
        ("lots", replace(ZERO, lots=replace(ZERO.lots, min_lot=0.02))),
        ("max_open", replace(ZERO, max_open=2)),
        ("end_of_data", replace(ZERO, end_of_data="close_at_last_close")),
        ("sizing_balance", replace(ZERO, sizing_balance=None)),
        ("stop_on_ruin", replace(ZERO, stop_on_ruin=True)),
        ("digits", replace(ZERO, digits=3)),
    ],
)
@pytest.mark.parametrize("hypothesis", [A, B])
def test_run_rejects_non_cost_overrides_naming_the_field(
    field: str, config: SimConfig, hypothesis: str
) -> None:
    source = candles([(101, 102, 100, 101)] * 15)
    detection = zs.detect_zone_strength(source)
    with pytest.raises(ValueError, match=rf"{hypothesis} requires {field}="):
        zs.run_zone_strength(source, detection, hypothesis=hypothesis, config=config)


@pytest.mark.parametrize("hypothesis", [A, B])
def test_run_rejects_equal_fraction_lot_step(hypothesis: str) -> None:
    source = candles([(101, 102, 100, 101)] * 15)
    detection = zs.detect_zone_strength(source)
    step = ZERO.lots.lot_step
    assert step is not None
    fraction = Fraction.from_float(step)
    config = replace(ZERO, lots=replace(ZERO.lots, lot_step=cast(float, fraction)))
    assert config.lots == ZERO.lots
    with pytest.raises(ValueError, match=rf"^{hypothesis} requires lots="):
        zs.run_zone_strength(source, detection, hypothesis=hypothesis, config=config)


@pytest.mark.parametrize("hypothesis", [A, B])
def test_run_rejects_first_mismatch_in_declaration_order(hypothesis: str) -> None:
    source = candles([(101, 102, 100, 101)] * 15)
    detection = zs.detect_zone_strength(source)
    for field, config in (
        ("start_balance", replace(ZERO, digits=3, start_balance=20_000)),
        ("contract_size", replace(ZERO, gap_fill="at_level", contract_size=10)),
    ):
        with pytest.raises(ValueError, match=rf"^{hypothesis} requires {field}="):
            zs.run_zone_strength(
                source, detection, hypothesis=hypothesis, config=config
            )


@pytest.mark.parametrize(
    "reason", ["line_broken_at_arm", "atr_unavailable_at_arm", "cancelled"]
)
def test_b_close_end_releases_zone_before_new_formation(reason: str) -> None:
    rows = [*pattern(), (5, 8, 4, 5), FLAT]
    bar = ARM + 1 if reason == "cancelled" else ARM
    values = {ARM: nan} if reason == "atr_unavailable_at_arm" else None
    if reason == "line_broken_at_arm":
        rows[ARM] = (8, 10, 5, 5)
    earlier, newer = execute(
        candles(rows), (observation(FORM), observation(bar)), values=values
    ).records
    assert (earlier.end_bar, earlier.end_reason) == (bar, reason)
    assert newer.form_bar == bar and newer.blocking_ids == ()


def test_b_formations_precede_t1_for_injected_opposing_arms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A single H-001 stream cannot turn both ways at once. Inject opposing
    # confirmations to exercise B's shared T1 boundary with the real simulator.
    pivots = {}
    rows: list[Bar] = [(10, 14, 7, 10)] * (ARM + 3)
    for p, q, low, high in ((8, 9, 6, 15), (13, 15, 7, 14), (19, ARM, 8, 13)):
        rows[p] = (10, high, low, 10)
        pivots[True, q] = (Pivot(low, p, q), p)
        pivots[False, q] = (Pivot(high, p, q), p)
    monkeypatch.setattr(zs_policy, "_pivots_by_close", lambda source: pivots)
    long = observation(FORM)
    short = observation(FORM, reflected=True, bounds=(-12, -9))
    same_close = observation(ARM)
    next_close = observation(ARM + 1)
    buy, sell, blocked, admitted = execute(
        candles(rows), (short, long, same_close, next_close)
    ).records
    assert {buy.trade_side, sell.trade_side} == {"long", "short"}
    assert buy.reason == sell.reason == "both_sides_submission"
    assert buy.placement is None and sell.placement is None
    assert buy.end_bar == sell.end_bar == ARM
    assert blocked.blocking_ids == (long.setup_id,)
    assert admitted.form_bar == ARM + 1


def test_b_busy_at_open_consumes_stop_even_when_position_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Preserve real low pivots for the first order. Inject only the short's
    # high confirmations to control the second order's placement and touch.
    def pivots_for(source: Candles) -> dict[tuple[bool, int], tuple[Pivot, int]]:
        pivots = _pivots_by_close(source)
        high_pivots = ((22, 23, 16), (24, 25, 15), (26, 27, 14))
        for p, q, price in high_pivots:
            pivots[False, q] = (Pivot(price, p, q), p)
        return pivots

    monkeypatch.setattr(zs_policy, "_pivots_by_close", pivots_for)
    rows = [*pattern(), (13, 13, 10, 12)]
    rows += [(12, high, 10, 12) for high in (16, 14, 15, 14, 14, 14)]
    rows.append((12, 12, 7, 10))
    short = observation(ARM + 1, reflected=True, bounds=(-15, -8))
    run = execute(candles(rows), (observation(FORM), short))
    long_record, short_record = run.records
    assert long_record.outcome == OrderEvent("filled", 0, ARM + 1, 13, setup_id=0)
    (trade,) = run.sim.trades
    assert trade.exits[0].bar == 28
    assert short_record.outcome == OrderEvent("skipped_busy", 1, 28, setup_id=1)


@pytest.mark.parametrize("reflected", [False, True])
@pytest.mark.parametrize("price_index", range(5))
def test_b_executable_grid_uses_ask_high_or_bid_low(
    reflected: bool, price_index: int
) -> None:
    # Buy stop 12.10 is reached by ask at bid high 11.80. The reflected sell
    # stop -12.10 is reached by bid low -12.10 at the same positive spread.
    threshold = 12.10 if reflected else 11.80
    high = (
        threshold - 0.01,
        nextafter(threshold, -inf),
        threshold,
        nextafter(threshold, inf),
        threshold + 0.01,
    )[price_index]
    rows = [*pattern(), (10, high, 10, 10)]
    (entry,) = execute(
        bid(rows, reflected), (observation(FORM, reflected=reflected),), spread=0.30
    ).records
    assert entry.outcome is not None
    if price_index > 0:
        assert entry.outcome.kind == "filled"
        assert entry.outcome.price == (-12.10 if reflected else 12.10)
    else:
        assert entry.outcome.reason == "end_of_data" and entry.end_bar is None
