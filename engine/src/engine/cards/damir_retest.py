"""D-140 H1 break runs for H-055, H-055B, H-055C and H-055R at R12."""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, timedelta
from itertools import accumulate, pairwise
from math import isfinite
from typing import Literal, overload
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from engine.cards._damir_break_variants import (
    _DEPTH_DELAY,
    _MAX_RATIO,
    _RISK,
    _SLOW_RATIO,
    _TARGET_MULTIPLE,
    _eligibility_end,
    _far_stop,
    _OrderPlan,
    _plan_congestions,
    _plan_return,
    _VariantInputs,
    _VariantPolicy,
)
from engine.cards._damir_break_variants import _ratio as _ratio
from engine.cards._damir_retest_evidence import (
    DamirBreak,
    DamirBreakLeg,
    DamirBreakWindow,
    DamirCongestionRecord,
    DamirControlAnchor,
    DamirEdgeTouch,
    DamirLegIn,
    DamirRetestGapExcluded,
    DamirRetestOrder,
    DamirRetestRecord,
    DamirRetestWindow,
    DamirVariantRecord,
    RatioBand,
    RetestReason,
    VariantReason,
)
from engine.cards._run import _resolve_card_sim_config, card_costs, card_sim_config
from engine.cards._swing import Pivot, SwingSeries
from engine.cards.damir_box import (
    DamirBox,
    DamirBoxDetection,
    PreparedDamirInputs,
    detect_damir_boxes,
    prepare_damir_inputs,
)
from engine.cards.inputs import available_atr, has_lookback
from engine.clock import _session_day, _validated_et_opens
from engine.data import Candles
from engine.sim import (
    CancelOrder,
    CardIntent,
    OpenPosition,
    OrderEvent,
    SimConfig,
    SimResult,
    TradeRecord,
    run_policy,
)
from engine.sim._price_grid import round_order_level
from engine.sim.simulator import _Bar, _validate_arrays

type DamirEdgeHypothesis = Literal["H-055@R12", "H-055B@R12"]
type DamirVariantHypothesis = Literal["H-055C@R12", "H-055R@R12"]
type DamirRetestHypothesis = DamirEdgeHypothesis | DamirVariantHypothesis

_LEG_ROWS = 10
_LEG_ATR = 2.0
_DEPTH_ATR = 1.0
_WINDOW_ROWS = 30
_RACE_ROWS = 200
_OUTAGE = timedelta(hours=72)
_ET = ZoneInfo("America/New_York")


@dataclass(frozen=True, slots=True, eq=False)
class DamirRetestRun:
    """One H1 card run, its box population, evidence and simulator result."""

    hypothesis: DamirEdgeHypothesis
    detection: DamirBoxDetection
    records: tuple[DamirRetestRecord, ...]
    sim: SimResult[CardIntent]

    @property
    def gap_excluded(self) -> DamirRetestGapExcluded:
        """Return gap-free setups, orders and trades, including open positions."""
        orders = tuple(r.order for r in self.records if r.order is not None)
        return _gap_excluded(self.records, orders, self.sim)


@dataclass(frozen=True, slots=True, eq=False)
class DamirVariantRun:
    """One H1 C or R replay, with first-break boxes and variant-specific evidence."""

    hypothesis: DamirVariantHypothesis
    detection: DamirBoxDetection
    records: tuple[DamirVariantRecord, ...]
    sim: SimResult[CardIntent]

    @property
    def gap_excluded(self) -> DamirRetestGapExcluded:
        """Return gap-free setups, orders and trades, including open positions."""
        orders = tuple(order for record in self.records for order in record.orders)
        return _gap_excluded(self.records, orders, self.sim)


def _gap_excluded(
    records: tuple[DamirRetestRecord | DamirVariantRecord, ...],
    orders: tuple[DamirRetestOrder, ...],
    sim: SimResult[CardIntent],
) -> DamirRetestGapExcluded:
    trade_ids = {o.setup_id for o in orders if o.trade_gap_span is False}
    trades: tuple[TradeRecord[CardIntent] | OpenPosition[CardIntent], ...] = (
        *sim.trades,
        *sim.open_at_end,
    )
    return DamirRetestGapExcluded(
        tuple(r for r in records if not r.gap_span),
        tuple(o for o in orders if not o.order_gap_span),
        tuple(trade for trade in trades if trade.setup_id in trade_ids),
    )


@dataclass(frozen=True, slots=True)
class _Timeline:
    dates: NDArray[np.datetime64]
    gaps: tuple[int, ...]

    def spans_gap(self, start: int, end: int) -> bool:
        return self.gaps[end] > self.gaps[start]


def _timeline(candles: Candles) -> _Timeline:
    opens = _validated_et_opens(candles)
    dates = np.array([_session_day(open_) for open_ in opens], dtype="datetime64[D]")
    # Convert each original open to UTC so clock changes do not alter elapsed time.
    utc = (open_.replace(tzinfo=_ET).astimezone(UTC) for open_ in opens)
    gaps = accumulate(
        (end - start > _OUTAGE for start, end in pairwise(utc)), initial=0
    )
    return _Timeline(dates, tuple(gaps))


def _leg_in(prepared: PreparedDamirInputs, box: DamirBox) -> DamirLegIn:
    a = box.candidate.pivots[0]
    value = available_atr(prepared.atr_values, a.extreme_index)
    if not has_lookback(a.extreme_index, _LEG_ROWS):
        return DamirLegIn(None, None, None, value, None)
    start = a.extreme_index - _LEG_ROWS + 1
    rows = slice(start, a.extreme_index + 1)
    if box.candidate.orientation == "rally":
        extreme = float(prepared.candles.low[rows].min())
        distance = a.price - extreme
    else:
        extreme = float(prepared.candles.high[rows].max())
        distance = extreme - a.price
    return DamirLegIn(
        start,
        extreme,
        distance,
        value,
        None if value is None else distance >= _LEG_ATR * value,
    )


def _break_leg(swings: SwingSeries, first: DamirBreak, edge: float) -> DamirBreakLeg:
    down = first.side == "down"
    starts, ends = swings.pivot_highs, swings.pivot_lows
    if not down:
        starts, ends = ends, starts
    s = bisect_right(starts, first.bar, key=lambda pivot: pivot.confirm_index) - 1
    e = bisect_right(ends, first.bar, key=lambda pivot: pivot.confirm_index)
    start = starts[s] if s >= 0 else None
    end = (
        ends[e] if e < len(ends) and ends[e].confirm_index <= first.window_end else None
    )
    return DamirBreakLeg(start, end, _break_speed(start, end, down, edge))


def _break_speed(
    start: Pivot | None, end: Pivot | None, down: bool, edge: float
) -> float | None:
    if start is None or end is None or end.extreme_index <= start.extreme_index:
        return None
    signed_move = start.price - end.price if down else end.price - start.price
    beyond_edge = end.price < edge if down else end.price > edge
    speed = signed_move / (end.extreme_index - start.extreme_index)
    return speed if beyond_edge and isfinite(speed) and speed > 0 else None


def _price_ready(
    leg: DamirBreakLeg, first: DamirBreak, edge: float, last: int
) -> int | None:
    if leg.end is None or leg.speed is None:
        return None
    known = max(leg.end.confirm_index, first.bar + _DEPTH_DELAY, leg.end.extreme_index)
    for row in range(known + 1, min(first.window_end, last + 1) + 1):
        ratio = _ratio(leg, first, edge, row)
        if ratio is not None and ratio < _MAX_RATIO:
            return row
    return None


def _band(ratio: float | None) -> RatioBand | None:
    if ratio is None:
        return None
    if ratio < _SLOW_RATIO:
        return "slow"
    return "middle" if ratio < _MAX_RATIO else "fast"


def _initiative(
    candles: Candles, first: DamirBreak, edge: float
) -> tuple[float | None, bool | None]:
    end = first.bar + _DEPTH_DELAY
    if end >= len(candles.ts):
        return None, None
    rows = slice(first.bar, end + 1)
    if first.side == "down":
        extreme = float(candles.low[rows].min())
        return extreme, extreme <= edge - _DEPTH_ATR * first.atr
    extreme = float(candles.high[rows].max())
    return extreme, extreme >= edge + _DEPTH_ATR * first.atr


def _midpoint_close(close: float, midpoint: float, down: bool) -> bool:
    return close > midpoint if down else close < midpoint


def _touch_quote(
    candles: Candles, first: DamirBreak, config: SimConfig, level: float, row: int
) -> float | None:
    digits = config.digits
    assert digits is not None
    raw = _Bar(
        row,
        float(candles.open[row]),
        float(candles.high[row]),
        float(candles.low[row]),
        float(candles.close[row]),
        0.0,
        config.costs.spread_at(row),
    )
    quote = raw.card_quote(digits, ask=first.direction == "long")
    if not quote.adverse_touch(first.direction, level, digits):
        return None
    return quote.high if first.side == "down" else quote.low


def _touches(
    candles: Candles,
    first: DamirBreak,
    window: DamirRetestWindow,
    config: SimConfig,
) -> tuple[DamirEdgeTouch, ...]:
    touches = []
    leg = window.break_leg
    last = len(candles.ts) - 1
    for row in range(first.bar + 1, window.last_observed_bar + 1):
        quote = _touch_quote(candles, first, config, window.rounded_entry, row)
        if quote is None:
            continue
        ratio = _ratio(leg, first, window.entry_level, row)
        depth_known = first.bar + _DEPTH_DELAY < row
        touches.append(
            DamirEdgeTouch(
                row,
                quote,
                ratio,
                _band(ratio),
                ratio is not None
                and leg.end is not None
                and leg.end.confirm_index < row,
                depth_known,
                depth_known and window.initiative_passed is True,
                window.first_midpoint_bar is None or row <= window.first_midpoint_bar,
                window.price_ready_bar is not None and window.price_ready_bar <= row,
                row + _RACE_ROWS - 1 <= last,
            )
        )
    return tuple(touches)


def _control_anchors(
    prepared: PreparedDamirInputs, first: DamirBreak, rows: range
) -> tuple[DamirControlAnchor, ...]:
    candles = prepared.candles
    last = len(candles.ts) - 1
    down = first.side == "down"
    prices = candles.low if down else candles.high
    extreme_bar = first.bar
    extreme = float(prices[extreme_bar])
    anchors = []
    for row in rows:
        price = float(prices[row])
        # A strict improvement keeps the earliest source row on a tie.
        if (down and price < extreme) or (not down and price > extreme):
            extreme, extreme_bar = price, row
        anchors.append(
            DamirControlAnchor(
                row,
                row + 1 if row < last else None,
                available_atr(prepared.atr_values, row),
                float(candles.high[row] - candles.low[row]),
                extreme,
                extreme_bar,
            )
        )
    return tuple(anchors)


def _break_window(
    prepared: PreparedDamirInputs, box: DamirBox, first: DamirBreak
) -> DamirBreakWindow:
    candles = prepared.candles
    last = len(candles.ts) - 1
    edge = box.bottom if first.side == "down" else box.top
    leg = _break_leg(prepared.swings, first, edge)
    depth, passed = _initiative(candles, first, edge)
    end = min(last, first.window_end)
    rows = range(first.bar + 1, end + 1)
    span = slice(rows.start, rows.stop)
    first_inside = next(
        (row for row in rows if box.bottom <= candles.close[row] <= box.top), None
    )
    highs, lows = candles.high[span], candles.low[span]
    return DamirBreakWindow(
        end,
        depth,
        passed,
        leg,
        first_inside,
        float(highs.max()) if rows else None,
        float(lows.min()) if rows else None,
        rows.start + int(highs.argmax()) if rows else None,
        rows.start + int(lows.argmin()) if rows else None,
        _control_anchors(prepared, first, rows),
    )


def _window(
    prepared: PreparedDamirInputs,
    box: DamirBox,
    first: DamirBreak,
    config: SimConfig,
) -> DamirRetestWindow:
    candles = prepared.candles
    common = _break_window(prepared, box, first)
    down = first.side == "down"
    edge = box.bottom if down else box.top
    stop = _far_stop(box, first)
    digits = config.digits
    assert digits is not None
    rounded_entry = round_order_level(
        edge, digits=digits, direction=first.direction, role="entry"
    )
    rounded_stop = (
        round_order_level(stop, digits=digits, direction=first.direction, role="stop")
        if isfinite(stop)
        else None
    )
    leg = common.break_leg
    ready = (
        _price_ready(leg, first, edge, len(candles.ts) - 1)
        if common.initiative_passed
        else None
    )
    rows = range(first.bar + 1, common.last_observed_bar + 1)
    midpoint = box.bottom + (box.top - box.bottom) / 2
    first_midpoint = next(
        (row for row in rows if _midpoint_close(candles.close[row], midpoint, down)),
        None,
    )
    window = DamirRetestWindow(
        common.last_observed_bar,
        common.initiative_extreme,
        common.initiative_passed,
        leg,
        edge,
        stop,
        rounded_entry,
        rounded_stop,
        ready,
        first_midpoint,
        common.first_inside_bar,
        common.raw_high,
        common.raw_low,
        (),
        common.control_anchors,
    )
    return replace(window, touches=_touches(candles, first, window, config))


@dataclass(frozen=True, slots=True)
class _Decision:
    reason: RetestReason
    bar: int | None
    early_touch: int | None = None
    midpoint_veto: int | None = None


def _decide(first: DamirBreak, window: DamirRetestWindow) -> _Decision:
    ready = window.price_ready_bar
    candidates = []
    early = window.touches[0].bar if window.touches else None
    midpoint = window.first_midpoint_bar
    if early is not None and (ready is None or early < ready):
        candidates.append(
            _Decision(
                "early_touch", early, early, midpoint if midpoint == early else None
            )
        )
    if midpoint is not None and (ready is None or midpoint < ready):
        candidates.append(_Decision("midpoint", midpoint, midpoint_veto=midpoint))
    if window.initiative_passed is False:
        candidates.append(_Decision("depth_failed", first.bar + _DEPTH_DELAY))
    leg = window.break_leg
    if leg.end is not None and leg.speed is None:
        candidates.append(_Decision("invalid_break_leg", leg.end.confirm_index))
    if ready is not None:
        reason: RetestReason = (
            "armed" if ready <= window.last_observed_bar else "no_next_bar"
        )
        down = first.side == "down"
        risk = (
            window.stop_level - window.entry_level
            if down
            else window.entry_level - window.stop_level
        )
        if not isfinite(risk) or risk <= 0:
            reason = "invalid_order_geometry"
        candidates.append(_Decision(reason, ready - 1))
    if candidates:
        # A same-row T3 touch precedes the close; all close vetoes precede an arm.
        return min(
            candidates,
            key=lambda item: item.bar if item.bar is not None else first.window_end,
        )
    if window.last_observed_bar == first.window_end:
        reason = "missing_break_leg" if leg.end is None else "window_end"
        return _Decision(reason, first.window_end)
    return _Decision("unresolved", None)


def _break_fact(
    prepared: PreparedDamirInputs, box: DamirBox, hypothesis: DamirRetestHypothesis
) -> DamirBreak | None:
    bar, side = box.end_bar, box.end_side
    if bar is None or side is None:
        return None
    value = available_atr(prepared.atr_values, bar)
    assert value is not None
    continuation = (side == "up") == (box.candidate.orientation == "rally")
    either_side = hypothesis in ("H-055C@R12", "H-055R@R12")
    eligible = either_side or continuation == (hypothesis == "H-055B@R12")
    long = (side == "up") != (hypothesis == "H-055R@R12")
    return DamirBreak(
        bar,
        side,
        "long" if long else "short",
        float(prepared.candles.close[bar]),
        value,
        bar + _WINDOW_ROWS,
        eligible,
    )


def _record(
    prepared: PreparedDamirInputs,
    box: DamirBox,
    config: SimConfig,
    hypothesis: DamirEdgeHypothesis,
    time: _Timeline,
) -> DamirRetestRecord:
    leg = _leg_in(prepared, box)
    first = _break_fact(prepared, box, hypothesis)
    start = leg.start_bar if leg.start_bar is not None else box.origin_bar
    last = len(prepared.candles.ts) - 1
    window = None
    intent = None
    leg_free = False
    if first is None:
        decision = _Decision("live_box", None)
    elif not first.side_eligible:
        decision = _Decision("wrong_side", first.bar)
    else:
        window = _window(prepared, box, first, config)
        decision = _decide(first, window)
        leg_free = leg.passed is not None and decision.reason == "armed"
        if leg.passed is None:
            decision = _Decision("leg_history", first.bar)
        elif not leg.passed:
            decision = _Decision("leg_size", first.bar)
        elif decision.reason == "armed":
            assert decision.bar is not None
            intent = CardIntent(
                decision.bar,
                first.direction,
                "limit",
                window.entry_level,
                window.stop_level,
                _RISK,
                target_multiple=_TARGET_MULTIPLE,
                pending_bars=first.window_end - decision.bar,
            )
    end = last if decision.bar is None else decision.bar
    return DamirRetestRecord(
        box,
        leg,
        first,
        window,
        decision.reason,
        decision.bar,
        leg_free,
        decision.early_touch,
        decision.midpoint_veto,
        intent,
        None,
        start,
        end,
        time.spans_gap(start, end),
    )


class _RetestPolicy:
    def __init__(self, records: tuple[DamirRetestRecord, ...]) -> None:
        self.intents: dict[int, list[tuple[int, CardIntent]]] = defaultdict(list)
        self.submissions: list[int] = []
        self.cancel_at: dict[int, int] = {}
        self.cancels: dict[int, list[int]] = defaultdict(list)
        for index, record in enumerate(records):
            intent, first, window = record.intent, record.first_break, record.window
            if intent is None or first is None or window is None:
                continue
            self.intents[intent.bar].append((index, intent))
            midpoint = window.first_midpoint_bar
            if midpoint is not None and midpoint < first.window_end:
                self.cancel_at[index] = midpoint

    def on_bar(
        self, bar: int, events: Sequence[OrderEvent]
    ) -> Sequence[CardIntent | CancelOrder]:
        """Apply surviving midpoint cancels, then submit the plans due at this close."""
        for event in events:
            if event.kind != "placed" or event.setup_id is None:
                continue
            cancel = self.cancel_at.get(self.submissions[event.intent_index])
            if cancel is not None:
                self.cancels[cancel].append(event.setup_id)
        # The simulator ignores cancels for orders already consumed on a touch.
        actions: list[CardIntent | CancelOrder] = [
            CancelOrder(bar, setup) for setup in self.cancels.pop(bar, ())
        ]
        for index, intent in self.intents.pop(bar, ()):
            self.submissions.append(index)
            actions.append(intent)
        return actions


def _order_events(
    sim: SimResult[CardIntent],
) -> tuple[dict[int, OrderEvent], dict[int, OrderEvent]]:
    placed = {
        event.intent_index: event for event in sim.events if event.kind == "placed"
    }
    exits = {
        event.intent_index: event for event in sim.events if event.kind == "closed"
    }
    return placed, exits


def _join_orders(
    records: tuple[DamirRetestRecord, ...],
    policy: _RetestPolicy,
    sim: SimResult[CardIntent],
    time: _Timeline,
) -> tuple[DamirRetestRecord, ...]:
    placed, exits = _order_events(sim)
    updated = list(records)
    for outcome in sim.setup_outcomes:
        index = outcome.intent_index
        record = records[policy.submissions[index]]
        order = _order_join(
            record.gap_start_bar, outcome, placed.get(index), exits.get(index), time
        )
        updated[policy.submissions[index]] = replace(
            record,
            order=order,
            gap_end_bar=outcome.bar,
            gap_span=order.order_gap_span,
        )
    return tuple(updated)


def _order_join(
    start: int,
    outcome: OrderEvent,
    placement: OrderEvent | None,
    exit_: OrderEvent | None,
    time: _Timeline,
) -> DamirRetestOrder:
    setup_id = outcome.setup_id
    assert setup_id is not None
    fill_date = None
    trade_gap = None
    if outcome.kind == "filled":
        fill_date = date.fromisoformat(str(time.dates[outcome.bar]))
        trade_gap = time.spans_gap(start, exit_.bar if exit_ else len(time.dates) - 1)
    return DamirRetestOrder(
        setup_id,
        placement,
        outcome,
        None if outcome.reason == "end_of_data" else outcome.bar,
        time.spans_gap(start, outcome.bar),
        fill_date,
        exit_,
        trade_gap,
    )


@dataclass(frozen=True, slots=True)
class _VariantDecision:
    reason: VariantReason
    bar: int | None


def _variant_window_end(
    inputs: _VariantInputs, eligibility: int | None
) -> _VariantDecision:
    window, first = inputs.window, inputs.first
    leg = window.break_leg
    decisions = []
    if eligibility is not None:
        decisions.append(_VariantDecision("eligibility", eligibility))
    if window.initiative_passed is False:
        decisions.append(_VariantDecision("depth_failed", first.bar + _DEPTH_DELAY))
    if leg.end is not None and leg.speed is None:
        decisions.append(_VariantDecision("invalid_break_leg", leg.end.confirm_index))
    if decisions:
        return min(decisions, key=lambda item: item.bar or first.bar)
    if window.last_observed_bar < first.window_end:
        return _VariantDecision("unresolved", None)
    reason: VariantReason = "missing_break_leg" if leg.end is None else "window_end"
    return _VariantDecision(reason, first.window_end)


def _variant_span_start(
    leg: DamirLegIn, box: DamirBox, window: DamirBreakWindow | None, end: int
) -> int:
    start = leg.start_bar if leg.start_bar is not None else box.origin_bar
    if window is None:
        return start
    for pivot in (window.break_leg.start, window.break_leg.end):
        if pivot is not None and pivot.confirm_index <= end:
            start = min(start, pivot.extreme_index)
    return start


def _variant_record(
    prepared: PreparedDamirInputs,
    box: DamirBox,
    hypothesis: DamirVariantHypothesis,
    digits: int,
    time: _Timeline,
) -> tuple[DamirVariantRecord, dict[int | None, _OrderPlan]]:
    leg = _leg_in(prepared, box)
    first = _break_fact(prepared, box, hypothesis)
    last = len(prepared.candles.ts) - 1
    if first is None:
        start = _variant_span_start(leg, box, None, last)
        return DamirVariantRecord(
            box,
            leg,
            None,
            None,
            "live_box",
            None,
            False,
            (),
            None,
            None,
            start,
            last,
            time.spans_gap(start, last),
        ), {}
    inputs = _VariantInputs(
        prepared, box, first, _break_window(prepared, box, first), digits
    )
    return _planned_variant(inputs, leg, time, hypothesis)


def _planned_variant(
    inputs: _VariantInputs,
    leg: DamirLegIn,
    time: _Timeline,
    hypothesis: DamirVariantHypothesis,
) -> tuple[DamirVariantRecord, dict[int | None, _OrderPlan]]:
    first, window = inputs.first, inputs.window
    eligibility = _eligibility_end(inputs) if hypothesis == "H-055C@R12" else None
    decision = _variant_window_end(inputs, eligibility)
    congestions: tuple[DamirCongestionRecord, ...] = ()
    returned = None
    plans: dict[int | None, _OrderPlan] = {}
    if hypothesis == "H-055C@R12":
        candidates = tuple(_plan_congestions(inputs, eligibility))
        congestions = tuple(run for run, _ in candidates)
        plans.update(
            (index, plan) for index, (_, plan) in enumerate(candidates) if plan
        )
        candidate = next(
            (run for run in congestions if run.reason in ("armed", "no_next_bar")), None
        )
        if candidate is not None:
            decision = _VariantDecision(candidate.reason, candidate.confirmation_bar)
    else:
        returned, return_plan = _plan_return(inputs)
        if returned is not None:
            decision = _VariantDecision(returned.reason, returned.bar)
        if return_plan is not None:
            plans[None] = return_plan
    leg_free = leg.passed is not None and bool(plans)
    end = decision.bar if decision.bar is not None else window.last_observed_bar
    if hypothesis == "H-055C@R12" and plans:
        # An untouched order can be followed by another congestion.
        end = eligibility if eligibility is not None else window.last_observed_bar
    if leg.passed is not True:
        reason: VariantReason = "leg_history" if leg.passed is None else "leg_size"
        decision = _VariantDecision(reason, first.bar)
        end = first.bar
        plans.clear()
    start = _variant_span_start(leg, inputs.box, window, end)
    return DamirVariantRecord(
        inputs.box,
        leg,
        first,
        window,
        decision.reason,
        decision.bar,
        leg_free,
        congestions,
        eligibility,
        returned,
        start,
        end,
        time.spans_gap(start, end),
    ), plans


def _variant_orders(
    records: tuple[DamirVariantRecord, ...],
    policy: _VariantPolicy,
    sim: SimResult[CardIntent],
    time: _Timeline,
) -> tuple[DamirVariantRecord, ...]:
    placed, exits = _order_events(sim)
    replacements: dict[int, set[int]] = defaultdict(set)
    for event in sim.events:
        if event.kind == "replaced":
            replacements[event.intent_index].add(event.bar)
    updated = list(records)
    for outcome in sim.setup_outcomes:
        index = outcome.intent_index
        key = policy.submissions[index]
        record = updated[key[0]]
        plan = policy.plans[key]
        order = _order_join(
            record.gap_start_bar,
            outcome,
            placed.get(index),
            exits.get(index),
            time,
        )
        updated[key[0]] = _join_variant_order(
            record, key[1], plan, order, replacements[index]
        )
    return tuple(
        replace(
            record, gap_span=time.spans_gap(record.gap_start_bar, record.gap_end_bar)
        )
        for record in updated
    )


def _join_variant_order(
    record: DamirVariantRecord,
    index: int | None,
    plan: _OrderPlan,
    order: DamirRetestOrder,
    replacements: set[int],
) -> DamirVariantRecord:
    first = record.first_break
    assert first is not None
    intent = plan.intent(first)
    if index is None:
        assert record.first_return is not None
        returned = replace(record.first_return, intent=intent, order=order)
        return replace(record, first_return=returned, gap_end_bar=order.outcome.bar)
    runs = list(record.congestions)
    levels = (
        plan.levels[0],
        *(level for level in plan.levels[1:] if level.bar in replacements),
    )
    cancel = (
        plan.cancel[1]
        if plan.cancel is not None and order.outcome.kind == "cancelled"
        else None
    )
    runs[index] = replace(
        runs[index], levels=levels, cancel_reason=cancel, intent=intent, order=order
    )
    if order.placement is None or order.outcome.kind in ("cancelled", "expired"):
        return replace(record, congestions=tuple(runs))
    for later in range(index + 1, len(runs)):
        if runs[later].reason in ("armed", "no_next_bar"):
            runs[later] = replace(runs[later], reason="break_exhausted")
    return replace(record, congestions=tuple(runs), gap_end_bar=order.outcome.bar)


def _run_variant(
    prepared: PreparedDamirInputs,
    detection: DamirBoxDetection,
    hypothesis: DamirVariantHypothesis,
    config: SimConfig,
    time: _Timeline,
) -> DamirVariantRun:
    policy = _VariantPolicy()
    records = []
    assert config.digits is not None
    for index, box in enumerate(detection.boxes):
        record, plans = _variant_record(prepared, box, hypothesis, config.digits, time)
        records.append(record)
        for congestion, plan in plans.items():
            assert record.first_break is not None
            policy.add((index, congestion), record.first_break, plan)
    sim = run_policy(prepared.candles, policy, prepared.atr_values, config)
    return DamirVariantRun(
        hypothesis, detection, _variant_orders(tuple(records), policy, sim, time), sim
    )


@overload
def run_damir_retest(
    candles: Candles,
    *,
    hypothesis: DamirEdgeHypothesis,
    config: SimConfig | None = None,
) -> DamirRetestRun: ...


@overload
def run_damir_retest(
    candles: Candles,
    *,
    hypothesis: DamirVariantHypothesis,
    config: SimConfig | None = None,
) -> DamirVariantRun: ...


def run_damir_retest(
    candles: Candles,
    *,
    hypothesis: DamirRetestHypothesis,
    config: SimConfig | None = None,
) -> DamirRetestRun | DamirVariantRun:
    """Replay one H-055 hypothesis on raw H1 bid opens and OHLC prices.

    Use D-089 full ET costs by default. A supplied config may vary cost fields
    only. Return immutable evidence with zero-based H1 rows and the simulation.
    Raise ValueError for invalid input, hypothesis, clock labels or config.
    """
    if hypothesis not in ("H-055@R12", "H-055B@R12", "H-055C@R12", "H-055R@R12"):
        raise ValueError(f"unsupported Damir retest hypothesis {hypothesis!r}")
    prepared = prepare_damir_inputs(candles)
    time = _timeline(candles)
    if config is None:
        config = card_sim_config(card_costs(candles, time.dates))
    config = _resolve_card_sim_config(config, hypothesis)
    # Evidence reads per-row spreads before the simulator starts.
    _validate_arrays(len(candles.ts), prepared.atr_values, config)
    detection = detect_damir_boxes(candles, profile="first_break", prepared=prepared)
    if hypothesis == "H-055C@R12" or hypothesis == "H-055R@R12":
        return _run_variant(prepared, detection, hypothesis, config, time)
    records = tuple(
        _record(prepared, box, config, hypothesis, time) for box in detection.boxes
    )
    policy = _RetestPolicy(records)
    sim = run_policy(candles, policy, prepared.atr_values, config)
    return DamirRetestRun(
        hypothesis, detection, _join_orders(records, policy, sim, time), sim
    )
