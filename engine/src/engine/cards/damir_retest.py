"""D-140 H1 and D1 break runs for the R12 H-055 family."""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from math import isfinite
from typing import Literal, overload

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
from engine.cards._damir_daily import (
    _build_daily,
    _daily_timeline,
    _DailyInput,
    _Timeline,
)
from engine.cards._damir_daily import _timeline as _timeline
from engine.cards._damir_location import _LocationIndex
from engine.cards._damir_retest_evidence import (
    DamirBreak,
    DamirBreakLeg,
    DamirBreakWindow,
    DamirCongestionRecord,
    DamirControlAnchor,
    DamirEdgeTouch,
    DamirLegIn,
    DamirLocationEvidence,
    DamirLocationRecord,
    DamirRetestGapExcluded,
    DamirRetestOrder,
    DamirRetestRecord,
    DamirRetestWindow,
    DamirSourceWindow,
    DamirVariantRecord,
    DamirVolumeEpisode,
    DamirVolumeRecord,
    DamirVolumeTerminal,
    RatioBand,
    RetestReason,
    VariantReason,
)
from engine.cards._damir_volume import (
    _VOLUME_LABEL,
    _VolumeInputs,
    _VolumePolicy,
    _VolumeSetup,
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
from engine.clock import PeriodBar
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

type DamirEdgeHypothesis = Literal[
    "H-055@R12", "H-055B@R12", "H-055D1@R12", "H-055L@R12"
]
type DamirVariantHypothesis = Literal["H-055C@R12", "H-055R@R12"]
type DamirRetestHypothesis = (
    DamirEdgeHypothesis | DamirVariantHypothesis | Literal["H-055V@R12"]
)

_LEG_ROWS = 10
_LEG_ATR = 2.0
_DEPTH_ATR = 1.0
_WINDOW_ROWS = 30
_RACE_ROWS = 200


@dataclass(frozen=True, slots=True, eq=False)
class DamirRetestRun:
    """One edge-retest run, its box population, evidence and simulator result."""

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
class DamirD1Run(DamirRetestRun):
    """D1 execution candles and their inclusive original H1 source spans."""

    hypothesis: Literal["H-055D1@R12"]
    candles: Candles
    d1_bars: tuple[PeriodBar, ...]


@dataclass(frozen=True, slots=True, eq=False)
class DamirLocationRun(DamirRetestRun):
    """H1 execution with an auditable D1 location decision for each box."""

    hypothesis: Literal["H-055L@R12"]
    records: tuple[DamirLocationRecord, ...]
    d1_bars: tuple[PeriodBar, ...]


@dataclass(frozen=True, slots=True, eq=False)
class DamirVolumeRun:
    """H1 volume-gated Edge run and its independent H-055 price twin."""

    hypothesis: Literal["H-055V@R12"]
    detection: DamirBoxDetection
    records: tuple[DamirVolumeRecord, ...]
    sim: SimResult[CardIntent]
    price_twin: DamirRetestRun
    volume_label: str = _VOLUME_LABEL

    @property
    def gap_excluded(self) -> DamirRetestGapExcluded:
        """Return gap-free V setups, episodes and trades, including open positions."""
        orders = tuple(order for record in self.records for order in record.orders)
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
    *,
    include_sources: bool,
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
    evidence = (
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
    window = (
        DamirSourceWindow(*evidence, common.raw_high_bar, common.raw_low_bar)
        if include_sources
        else DamirRetestWindow(*evidence)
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


def _edge_decision(
    leg: DamirLegIn, first: DamirBreak | None, window: DamirRetestWindow | None
) -> tuple[_Decision, bool]:
    if first is None:
        return _Decision("live_box", None), False
    if window is None:
        return _Decision("wrong_side", first.bar), False
    decision = _decide(first, window)
    if leg.passed is None:
        return _Decision("leg_history", first.bar), False
    leg_free = decision.reason == "armed"
    if not leg.passed:
        return _Decision("leg_size", first.bar), leg_free
    return decision, leg_free


def _edge_intent(
    first: DamirBreak | None, window: DamirRetestWindow | None, decision: _Decision
) -> CardIntent | None:
    if decision.reason != "armed":
        return None
    assert first is not None and window is not None and decision.bar is not None
    return CardIntent(
        decision.bar,
        first.direction,
        "limit",
        window.entry_level,
        window.stop_level,
        _RISK,
        target_multiple=_TARGET_MULTIPLE,
        pending_bars=first.window_end - decision.bar,
    )


@dataclass(frozen=True, slots=True)
class _RetestContext:
    hypothesis: DamirEdgeHypothesis | Literal["H-055V@R12"]
    config: SimConfig
    time: _Timeline


@overload
def _record(
    prepared: PreparedDamirInputs,
    box: DamirBox,
    context: _RetestContext,
    location: DamirLocationEvidence,
) -> DamirLocationRecord: ...


@overload
def _record(
    prepared: PreparedDamirInputs,
    box: DamirBox,
    context: _RetestContext,
    location: None = None,
) -> DamirRetestRecord: ...


def _record(
    prepared: PreparedDamirInputs,
    box: DamirBox,
    context: _RetestContext,
    location: DamirLocationEvidence | None = None,
) -> DamirRetestRecord:
    leg = _leg_in(prepared, box)
    first = _break_fact(prepared, box, context.hypothesis)
    include_sources = context.hypothesis in ("H-055D1@R12", "H-055L@R12", "H-055V@R12")
    window = (
        _window(prepared, box, first, context.config, include_sources=include_sources)
        if first is not None and first.side_eligible
        else None
    )
    decision, leg_free = _edge_decision(leg, first, window)
    if location is not None and not location.passed:
        decision = replace(decision, reason="location_failed", bar=box.form_bar)
        leg_free = False
    last = len(prepared.candles.ts) - 1
    end = last if decision.bar is None else decision.bar
    start = _span_start(leg, box, window if include_sources else None, end)
    if location is not None and location.first_h1_index is not None:
        start = min(start, location.first_h1_index)
    evidence = (
        box,
        leg,
        first,
        window,
        decision.reason,
        decision.bar,
        leg_free,
        decision.early_touch,
        decision.midpoint_veto,
        _edge_intent(first, window, decision),
        None,
        start,
        end,
        context.time.spans_gap(start, end),
    )
    return (
        DamirRetestRecord(*evidence)
        if location is None
        else DamirLocationRecord(*evidence, location)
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


def _join_orders[Record: DamirRetestRecord](
    records: tuple[Record, ...],
    policy: _RetestPolicy,
    sim: SimResult[CardIntent],
    time: _Timeline,
) -> tuple[Record, ...]:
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


def _span_start(
    leg: DamirLegIn,
    box: DamirBox,
    window: DamirBreakWindow | DamirRetestWindow | None,
    end: int,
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
        start = _span_start(leg, box, None, last)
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
    start = _span_start(leg, inputs.box, window, end)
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


def _simulate_retest[Record: DamirRetestRecord](
    prepared: PreparedDamirInputs,
    records: tuple[Record, ...],
    context: _RetestContext,
) -> tuple[tuple[Record, ...], SimResult[CardIntent]]:
    policy = _RetestPolicy(records)
    sim = run_policy(prepared.candles, policy, prepared.atr_values, context.config)
    return _join_orders(records, policy, sim, context.time), sim


def _run_location(
    prepared: PreparedDamirInputs,
    detection: DamirBoxDetection,
    context: _RetestContext,
    daily: _DailyInput,
) -> DamirLocationRun:
    d1 = prepare_damir_inputs(daily.candles)
    location = _LocationIndex.build(daily, d1.atr_values, d1.swings)
    records = tuple(
        _record(prepared, box, context, location.query(box)) for box in detection.boxes
    )
    records, sim = _simulate_retest(prepared, records, context)
    return DamirLocationRun(
        "H-055L@R12", detection, records, sim, daily.closed_sessions
    )


def _volume_record(
    price: DamirRetestRecord, inputs: _VolumeInputs
) -> DamirVolumeRecord:
    volume = inputs.static(price)
    gates = inputs.retests(price) if volume.passed else ()
    failed = volume.failed
    reason = "volume_static_failed" if failed is not None else price.reason
    bar = failed.close_bar if failed is not None else price.decision_bar
    gap_end = (
        price.gap_end_bar
        if failed is None
        else max(price.box.form_bar, failed.close_bar)
    )
    window = price.window
    leg_free = (
        price.leg_in_free_eligible
        and window is not None
        and any(
            gate.passed
            and gate.close_bar < window.last_observed_bar
            and (
                window.first_midpoint_bar is None
                or gate.close_bar < window.first_midpoint_bar
            )
            for gate in gates
        )
    )
    return DamirVolumeRecord(
        price.box,
        price.leg_in,
        price.first_break,
        window,
        reason,
        bar,
        leg_free,
        price.early_touch_bar,
        price.midpoint_veto_bar,
        price.intent,
        None,
        min(price.gap_start_bar, volume.source_start_bar),
        gap_end,
        price.gap_span,
        volume,
        gates,
    )


def _volume_decision(
    setup: _VolumeSetup, first: DamirVolumeEpisode | None
) -> _Decision:
    if first is not None:
        return _Decision("armed", first.intent.bar)
    if setup.no_next_bar is not None:
        return _Decision("no_next_bar", setup.no_next_bar)
    terminal = setup.terminal
    if terminal is not None and terminal.reason == "midpoint":
        return _Decision("midpoint", terminal.bar, midpoint_veto=terminal.bar)
    if terminal is not None and terminal.reason == "window_end":
        return _Decision("window_end", terminal.bar)
    record = setup.record
    if record.reason in ("armed", "no_next_bar"):
        return _Decision("unresolved", None)
    return _Decision(
        record.reason,
        record.decision_bar,
        record.early_touch_bar,
        record.midpoint_veto_bar,
    )


def _volume_ineligible_touches(
    record: DamirVolumeRecord, end: int
) -> tuple[DamirEdgeTouch, ...]:
    window = record.window
    if window is None or record.reason not in ("armed", "no_next_bar"):
        return ()
    failed = {gate.close_bar + 1 for gate in record.retest_gates if not gate.passed}
    return tuple(
        touch for touch in window.touches if touch.bar <= end and touch.bar in failed
    )


def _finish_volume(
    setup: _VolumeSetup, episodes: tuple[DamirVolumeEpisode, ...], time: _Timeline
) -> DamirVolumeRecord:
    record = setup.record
    first = episodes[0] if episodes else None
    decision = _volume_decision(setup, first)
    terminal = setup.terminal
    if decision.reason in ("early_touch", "midpoint", "window_end"):
        assert decision.bar is not None
        terminal = DamirVolumeTerminal(decision.bar, decision.reason)
    end = record.gap_end_bar
    if terminal is not None:
        end = terminal.bar
    elif record.reason in ("armed", "no_next_bar"):
        end = len(time.dates) - 1
    midpoint = (
        terminal.bar
        if terminal is not None and terminal.reason == "midpoint"
        else decision.midpoint_veto
    )
    return replace(
        record,
        reason=decision.reason,
        decision_bar=decision.bar,
        midpoint_veto_bar=midpoint,
        intent=first.intent if first else None,
        order=first.order if first else None,
        gap_end_bar=end,
        gap_span=time.spans_gap(record.gap_start_bar, end),
        episodes=episodes,
        ineligible_touches=_volume_ineligible_touches(record, end),
        terminal=terminal,
        no_next_bar=setup.no_next_bar,
    )


def _join_volume(
    policy: _VolumePolicy, sim: SimResult[CardIntent], time: _Timeline
) -> tuple[DamirVolumeRecord, ...]:
    placed, exits = _order_events(sim)
    ledgers: dict[int, list[DamirVolumeEpisode]] = defaultdict(list)
    for outcome in sim.setup_outcomes:
        index = outcome.intent_index
        submission = policy.submissions[index]
        record = submission.setup.record
        logical_id = record.logical_setup_id
        ledger = ledgers[logical_id]
        previous = ledger[-1] if ledger else None
        placement = placed.get(index)
        order = _order_join(
            record.gap_start_bar, outcome, placement, exits.get(index), time
        )
        assert previous is None or previous.end_reason == "volume_suspended"
        ledger.append(
            DamirVolumeEpisode(
                logical_id,
                submission.intent,
                order,
                submission.end_reason(outcome, placement),
                previous.order.setup_id if previous is not None else None,
            )
        )
    return tuple(
        _finish_volume(setup, tuple(ledgers[setup.record.logical_setup_id]), time)
        for setup in policy.setups
    )


def _run_volume(
    prepared: PreparedDamirInputs, detection: DamirBoxDetection, context: _RetestContext
) -> DamirVolumeRun:
    volume = _VolumeInputs(prepared.candles)
    records = tuple(
        _volume_record(_record(prepared, box, context), volume)
        for box in detection.boxes
    )
    policy = _VolumePolicy(records)
    sim = run_policy(prepared.candles, policy, prepared.atr_values, context.config)
    price = replace(context, hypothesis="H-055@R12")
    twin_records = tuple(_record(prepared, box, price) for box in detection.boxes)
    twin_records, twin_sim = _simulate_retest(prepared, twin_records, price)
    return DamirVolumeRun(
        "H-055V@R12",
        detection,
        _join_volume(policy, sim, context.time),
        sim,
        DamirRetestRun("H-055@R12", detection, twin_records, twin_sim),
    )


@overload
def run_damir_retest(
    candles: Candles,
    *,
    hypothesis: Literal["H-055V@R12"],
    config: SimConfig | None = None,
) -> DamirVolumeRun: ...


@overload
def run_damir_retest(
    candles: Candles,
    *,
    hypothesis: Literal["H-055D1@R12"],
    config: SimConfig | None = None,
) -> DamirD1Run: ...


@overload
def run_damir_retest(
    candles: Candles,
    *,
    hypothesis: Literal["H-055L@R12"],
    config: SimConfig | None = None,
) -> DamirLocationRun: ...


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
) -> DamirRetestRun | DamirVariantRun | DamirVolumeRun:
    """Replay one H-055 hypothesis on raw H1 bid opens and OHLC prices.

    Use D-089 full ET costs by default. A supplied config may vary cost fields
    only, with vectors on the execution timeframe. Return immutable evidence
    with zero-based execution rows. H-055D1 executes on closed D1 candles.
    H-055L executes on H1 and includes a closed D1 location decision per box.
    H-055V requires valid tick counts on H1 and includes an independent H-055 twin.
    Raise ValueError for invalid input, hypothesis, clock labels or config.
    """
    if hypothesis not in (
        "H-055@R12",
        "H-055B@R12",
        "H-055C@R12",
        "H-055R@R12",
        "H-055D1@R12",
        "H-055L@R12",
        "H-055V@R12",
    ):
        raise ValueError(f"unsupported Damir retest hypothesis {hypothesis!r}")
    daily = (
        _build_daily(candles) if hypothesis in ("H-055D1@R12", "H-055L@R12") else None
    )
    execute_d1 = hypothesis == "H-055D1@R12"
    execution = daily.candles if daily is not None and execute_d1 else candles
    prepared = prepare_damir_inputs(execution)
    time = (
        _timeline(candles)
        if daily is None
        else _daily_timeline(candles, daily, execute_d1=execute_d1)
    )
    if config is None:
        config = card_sim_config(card_costs(execution, time.dates))
    config = _resolve_card_sim_config(config, hypothesis)
    # Evidence reads per-row spreads before the simulator starts.
    _validate_arrays(len(execution.ts), prepared.atr_values, config)
    detection = detect_damir_boxes(execution, profile="first_break", prepared=prepared)
    if hypothesis == "H-055C@R12" or hypothesis == "H-055R@R12":
        return _run_variant(prepared, detection, hypothesis, config, time)
    context = _RetestContext(hypothesis, config, time)
    if hypothesis == "H-055V@R12":
        return _run_volume(prepared, detection, context)
    if hypothesis == "H-055L@R12":
        assert daily is not None
        return _run_location(prepared, detection, context, daily)
    records = tuple(_record(prepared, box, context) for box in detection.boxes)
    records, sim = _simulate_retest(prepared, records, context)
    if hypothesis == "H-055D1@R12":
        assert daily is not None
        return DamirD1Run(
            hypothesis, detection, records, sim, execution, daily.closed_sessions
        )
    return DamirRetestRun(hypothesis, detection, records, sim)
