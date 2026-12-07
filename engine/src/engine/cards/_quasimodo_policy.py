"""Run the Quasimodo zone and order lifecycle using actual simulator events."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite

from engine.cards.inputs import available_atr
from engine.cards.live_zones import ZoneCandidate, filter_live_zones
from engine.cards.quasimodo import (
    _ZONE_LIFE,
    Hypothesis,
    QuasimodoCluster,
    QuasimodoDetection,
    QuasimodoPattern,
    QuasimodoRecord,
    QuasimodoRun,
)
from engine.sim import (
    CancelOrder,
    CardIntent,
    CardOrderAction,
    OrderEvent,
    SimConfig,
    run_policy,
)

_STOP_ATR = 0.05
_RISK_FRACTION = 0.01
_TERMINAL_EVENTS = {
    "filled",
    "expired",
    "cancelled",
    "both_sides",
    "skipped_busy",
    "rejected",
}


@dataclass(frozen=True, slots=True)
class _Decision:
    bar: int
    reason: str | None = None
    intent: CardIntent | None = None


@dataclass(frozen=True, slots=True)
class _Plan:
    zone: ZoneCandidate | None
    decision: _Decision | None
    waiting_for: str | None = None
    arm_bar: int | None = None


def _cluster_rejection(cluster: QuasimodoCluster) -> _Decision | None:
    if cluster.width_valid is None:
        return _Decision(cluster.visible_bar, "atr_unavailable_cluster")
    if not cluster.width_valid:
        return _Decision(cluster.visible_bar, "cluster_too_wide")
    if cluster.strength_bar is None:
        return None
    if cluster.strength == "unknown":
        return _Decision(cluster.strength_bar, "atr_unavailable_follow_through")
    if cluster.strength == "weak":
        return _Decision(cluster.strength_bar, "weak_cluster")
    return None


def _incomplete_end(pattern: QuasimodoPattern, c2: int) -> _Decision | None:
    timeout = c2 + _ZONE_LIFE
    completion = pattern.completion
    structure = pattern.structure_break_bar
    if (
        structure is not None
        and structure < timeout
        and (completion is None or structure < completion.bar)
    ):
        return _Decision(max(pattern.card_id, structure), "structure_broken")
    if completion is None or completion.visible_bar >= timeout:
        return _Decision(max(pattern.card_id, timeout), "incomplete_timeout")
    return None


def _primary_rejection(pattern: QuasimodoPattern, form: int) -> _Decision | None:
    completion = pattern.completion
    if completion is None:
        return None
    bar = max(form, completion.visible_bar)
    if completion.clean is None:
        return _Decision(bar, "atr_unavailable_clean_break")
    if not completion.clean:
        return _Decision(bar, "unclean_break")
    if completion.ftr_bar is None:
        reason = (
            "missing_ftr"
            if completion.ftr_missing_atr_bar is None
            else "atr_unavailable_ftr"
        )
        return _Decision(bar, reason)
    return None


def _cancelled(
    detection: QuasimodoDetection, pattern: QuasimodoPattern, bar: int
) -> bool:
    close = detection.candles.close[bar]
    if pattern.side == "short":
        return bool(close > pattern.head.price)
    return bool(close < pattern.head.price)


def _intent_at_arm(
    detection: QuasimodoDetection, pattern: QuasimodoPattern, a: int, e: int
) -> _Decision:
    assert pattern.completion is not None and pattern.cluster is not None
    candle = detection.candles
    if _cancelled(detection, pattern, a):
        return _Decision(a, "close_cancel")
    if a + 1 == len(candle.ts):
        return _Decision(a, "no_next_bar")
    value = available_atr(detection.atr_values, a)
    if value is None:
        return _Decision(a, "atr_unavailable_stop")

    sign = 1 if pattern.side == "short" else -1
    entry, _ = pattern.cluster.pair._sell_bounds()
    stop = sign * pattern.head.price + _STOP_ATR * value
    window = slice(pattern.completion.bar, a + 1)
    target = float(
        candle.low[window].min() if sign == 1 else -candle.high[window].max()
    )
    if not isfinite(stop) or not stop > entry > target:
        return _Decision(a, "invalid_geometry")
    intent = CardIntent(
        a,
        pattern.side,
        "limit",
        sign * entry,
        sign * stop,
        _RISK_FRACTION,
        target_price=sign * target,
        pending_bars=e - a,
    )
    return _Decision(a, intent=intent)


def _prearm_decisions(
    pattern: QuasimodoPattern, form: int, arm: int | None, life: _Decision
) -> list[_Decision]:
    # The first invalidating close ends the zone. Life wins a simultaneous
    # timeout. Structure excludes the arming row, whereas freshness includes it.
    decisions = [life]
    structure = pattern.structure_break_bar
    if structure is not None and (arm is None or structure < arm):
        decisions.append(_Decision(max(form, structure), "structure_broken"))
    fresh = pattern.freshness_break_bar
    if fresh is not None and (arm is None or fresh <= arm):
        decisions.append(_Decision(max(form, fresh), "stale_zone"))
    return decisions


def _formed_plan(
    detection: QuasimodoDetection,
    pattern: QuasimodoPattern,
    zone: ZoneCandidate,
    hypothesis: Hypothesis,
    incomplete_end: _Decision | None,
) -> _Plan:
    completion = pattern.completion
    form = zone.form_bar
    arm = None
    if incomplete_end is None and completion is not None:
        if hypothesis == "base":
            arm = max(form, completion.visible_bar)
        elif pattern.fakeout is not None:
            arm = max(form, pattern.fakeout.pivot.confirm_index)

    e = completion.bar + _ZONE_LIFE if completion is not None else 0
    life = incomplete_end or _Decision(max(form, e), "expired_before_arm")
    decisions = _prearm_decisions(pattern, form, arm, life)
    if hypothesis == "H-045@R12" and (reject := _primary_rejection(pattern, form)):
        decisions.append(reject)
    decision = min(decisions, key=lambda item: item.bar)
    if arm is not None and arm < decision.bar:
        fakeout = pattern.fakeout
        if (
            hypothesis == "H-045@R12"
            and fakeout is not None
            and not fakeout.atr_available
        ):
            return _Plan(zone, _Decision(arm, "atr_unavailable_fakeout"), arm_bar=arm)
        return _Plan(zone, _intent_at_arm(detection, pattern, arm, e), arm_bar=arm)
    if decision.bar < len(detection.candles.ts):
        return _Plan(zone, decision, arm_bar=arm if arm == decision.bar else None)
    waiting = "awaiting_completion" if completion is None else "awaiting_fakeout"
    return _Plan(zone, None, waiting)


def _plan(
    detection: QuasimodoDetection, pattern: QuasimodoPattern, hypothesis: Hypothesis
) -> _Plan:
    cluster = pattern.cluster
    if cluster is None:
        if pattern.completion is not None:
            return _Plan(None, _Decision(pattern.completion.visible_bar, "no_cluster"))
        return _Plan(None, None, "awaiting_cluster")
    if rejection := _cluster_rejection(cluster):
        return _Plan(None, rejection)
    if cluster.strength_bar is None:
        return _Plan(None, None, "awaiting_follow_through")

    form = cluster.strength_bar
    pair = cluster.pair
    end = _incomplete_end(pattern, pair.c2_bar)
    if end is not None and end.bar <= form:
        # Report the veto of this specific zone when its strength is visible.
        # The earlier structural observation stays on the underlying pattern.
        return _Plan(None, _Decision(form, end.reason))
    zone = ZoneCandidate(
        bottom=pair.bottom,
        top=pair.top,
        side=pattern.side,
        form_bar=form,
        origin_bar=pattern.earliest_bar,
        setup_id=pattern.card_id,
    )
    return _formed_plan(detection, pattern, zone, hypothesis, end)


@dataclass
class _Setup:
    pattern: QuasimodoPattern
    plan: _Plan
    formed: bool = False
    blocked: bool = False
    end_bar: int | None = None
    end_reason: str | None = None

    def record(
        self, hypothesis: Hypothesis, events: tuple[OrderEvent, ...]
    ) -> QuasimodoRecord:
        plan = self.plan
        decision = plan.decision
        reason = decision.reason if decision is not None else plan.waiting_for
        decided_at = decision.bar if decision is not None else None
        zone = plan.zone
        arm = plan.arm_bar
        if self.blocked:
            assert zone is not None
            reason, decided_at, arm = "overlap", zone.form_bar, None
        intent = decision.intent if decision is not None and self.formed else None
        placed = bool(events and events[0].kind == "placed")
        if intent is not None and not placed:
            reason = "both_sides"
        fakeout = self.pattern.fakeout
        witnessed = (
            (fakeout.pivot,)
            if hypothesis == "H-045@R12"
            and arm is not None
            and fakeout is not None
            and fakeout.atr_available
            else ()
        )
        return QuasimodoRecord(
            self.pattern,
            hypothesis,
            placed,
            reason,
            decided_at,
            zone.form_bar if self.formed and zone is not None else None,
            self.end_bar,
            self.end_reason,
            arm,
            witnessed,
            intent,
            events,
        )


class _QuasimodoPolicy:
    def __init__(self, detection: QuasimodoDetection, hypothesis: Hypothesis) -> None:
        self.detection = detection
        self.hypothesis = hypothesis
        self.setups = tuple(
            _Setup(pattern, _plan(detection, pattern, hypothesis))
            for pattern in detection.patterns
        )
        self.formations: dict[int, list[tuple[_Setup, ZoneCandidate]]] = defaultdict(
            list
        )
        self.decisions: dict[int, list[_Setup]] = defaultdict(list)
        for setup in self.setups:
            zone, decision = setup.plan.zone, setup.plan.decision
            if zone is not None:
                self.formations[zone.form_bar].append((setup, zone))
            if zone is not None and decision is not None:
                self.decisions[decision.bar].append(setup)

        self.active: dict[int, ZoneCandidate] = {}
        self.resting: dict[int, _Setup] = {}
        self.submissions: list[_Setup] = []

    def _end(self, setup: _Setup, bar: int, reason: str) -> None:
        self.active.pop(setup.pattern.card_id, None)
        setup.end_bar, setup.end_reason = bar, reason

    def _consume(self, events: Sequence[OrderEvent]) -> None:
        for event in events:
            setup = self.submissions[event.intent_index]
            if event.kind == "placed":
                assert event.setup_id is not None
                self.resting[event.setup_id] = setup
            elif event.kind in _TERMINAL_EVENTS:
                assert event.setup_id is not None
                self.resting.pop(event.setup_id, None)
                self._end(setup, event.bar, event.reason or event.kind)

    def _cancel_resting(self, bar: int) -> list[CardIntent | CardOrderAction]:
        actions: list[CardIntent | CardOrderAction] = []
        for setup_id, setup in tuple(self.resting.items()):
            if _cancelled(self.detection, setup.pattern, bar):
                actions.append(CancelOrder(bar, setup_id))
                self._end(setup, bar, "cancelled")
        return actions

    def _form(self, bar: int) -> None:
        batch = self.formations.get(bar)
        if not batch:
            return
        candidates = [_zone_at_close(setup, zone) for setup, zone in batch]
        accepted = {
            zone.setup_id
            for zone in filter_live_zones((*self.active.values(), *candidates))
        }
        for (setup, _), zone in zip(batch, candidates, strict=True):
            if zone.setup_id in accepted:
                setup.formed = True
                self.active[zone.setup_id] = zone
            else:
                setup.blocked = True

    def _end_rejections(self, bar: int, due: Sequence[_Setup]) -> None:
        for setup in due:
            decision = setup.plan.decision
            assert decision is not None
            if decision.reason is not None and setup.pattern.card_id in self.active:
                self._end(setup, bar, decision.reason)

    def on_bar(
        self, bar: int, events: Sequence[OrderEvent]
    ) -> Sequence[CardIntent | CardOrderAction]:
        self._consume(events)
        orders = self._cancel_resting(bar)
        due = self.decisions.get(bar, ())
        self._end_rejections(bar, due)
        self._form(bar)
        self._end_rejections(bar, due)
        for setup in sorted(due, key=_formation_key):
            decision = setup.plan.decision
            assert decision is not None
            if setup.formed and decision.intent is not None:
                orders.append(decision.intent)
                self.submissions.append(setup)
        return orders

    def records(self, events: tuple[OrderEvent, ...]) -> tuple[QuasimodoRecord, ...]:
        linked: dict[int, list[OrderEvent]] = defaultdict(list)
        for event in events:
            setup = self.submissions[event.intent_index]
            linked[setup.pattern.card_id].append(event)
            if event.kind in _TERMINAL_EVENTS and event.reason != "end_of_data":
                self._end(setup, event.bar, event.reason or event.kind)
        return tuple(
            setup.record(self.hypothesis, tuple(linked[setup.pattern.card_id]))
            for setup in self.setups
        )


def _zone_at_close(setup: _Setup, zone: ZoneCandidate) -> ZoneCandidate:
    decision = setup.plan.decision
    if (
        decision is not None
        and decision.bar == zone.form_bar
        and decision.reason is not None
    ):
        return replace(zone, end_bar=zone.form_bar)
    return zone


def _formation_key(setup: _Setup) -> tuple[int, int, int]:
    zone = setup.plan.zone
    assert zone is not None
    return zone.form_bar, zone.origin_bar, zone.setup_id


def _run_quasimodo(
    detection: QuasimodoDetection, hypothesis: Hypothesis, config: SimConfig
) -> QuasimodoRun:
    policy = _QuasimodoPolicy(detection, hypothesis)
    sim = run_policy(detection.candles, policy, detection.atr_values, config)
    return QuasimodoRun(hypothesis, policy.records(sim.events), sim)
