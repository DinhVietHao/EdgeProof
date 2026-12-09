"""Run the Quasimodo zone and order lifecycle using actual simulator events."""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Literal

from engine.cards._quasimodo_variants import (
    _first_trigger,
    _prior_high_rejection,
    _prior_highs,
)
from engine.cards._resting_target import _replace_improved_target
from engine.cards._swing import Pivot
from engine.cards.engulfing import _EngulfingBars
from engine.cards.inputs import available_atr
from engine.cards.live_zones import ZoneCandidate, filter_live_zones
from engine.cards.quasimodo import (
    _ZONE_LIFE,
    Hypothesis,
    QuasimodoCluster,
    QuasimodoDetection,
    QuasimodoFakeout,
    QuasimodoFakeoutBreakEvidence,
    QuasimodoFakeoutBreakRecord,
    QuasimodoFlipEvidence,
    QuasimodoFlipGeometry,
    QuasimodoFlipReadiness,
    QuasimodoPattern,
    QuasimodoPriorHighRecord,
    QuasimodoPriorHighs,
    QuasimodoRecord,
    QuasimodoRun,
    QuasimodoTrigger,
    QuasimodoVariantRecord,
    _fakeout_at_pivot,
)
from engine.sim import (
    CancelOrder,
    CardIntent,
    CardOrderAction,
    Direction,
    OrderEvent,
    ReplaceOrder,
    SimConfig,
    SimResult,
    run_policy,
)

_STOP_ATR = 0.05
_RISK_FRACTION = 0.01
_TOUCH_EVENTS = {"filled", "both_sides", "skipped_busy", "rejected"}
_TERMINAL_EVENTS = _TOUCH_EVENTS | {"expired", "cancelled"}


@dataclass(frozen=True, slots=True)
class _Decision:
    bar: int
    reason: str | None = None
    intent: CardIntent | None = None
    geometry: QuasimodoFlipGeometry | None = None


@dataclass(frozen=True, slots=True)
class _Plan:
    zone: ZoneCandidate | None
    decision: _Decision | None
    waiting_for: str | None = None
    arm_bar: int | None = None
    trigger: QuasimodoTrigger | None = None


@dataclass(frozen=True, slots=True)
class _Branch:
    hypothesis: Hypothesis
    prior_highs: QuasimodoPriorHighs | None = None
    trigger_bars: _EngulfingBars | None = None
    strength: Literal["strong", "weak"] = "strong"


@dataclass(frozen=True, slots=True)
class _Arm:
    bar: int
    reason: str | None = None
    trigger: QuasimodoTrigger | None = None


def _cluster_rejection(
    cluster: QuasimodoCluster, strength: Literal["strong", "weak"] = "strong"
) -> _Decision | None:
    if cluster.width_valid is None:
        return _Decision(cluster.visible_bar, "atr_unavailable_cluster")
    if not cluster.width_valid:
        return _Decision(cluster.visible_bar, "cluster_too_wide")
    if cluster.strength_bar is None:
        return None
    if cluster.strength == "unknown":
        return _Decision(cluster.strength_bar, "atr_unavailable_follow_through")
    if cluster.strength != strength:
        return _Decision(cluster.strength_bar, f"{cluster.strength}_cluster")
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


def _break_rejection(
    pattern: QuasimodoPattern, hypothesis: Hypothesis
) -> _Decision | None:
    completion = pattern.completion
    if completion is None:
        return None
    bar = completion.visible_bar
    if completion.clean is None:
        return _Decision(bar, "atr_unavailable_clean_break")
    if not completion.clean:
        return _Decision(bar, "unclean_break")
    if hypothesis in ("H-045@R12", "H-045D@R12") and completion.ftr_bar is None:
        reason = (
            "missing_ftr"
            if completion.ftr_missing_atr_bar is None
            else "atr_unavailable_ftr"
        )
        return _Decision(bar, reason)
    return None


def _recognition_rejection(
    pattern: QuasimodoPattern, branch: _Branch
) -> _Decision | None:
    if branch.hypothesis in ("base", "H-045E@R12"):
        return None
    if branch.prior_highs is not None and (
        reason := _prior_high_rejection(branch.prior_highs)
    ):
        return _Decision(pattern.card_id, reason)
    return _break_rejection(pattern, branch.hypothesis)


def _cancelled(
    detection: QuasimodoDetection,
    pattern: QuasimodoPattern,
    bar: int,
    *,
    flip: bool = False,
    point_flip: bool = False,
) -> bool:
    close = detection.candles.close[bar]
    if flip:
        assert pattern.cluster is not None
        pair = pattern.cluster.pair
        return bool(
            close > pair.top if pattern.side == "short" else close < pair.bottom
        )
    level = pattern.qml if point_flip else pattern.head.price
    return bool(close > level if pattern.side == "short" else close < level)


def _intent_at_arm(
    detection: QuasimodoDetection,
    pattern: QuasimodoPattern,
    a: int,
    e: int,
    *,
    validate_final_arm: bool = False,
) -> _Decision:
    assert pattern.completion is not None and pattern.cluster is not None
    candle = detection.candles
    if _cancelled(detection, pattern, a):
        return _Decision(a, "close_cancel")
    final_row = a + 1 == len(candle.ts)
    if final_row and not validate_final_arm:
        return _Decision(a, "no_next_bar")
    sign = 1 if pattern.side == "short" else -1
    entry, _ = pattern.cluster.pair._sell_bounds()
    decision = _limit_at_arm(
        detection, pattern, a, e, (sign * entry, pattern.head.price)
    )
    if final_row and decision.intent is not None:
        return _Decision(a, "no_next_bar")
    return decision


def _limit_at_arm(
    detection: QuasimodoDetection,
    pattern: QuasimodoPattern,
    a: int,
    e: int,
    levels: tuple[float, float],
) -> _Decision:
    assert pattern.completion is not None
    value = available_atr(detection.atr_values, a)
    if value is None:
        return _Decision(a, "atr_unavailable_stop")

    candle = detection.candles
    sign = 1 if pattern.side == "short" else -1
    entry, stop_reference = levels
    stop = sign * stop_reference + _STOP_ATR * value
    window = slice(pattern.completion.bar, a + 1)
    target = float(
        candle.low[window].min() if sign == 1 else -candle.high[window].max()
    )
    if not isfinite(stop) or not isfinite(target) or not stop > sign * entry > target:
        return _Decision(a, "invalid_geometry")
    intent = CardIntent(
        a,
        pattern.side,
        "limit",
        entry,
        sign * stop,
        _RISK_FRACTION,
        target_price=sign * target,
        pending_bars=e - a,
    )
    return _Decision(a, intent=intent)


def _flip_readiness(
    detection: QuasimodoDetection, pattern: QuasimodoPattern
) -> QuasimodoFlipReadiness:
    completion, cluster = pattern.completion, pattern.cluster
    if completion is None or cluster is None or not cluster.width_valid:
        return QuasimodoFlipReadiness(None, None, None)
    a = (
        max(cluster.strength_bar, completion.visible_bar)
        if cluster.strength == "strong" and cluster.strength_bar is not None
        else None
    )
    if a is None and cluster.strength_bar is not None:
        return QuasimodoFlipReadiness(None, None, None)
    b = completion.bar
    horizon = len(detection.candles.ts) - 1
    last = min(b + _ZONE_LIFE, horizon if a is None else a)
    # Before activation, freshness is a raw structural test in bid units.
    extremum = (
        detection.candles.high if pattern.side == "short" else detection.candles.low
    )
    sign = 1 if pattern.side == "short" else -1
    entry = sign * pattern.flip_level
    for row in range(b + 1, last + 1):
        if sign * extremum[row] >= entry:
            return QuasimodoFlipReadiness(a, row, max(completion.visible_bar, row))
    return QuasimodoFlipReadiness(a, None, None)


def _flip_geometry(
    detection: QuasimodoDetection, pattern: QuasimodoPattern, a: int
) -> QuasimodoFlipGeometry:
    assert pattern.completion is not None and pattern.cluster is not None
    short = pattern.side == "short"
    sign = 1 if short else -1
    entry = sign * pattern.flip_level
    _, top = pattern.cluster.pair._sell_bounds()
    value = available_atr(detection.atr_values, a)
    stop = None if value is None else top + _STOP_ATR * value
    b = pattern.completion.bar
    extremes = detection.candles.low if short else detection.candles.high
    window = extremes[b : a + 1]
    target_bar = b + int(window.argmin() if short else window.argmax())
    target = float(extremes[target_bar])
    return QuasimodoFlipGeometry(
        a,
        value,
        None if stop is None else sign * stop,
        target,
        target_bar,
        stop is not None and (not isfinite(stop) or not stop > entry),
        not isfinite(target) or not entry > sign * target,
    )


def _flip_intent_at_arm(
    detection: QuasimodoDetection, pattern: QuasimodoPattern, a: int, e: int
) -> _Decision:
    if _cancelled(detection, pattern, a, flip=True):
        return _Decision(a, "close_cancel")
    geometry = _flip_geometry(detection, pattern, a)
    if geometry.invalid_target:
        return _Decision(a, "no_positive_reward_target", geometry=geometry)
    if geometry.stop_price is None:
        return _Decision(a, "atr_unavailable_stop", geometry=geometry)
    if geometry.invalid_stop:
        return _Decision(a, "invalid_geometry", geometry=geometry)
    if a + 1 == len(detection.candles.ts):
        return _Decision(a, "no_next_bar", geometry=geometry)
    intent = CardIntent(
        a,
        pattern.side,
        "limit",
        pattern.flip_level,
        geometry.stop_price,
        _RISK_FRACTION,
        target_price=geometry.target_price,
        pending_bars=e - a,
    )
    return _Decision(a, intent=intent, geometry=geometry)


def _flip_veto(flip: QuasimodoFlipReadiness) -> _Decision | None:
    bar = flip.raw_return_visible_bar
    return None if bar is None else _Decision(bar, "stale_flip")


def _prearm_decisions(
    pattern: QuasimodoPattern,
    form: int,
    arm: int | None,
    life: _Decision,
    flip: QuasimodoFlipReadiness | None,
) -> list[_Decision]:
    # The first invalidating close ends the zone. Life wins a simultaneous
    # timeout. Structure excludes the arming row, whereas freshness includes it.
    decisions = [life]
    structure = pattern.structure_break_bar
    if structure is not None and (arm is None or structure < arm):
        decisions.append(_Decision(max(form, structure), "structure_broken"))
    if flip is None:
        fresh = pattern.freshness_break_bar
        if fresh is not None and (arm is None or fresh <= arm):
            decisions.append(_Decision(max(form, fresh), "stale_zone"))
    elif veto := _flip_veto(flip):
        decisions.append(replace(veto, bar=max(form, veto.bar)))
    return decisions


def _trigger_at_arm(
    detection: QuasimodoDetection,
    pattern: QuasimodoPattern,
    form: int,
    bars: _EngulfingBars,
) -> _Arm | None:
    completion = pattern.completion
    assert completion is not None
    first = max(form, completion.visible_bar)
    last = min(completion.bar + _ZONE_LIFE, len(detection.candles.ts) - 1)
    # Include a veto's close so simultaneous trigger evidence survives.
    for veto in (pattern.structure_break_bar, pattern.freshness_break_bar):
        if veto is not None:
            last = min(last, max(form, veto))
    if first > last:
        return None
    swings = _post_completion_swings(detection, pattern, last)
    fakeouts = _record_fakeouts(detection, pattern, swings)
    trigger = _first_trigger(bars, first, last, fakeouts)
    if trigger is None:
        return None
    reason = None
    if trigger.atr_value is None:
        reason = "atr_unavailable_trigger"
    elif trigger.unknown_anchors:
        reason = "atr_unavailable_anchor"
    return _Arm(trigger.bar, reason, trigger)


def _primary_arm(
    detection: QuasimodoDetection, pattern: QuasimodoPattern, form: int, branch: _Branch
) -> _Arm | None:
    completion = pattern.completion
    if completion is None:
        return None
    if branch.hypothesis == "base":
        return _Arm(max(form, completion.visible_bar))
    if branch.trigger_bars is not None:
        return _trigger_at_arm(detection, pattern, form, branch.trigger_bars)
    fakeout = pattern.fakeout
    if fakeout is None:
        return None
    reason = None if fakeout.atr_available else "atr_unavailable_fakeout"
    return _Arm(max(form, fakeout.pivot.confirm_index), reason)


def _formed_plan(
    detection: QuasimodoDetection,
    pattern: QuasimodoPattern,
    zone: ZoneCandidate,
    branch: _Branch,
    incomplete_end: _Decision | None,
) -> _Plan:
    completion = pattern.completion
    form = zone.form_bar
    candidate = (
        _primary_arm(detection, pattern, form, branch)
        if incomplete_end is None
        else None
    )
    arm = None if candidate is None else candidate.bar
    trigger = None if candidate is None else candidate.trigger

    e = completion.bar + _ZONE_LIFE if completion is not None else 0
    life = incomplete_end or _Decision(max(form, e), "expired_before_arm")
    decisions = _prearm_decisions(pattern, form, arm, life, None)
    if reject := _recognition_rejection(pattern, branch):
        decisions.append(replace(reject, bar=max(form, reject.bar)))
    decision = min(decisions, key=lambda item: item.bar)
    if candidate is not None and candidate.bar < decision.bar:
        decision = (
            _Decision(candidate.bar, candidate.reason)
            if candidate.reason is not None
            else _intent_at_arm(
                detection,
                pattern,
                candidate.bar,
                e,
                validate_final_arm=branch.hypothesis in ("H-045D@R12", "H-045E@R12"),
            )
        )
    if decision.bar < len(detection.candles.ts):
        return _Plan(
            zone,
            decision,
            arm_bar=arm if arm == decision.bar else None,
            trigger=trigger,
        )
    waiting = (
        "awaiting_trigger" if branch.trigger_bars is not None else "awaiting_fakeout"
    )
    if completion is None:
        waiting = "awaiting_completion"
    return _Plan(zone, None, waiting)


def _formed_flip_plan(
    detection: QuasimodoDetection,
    pattern: QuasimodoPattern,
    zone: ZoneCandidate,
    incomplete_end: _Decision | None,
    flip: QuasimodoFlipReadiness,
) -> _Plan:
    form = zone.form_bar
    completion = pattern.completion
    e = completion.bar + _ZONE_LIFE if completion is not None else 0
    arm = flip.bar if incomplete_end is None else None
    life = incomplete_end or _Decision(max(form, e), "expired_before_arm")
    decisions = _prearm_decisions(pattern, form, arm, life, flip)
    if reject := _break_rejection(pattern, "H-045B@R12"):
        decisions.append(replace(reject, bar=max(form, reject.bar)))
    decision = min(decisions, key=lambda item: item.bar)
    if arm is not None and arm < decision.bar:
        decision = _flip_intent_at_arm(detection, pattern, arm, e)
    if decision.bar < len(detection.candles.ts):
        return _Plan(zone, decision, arm_bar=arm if arm == decision.bar else None)
    return _Plan(zone, None, "awaiting_completion")


def _plan(
    detection: QuasimodoDetection,
    pattern: QuasimodoPattern,
    branch: _Branch,
    flip: QuasimodoFlipReadiness | None,
) -> _Plan:
    cluster = pattern.cluster
    if cluster is None:
        if pattern.completion is not None:
            return _Plan(None, _Decision(pattern.completion.visible_bar, "no_cluster"))
        return _Plan(None, None, "awaiting_cluster")
    if rejection := _cluster_rejection(cluster, branch.strength):
        return _Plan(None, rejection)
    if cluster.strength_bar is None:
        return _Plan(None, None, "awaiting_follow_through")

    form = cluster.strength_bar
    pair = cluster.pair
    end = _incomplete_end(pattern, pair.c2_bar)
    if end is not None and end.bar <= form:
        return _Plan(None, _Decision(form, end.reason))
    zone = ZoneCandidate(
        bottom=pair.bottom,
        top=pair.top,
        side=pattern.side,
        form_bar=form,
        origin_bar=pattern.earliest_bar,
        setup_id=pattern.card_id,
    )
    return (
        _formed_flip_plan(detection, pattern, zone, end, flip)
        if flip is not None
        else _formed_plan(detection, pattern, zone, branch, end)
    )


def _earlier_rejection(
    pattern: QuasimodoPattern,
    branch: _Branch,
    before: int,
    flip: QuasimodoFlipReadiness | None,
) -> _Decision | None:
    # Eligibility can be settled before a cluster or its strength is visible.
    # Zone scheduling still applies already-known gates on the formation close.
    structure = pattern.structure_break_bar
    broken = (
        _Decision(max(pattern.card_id, structure), "structure_broken")
        if structure is not None
        else None
    )
    fresh = None if flip is None else _flip_veto(flip)
    recognition = _recognition_rejection(pattern, branch)
    return min(
        (
            item
            for item in (broken, fresh, recognition)
            if item is not None and item.bar < before
        ),
        key=lambda item: item.bar,
        default=None,
    )


def _post_completion_swings(
    detection: QuasimodoDetection, pattern: QuasimodoPattern, last: int
) -> tuple[tuple[Direction, Pivot], ...]:
    completion = pattern.completion
    if completion is None or last <= completion.bar:
        return ()
    pivots = detection.pivots
    first = bisect_right(pivots, completion.bar, key=lambda item: item[1].confirm_index)
    stop = bisect_right(pivots, last, lo=first, key=lambda item: item[1].confirm_index)
    return pivots[first:stop]


def _record_fakeouts(
    detection: QuasimodoDetection,
    pattern: QuasimodoPattern,
    swings: tuple[tuple[Direction, Pivot], ...],
) -> tuple[QuasimodoFakeout, ...]:
    completion = pattern.completion
    if completion is None:
        return ()
    sign = 1 if pattern.side == "short" else -1
    sell_level = sign * pattern.flip_level
    fakeouts = []
    for side, pivot in swings:
        p = pivot.extreme_index
        if side != pattern.side or p <= completion.bar:
            continue
        evidence = _fakeout_at_pivot(
            pivot,
            sign * detection.candles.close[p],
            sell_level,
            sign,
            detection.atr_values,
        )
        if evidence is not None:
            fakeouts.append(evidence)
    return tuple(fakeouts)


def _last_history_bar(
    terminal: OrderEvent | None, decision_bar: int | None, final_bar: int
) -> int:
    if terminal is not None:
        assert terminal.kind in _TERMINAL_EVENTS
        return terminal.bar - 1 if terminal.kind in _TOUCH_EVENTS else terminal.bar
    return final_bar if decision_bar is None else decision_bar


@dataclass
class _Setup:
    pattern: QuasimodoPattern
    plan: _Plan
    flip: QuasimodoFlipReadiness | None
    branch: _Branch
    formed: bool = False
    blocked: bool = False
    end_bar: int | None = None
    end_reason: str | None = None
    replacements: list[ReplaceOrder] = field(default_factory=list)
    point_flip: bool = False

    def _flip_evidence(self, intent: CardIntent | None) -> QuasimodoFlipEvidence:
        assert self.flip is not None
        decision = self.plan.decision
        geometry = None if decision is None or self.blocked else decision.geometry
        target = None
        row = None
        if self.replacements:
            last = self.replacements[-1]
            target, row = last.target_price, last.bar
        elif intent is not None and geometry is not None:
            target, row = intent.target_price, geometry.target_bar
        return QuasimodoFlipEvidence(
            self.flip, geometry, tuple(self.replacements), target, row
        )

    def _trigger_evidence(
        self, last: int, arm: int | None, terminal: OrderEvent | None
    ) -> QuasimodoFakeoutBreakEvidence:
        trigger = self.plan.trigger
        if trigger is not None and trigger.bar > last:
            trigger = None
        fresh = self.pattern.freshness_break_bar
        if fresh is not None and fresh > (last if arm is None else min(last, arm)):
            fresh = None
        use_up = (
            terminal
            if terminal is not None and terminal.kind in _TOUCH_EVENTS
            else None
        )
        return QuasimodoFakeoutBreakEvidence(trigger, fresh, use_up)

    def record(
        self,
        detection: QuasimodoDetection,
        events: tuple[OrderEvent, ...],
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
        n = len(detection.candles.ts)
        rejection = _earlier_rejection(
            self.pattern,
            self.branch,
            n if decided_at is None else decided_at,
            self.flip,
        )
        if rejection is not None:
            assert intent is None
            reason, decided_at, arm = rejection.reason, rejection.bar, None
        terminal = (
            next(
                (event for event in events[1:] if event.kind in _TERMINAL_EVENTS), None
            )
            if placed
            else None
        )
        last = _last_history_bar(terminal, decided_at, n - 1)
        swings = _post_completion_swings(detection, self.pattern, last)
        fakeouts = _record_fakeouts(detection, self.pattern, swings)
        at_arm = (
            tuple(fakeout for fakeout in fakeouts if fakeout.pivot.confirm_index <= arm)
            if arm is not None
            else ()
        )
        common = (
            self.pattern,
            self.branch.hypothesis,
            placed,
            reason,
            decided_at,
            zone.form_bar if self.formed and zone is not None else None,
            self.end_bar,
            self.end_reason,
            arm,
            at_arm,
            fakeouts,
            swings,
            intent,
            events,
        )
        if self.flip is not None:
            return QuasimodoVariantRecord(
                *common, self._flip_evidence(intent), terminal
            )
        if self.branch.prior_highs is not None:
            return QuasimodoPriorHighRecord(*common, self.branch.prior_highs, terminal)
        if self.branch.trigger_bars is not None:
            return QuasimodoFakeoutBreakRecord(
                *common, self._trigger_evidence(last, arm, terminal), terminal
            )
        return QuasimodoRecord(*common)


def _setup(
    detection: QuasimodoDetection, pattern: QuasimodoPattern, branch: _Branch
) -> _Setup:
    flip = (
        _flip_readiness(detection, pattern)
        if branch.hypothesis == "H-045B@R12"
        else None
    )
    return _Setup(pattern, _plan(detection, pattern, branch, flip), flip, branch)


def _branches(
    detection: QuasimodoDetection, hypothesis: Hypothesis
) -> tuple[_Branch, ...]:
    if hypothesis == "H-045D@R12":
        sides = {
            side: tuple(pivot for kind, pivot in detection.pivots if kind == side)
            for side in ("short", "long")
        }
        return tuple(
            _Branch(hypothesis, _prior_highs(detection, pattern, sides[pattern.side]))
            for pattern in detection.patterns
        )
    if hypothesis == "H-045E@R12":
        bullish = {
            "short": _EngulfingBars.from_candles(
                detection.candles, "long", detection.atr_values
            ),
            "long": _EngulfingBars.from_candles(
                detection.candles, "short", detection.atr_values
            ),
        }
        return tuple(
            _Branch(hypothesis, trigger_bars=bullish[pattern.side])
            for pattern in detection.patterns
        )
    return (_Branch(hypothesis),) * len(detection.patterns)


def _setups(
    detection: QuasimodoDetection, hypothesis: Hypothesis
) -> tuple[_Setup, ...]:
    return tuple(
        _setup(detection, pattern, branch)
        for pattern, branch in zip(
            detection.patterns, _branches(detection, hypothesis), strict=True
        )
    )


class _QuasimodoPolicy:
    def __init__(
        self,
        detection: QuasimodoDetection,
        setups: tuple[_Setup, ...],
        *,
        point_controls: bool = False,
    ) -> None:
        self.detection = detection
        self.setups = setups
        self.point_controls = point_controls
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

    def _resting_actions(self, bar: int) -> list[CardIntent | CardOrderAction]:
        actions: list[CardIntent | CardOrderAction] = []
        resting = self.resting.items()
        ordered = (
            sorted(resting, key=lambda item: _formation_key(item[1]))
            if self.point_controls and len(resting) > 1
            else tuple(resting)
        )
        for setup_id, setup in ordered:
            if _cancelled(
                self.detection,
                setup.pattern,
                bar,
                flip=setup.flip is not None,
                point_flip=setup.point_flip,
            ):
                actions.append(CancelOrder(bar, setup_id))
                self._end(setup, bar, "cancelled")
            elif (setup.flip is not None or setup.point_flip) and (
                action := self._replace_target(setup, setup_id, bar)
            ) is not None:
                actions.append(action)
        return actions

    def _replace_target(
        self, setup: _Setup, setup_id: int, bar: int
    ) -> ReplaceOrder | None:
        decision = setup.plan.decision
        assert decision is not None and decision.intent is not None
        intent = decision.intent
        previous = setup.replacements[-1] if setup.replacements else intent
        target = previous.target_price
        assert target is not None
        action = _replace_improved_target(
            self.detection.candles, bar, setup_id, intent, target
        )
        if action is not None:
            setup.replacements.append(action)
        return action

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
        orders = self._resting_actions(bar)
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
            setup.record(self.detection, tuple(linked[setup.pattern.card_id]))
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
    policy = _QuasimodoPolicy(detection, _setups(detection, hypothesis))
    sim = run_policy(detection.candles, policy, detection.atr_values, config)
    return QuasimodoRun(hypothesis, policy.records(sim.events), sim)


def _run_weak_base(
    detection: QuasimodoDetection, config: SimConfig
) -> SimResult[CardIntent]:
    branch = _Branch("base", strength="weak")
    setups = tuple(_setup(detection, pattern, branch) for pattern in detection.patterns)
    policy = _QuasimodoPolicy(detection, setups)
    return run_policy(detection.candles, policy, detection.atr_values, config)
