"""Apply H-046 formation, freshness and running leg-out targets at closes."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite

from engine.cards._run import _RISK_FRACTION
from engine.cards._swing import DOWN, UNDEFINED, UP
from engine.cards.live_zones import ZoneCandidate, filter_live_zones
from engine.cards.midzone import (
    MidzoneDetection,
    MidzoneObservation,
    MidzoneRecord,
    MidzoneRun,
)
from engine.sim import CardIntent, OrderEvent, ReplaceOrder, SimConfig, run_policy

_LIFE_ROWS = 50
_STOP_ATR = 0.05
_TERMINAL_EVENTS = {"filled", "both_sides", "skipped_busy", "rejected", "expired"}


@dataclass(frozen=True, slots=True)
class _Veto:
    reason: str
    bar: int | None


def _recognition_veto(observation: MidzoneObservation) -> _Veto | None:
    pair, leg = observation.pair, observation.leg_in
    pair_checks = (
        (leg.origin_bar is None, "insufficient_leg_history"),
        (leg.atr is None, "atr_unavailable_leg"),
        (leg.valid is False, "leg_too_small"),
        (observation.c2_atr is None, "atr_unavailable_c2"),
        (observation.c2_marubozu is False, "c2_range_too_small"),
        (observation.width_valid is False, "zone_too_wide"),
    )
    for failed, reason in pair_checks:
        if failed:
            return _Veto(reason, pair.c2_bar)
    follow = observation.follow
    if follow is None:
        return _Veto("awaiting_follow", None)
    required_state = DOWN if pair.side == "short" else UP
    follow_checks = (
        (follow.strength == "weak", "weak_follow"),
        (follow.strength == "unknown", "atr_unavailable_follow"),
        (follow.trend == UNDEFINED, "trend_undefined"),
        (follow.trend != required_state, "trend_opposite"),
    )
    for failed, reason in follow_checks:
        if failed:
            return _Veto(reason, follow.bar)
    return None


def _zone(observation: MidzoneObservation) -> ZoneCandidate:
    pair, leg, follow = observation.pair, observation.leg_in, observation.follow
    assert leg.origin_bar is not None and follow is not None
    return ZoneCandidate(
        bottom=pair.bottom,
        top=pair.top,
        side=pair.side,
        form_bar=follow.bar,
        origin_bar=leg.origin_bar,
        setup_id=pair.c2_bar,
    )


def _initial_order(observation: MidzoneObservation, length: int) -> CardIntent | _Veto:
    pair, follow = observation.pair, observation.follow
    assert follow is not None
    bar = follow.bar
    if bar + 1 >= length:
        return _Veto("no_next_bar", bar)
    if follow.atr is None:
        return _Veto("atr_unavailable_stop", bar)
    buffer = _STOP_ATR * follow.atr
    if pair.side == "short":
        entry, stop, target = pair.bottom, pair.top + buffer, follow.low
        sign = -1
    else:
        entry, stop, target = pair.top, pair.bottom - buffer, follow.high
        sign = 1
    if not isfinite(stop) or not isfinite(entry) or sign * stop >= sign * entry:
        return _Veto("invalid_stop", bar)
    if not isfinite(target) or sign * target <= sign * entry:
        return _Veto("no_positive_reward_target", bar)
    return CardIntent(
        bar,
        pair.side,
        "limit",
        entry,
        stop,
        _RISK_FRACTION,
        target_price=target,
        pending_bars=_LIFE_ROWS,
    )


@dataclass(slots=True)
class _Setup:
    observation: MidzoneObservation
    veto: _Veto | None
    form_bar: int | None = None
    intent: CardIntent | None = None
    replacements: list[ReplaceOrder] = field(default_factory=list)
    events: list[OrderEvent] = field(default_factory=list)

    def record(self) -> MidzoneRecord:
        placement = next((e for e in self.events if e.kind == "placed"), None)
        terminal = next((e for e in self.events if e.kind in _TERMINAL_EVENTS), None)
        veto = self.veto
        if terminal is not None and placement is None:
            assert terminal.kind == "both_sides"
            veto = _Veto(terminal.kind, terminal.bar)
        end_bar, end_reason = self._logical_end(terminal, veto)
        return MidzoneRecord(
            self.observation,
            veto.reason if veto is not None else None,
            veto.bar if veto is not None else self.form_bar,
            self.form_bar,
            placement.bar if placement is not None else None,
            end_bar,
            end_reason,
            self.intent,
            tuple(self.replacements),
            placement,
            terminal,
            tuple(self.events),
        )

    def _logical_end(
        self, terminal: OrderEvent | None, veto: _Veto | None
    ) -> tuple[int | None, str | None]:
        if terminal is not None and terminal.reason != "end_of_data":
            return terminal.bar, terminal.reason or terminal.kind
        if self.form_bar is not None and veto is not None:
            return veto.bar, veto.reason
        return None, None


class _MidzonePolicy:
    def __init__(self, detection: MidzoneDetection) -> None:
        self.candles = detection.candles
        self.length = len(self.candles.ts)
        self.setups = tuple(
            _Setup(observation, _recognition_veto(observation))
            for observation in detection.observations
        )
        self.formations: dict[int, list[tuple[_Setup, ZoneCandidate]]] = defaultdict(
            list
        )
        for setup in self.setups:
            if setup.veto is None:
                zone = _zone(setup.observation)
                self.formations[zone.form_bar].append((setup, zone))
        self.active: dict[int, ZoneCandidate] = {}
        self.resting: dict[int, _Setup] = {}
        self.submissions: list[_Setup] = []

    def _consume(self, events: Sequence[OrderEvent]) -> None:
        for event in events:
            setup = self.submissions[event.intent_index]
            if event.kind == "placed":
                assert event.setup_id is not None
                self.resting[event.setup_id] = setup
            elif event.kind in _TERMINAL_EVENTS:
                assert event.setup_id is not None
                self.resting.pop(event.setup_id, None)
                self.active.pop(setup.observation.pair.c2_bar, None)

    def _improved_target(self, setup: _Setup, bar: int) -> float | None:
        intent = setup.intent
        assert intent is not None
        last = setup.replacements[-1] if setup.replacements else intent
        target = last.target_price
        assert target is not None
        if intent.direction == "short":
            low = float(self.candles.low[bar])
            return low if low < target else None
        high = float(self.candles.high[bar])
        return high if high > target else None

    def _replacements(self, bar: int) -> list[ReplaceOrder]:
        if bar + 1 >= self.length:
            return []
        actions = []
        for setup_id, setup in self.resting.items():
            intent = setup.intent
            assert intent is not None and intent.pending_bars is not None
            remaining = intent.bar + intent.pending_bars - bar
            if remaining <= 0:
                continue
            target = self._improved_target(setup, bar)
            if target is None:
                continue
            action = ReplaceOrder(
                bar,
                setup_id,
                entry_level=intent.entry_level,
                stop_level=intent.stop_level,
                target_price=target,
                pending_bars=remaining,
            )
            actions.append(action)
            setup.replacements.append(action)
        return actions

    def _form(self, bar: int) -> list[CardIntent]:
        batch = self.formations.get(bar)
        if not batch:
            return []
        candidates = {zone.setup_id: setup for setup, zone in batch}
        accepted = filter_live_zones(
            (*self.active.values(), *(zone for _, zone in batch))
        )
        orders = []
        for zone in accepted:
            setup = candidates.pop(zone.setup_id, None)
            if setup is None:
                continue
            setup.form_bar = bar
            order = _initial_order(setup.observation, self.length)
            if isinstance(order, _Veto):
                setup.veto = order
                continue
            self.active[zone.setup_id] = zone
            self.submissions.append(setup)
            setup.intent = order
            orders.append(order)
        for setup in candidates.values():
            setup.veto = _Veto("live_overlap", bar)
        return orders

    def on_bar(
        self, bar: int, events: Sequence[OrderEvent]
    ) -> Sequence[CardIntent | ReplaceOrder]:
        """Use zero-based close events to retire, replace and submit orders."""
        self._consume(events)
        return [*self._replacements(bar), *self._form(bar)]

    def records(self, events: tuple[OrderEvent, ...]) -> tuple[MidzoneRecord, ...]:
        """Link the simulator event ledger, including end-of-data events."""
        for event in events:
            self.submissions[event.intent_index].events.append(event)
        return tuple(setup.record() for setup in self.setups)


def _run_midzone(detection: MidzoneDetection, config: SimConfig) -> MidzoneRun:
    policy = _MidzonePolicy(detection)
    sim = run_policy(detection.candles, policy, detection.atr_values, config)
    return MidzoneRun(policy.records(sim.events), sim)
