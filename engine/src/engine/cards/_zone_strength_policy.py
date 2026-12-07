"""Form H-054 zones and link A's first-return evidence to the R12 ledger."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite

from engine.cards._run import _RISK_FRACTION, _TARGET_MULTIPLE
from engine.cards.inputs import available_atr
from engine.cards.live_zones import ZoneCandidate, filter_live_zones
from engine.cards.zone_strength import (
    _HYPOTHESIS,
    ZoneStrengthDetection,
    ZoneStrengthEvidence,
    ZoneStrengthObservation,
    ZoneStrengthRecord,
    ZoneStrengthRun,
    _departure,
    _RevisitWindow,
    _time_grade,
)
from engine.indicators import FloatArray
from engine.sim import CardIntent, OrderEvent, SimConfig, round_order_level, run_policy
from engine.sim.simulator import OpenPosition, TradeRecord

_LIFE_ROWS = 100
_STOP_ATR = 0.05
_TOUCH_EVENTS = {"filled", "both_sides", "skipped_busy", "rejected"}
_TERMINALS = _TOUCH_EVENTS | {"expired", "cancelled"}
type _Position = TradeRecord[CardIntent] | OpenPosition[CardIntent]


def _order(
    observation: ZoneStrengthObservation, value: float | None
) -> CardIntent | str:
    if value is None:
        return "atr_unavailable_at_arm"
    span = observation.span
    assert span is not None
    buffer = _STOP_ATR * value
    if observation.side == "support":
        entry, stop, sign = span.top, span.bottom - buffer, 1
    else:
        entry, stop, sign = span.bottom, span.top + buffer, -1
    if not isfinite(stop) or sign * stop >= sign * entry:
        return "invalid_order_geometry"
    return CardIntent(
        observation.form_bar,
        observation.direction,
        "limit",
        entry,
        stop,
        _RISK_FRACTION,
        target_multiple=_TARGET_MULTIPLE,
        pending_bars=_LIFE_ROWS,
    )


def _key(zone: ZoneCandidate) -> tuple[int, int, int]:
    return zone.form_bar, zone.origin_bar, zone.setup_id


def _blocking_ids(
    zone: ZoneCandidate, accepted: Sequence[ZoneCandidate]
) -> tuple[int, ...]:
    # The filter supplies the decision. Recover its witnesses from the same batch.
    return tuple(
        prior.setup_id
        for prior in accepted
        if prior.side == zone.side
        and _key(prior) < _key(zone)
        and (prior.end_bar is None or zone.form_bar < prior.end_bar)
        and zone.bottom <= prior.top
        and prior.bottom <= zone.top
    )


@dataclass(slots=True)
class _Setup:
    observation: ZoneStrengthObservation
    zone: ZoneCandidate | None
    reason: str | None
    order: CardIntent | None = None
    blocking_ids: tuple[int, ...] = ()
    formed: bool = False
    events: list[OrderEvent] = field(default_factory=list)

    @property
    def intent(self) -> CardIntent | None:
        return self.order if self.formed else None

    def logical_end(self, terminal: OrderEvent | None) -> tuple[int | None, str | None]:
        if terminal is not None and terminal.reason != "end_of_data":
            return terminal.bar, terminal.reason or terminal.kind
        if self.formed and self.zone is not None and self.zone.end_bar is not None:
            return self.zone.end_bar, self.reason
        return None, None


def _prepare_setup(observation: ZoneStrengthObservation, values: FloatArray) -> _Setup:
    if observation.reason is not None:
        return _Setup(observation, None, observation.reason)

    span = observation.span
    assert span is not None
    bar = observation.form_bar
    order = _order(observation, available_atr(values, bar))
    if isinstance(order, str):
        intent, reason = None, order
    else:
        intent, reason = order, None
    # This end is known from the close. T1 can end a viable zone only after
    # the formation pass admits it.
    zone = ZoneCandidate(
        bottom=span.bottom,
        top=span.top,
        side=observation.direction,
        form_bar=bar,
        origin_bar=span.first_bar,
        setup_id=observation.setup_id,
        end_bar=bar if reason is not None else None,
    )
    return _Setup(observation, zone, reason, intent)


@dataclass(frozen=True, slots=True)
class _Ledger:
    detection: ZoneStrengthDetection
    positions: dict[int | None, _Position]
    digits: int

    def record(self, setup: _Setup) -> ZoneStrengthRecord:
        observation = setup.observation
        bar = observation.form_bar
        placement = next(
            (event for event in setup.events if event.kind == "placed"), None
        )
        terminal = next(
            (event for event in setup.events if event.kind in _TERMINALS), None
        )
        end, end_reason = setup.logical_end(terminal)
        reason = setup.reason
        if terminal is not None and placement is None:
            assert terminal.kind == "both_sides"
            reason = "both_sides_submission"
        position = (
            self.positions.get(placement.setup_id) if placement is not None else None
        )
        risk, target = self._fill_geometry(position)
        touch = (
            terminal.bar
            if placement and terminal and terminal.kind in _TOUCH_EVENTS
            else None
        )
        life_end = bar + _LIFE_ROWS if setup.formed else None
        evidence = (
            self._evidence(setup, life_end, touch, risk)
            if life_end is not None
            else None
        )
        return ZoneStrengthRecord(
            observation,
            observation.direction,
            reason,
            bar,
            setup.blocking_ids,
            bar if setup.formed else None,
            life_end,
            end,
            end_reason,
            setup.intent.bar if setup.intent is not None else None,
            setup.intent,
            placement,
            terminal,
            tuple(setup.events),
            target,
            evidence,
        )

    def _fill_geometry(
        self, position: _Position | None
    ) -> tuple[float | None, float | None]:
        if position is None:
            return None, None
        intent = position.intent
        stop = (
            position.initial_stop
            if isinstance(position, TradeRecord)
            else position.stop_loss
        )
        risk = abs(position.entry_price - stop)
        sign = 1 if intent.direction == "long" else -1
        assert intent.target_multiple is not None
        target = position.entry_price + sign * intent.target_multiple * risk
        return risk, round_order_level(
            target, digits=self.digits, direction=intent.direction, role="target"
        )

    def _evidence(
        self,
        setup: _Setup,
        life_end: int,
        touch: int | None,
        risk: float | None,
    ) -> ZoneStrengthEvidence:
        observation = setup.observation
        candles = self.detection.candles
        bar, span = observation.form_bar, observation.span
        assert span is not None
        value = available_atr(self.detection.atr_values, bar)
        window = _RevisitWindow(candles, observation, value)
        hits = window.hits(min(life_end, len(candles.ts) - 1))
        # Start an episode at the first hit and after each gap in the hit sequence.
        previous_hits = (bar - 1, *hits[:-1]) if hits else ()
        revisits = tuple(
            window.witness(row)
            for previous, row in zip(previous_hits, hits, strict=True)
            if row > previous + 1
        )
        intent = setup.intent
        intended = None
        if intent is not None and intent.entry_level is not None:
            distance = abs(intent.entry_level - intent.stop_level)
            intended = distance if isfinite(distance) else None
        return ZoneStrengthEvidence(
            _time_grade(span),
            _departure(candles, observation),
            hits,
            revisits,
            window.witness(touch) if touch is not None else None,
            value,
            intended,
            risk,
        )


class _ZoneStrengthPolicy:
    def __init__(self, detection: ZoneStrengthDetection) -> None:
        self.last_bar = len(detection.candles.ts) - 1
        self.setups = tuple(
            _prepare_setup(obs, detection.atr_values) for obs in detection.observations
        )
        self.formations: dict[int, dict[int, _Setup]] = defaultdict(dict)
        for setup in self.setups:
            if setup.zone is not None:
                self.formations[setup.zone.form_bar][setup.zone.setup_id] = setup
        self.active: dict[int, ZoneCandidate] = {}
        self.submissions: list[_Setup] = []

    def _arm(self, setup: _Setup, zone: ZoneCandidate) -> CardIntent | None:
        setup.formed = True
        intent = setup.intent
        if intent is None:
            return None
        if zone.form_bar == self.last_bar:
            setup.reason = "no_next_bar"
            return None
        self.active[zone.setup_id] = zone
        self.submissions.append(setup)
        return intent

    def _form(self, batch: dict[int, _Setup]) -> list[CardIntent]:
        accepted = filter_live_zones(
            (
                *self.active.values(),
                *(setup.zone for setup in batch.values() if setup.zone is not None),
            )
        )
        orders = []
        rejected = batch.keys() - {zone.setup_id for zone in accepted}
        for setup_id in rejected:
            blocked = batch[setup_id]
            assert blocked.zone is not None
            blocked.reason = "live_overlap"
            blocked.blocking_ids = _blocking_ids(blocked.zone, accepted)
        for zone in accepted:
            setup = batch.get(zone.setup_id)
            if setup is not None and (intent := self._arm(setup, zone)) is not None:
                orders.append(intent)
        return orders

    def on_bar(self, bar: int, events: Sequence[OrderEvent]) -> Sequence[CardIntent]:
        """Retire terminal orders before filtering new formations at this close."""
        for event in events:
            if event.kind in _TERMINALS:
                setup = self.submissions[event.intent_index]
                self.active.pop(setup.observation.setup_id, None)
        batch = self.formations.get(bar)
        return [] if batch is None else self._form(batch)


def _run_zone_strength(
    detection: ZoneStrengthDetection, config: SimConfig
) -> ZoneStrengthRun:
    policy = _ZoneStrengthPolicy(detection)
    sim = run_policy(detection.candles, policy, detection.atr_values, config)
    for event in sim.events:
        policy.submissions[event.intent_index].events.append(event)
    fills: tuple[_Position, ...] = (*sim.trades, *sim.open_at_end)
    positions = {position.setup_id: position for position in fills}
    assert config.digits is not None
    ledger = _Ledger(detection, positions, config.digits)
    return ZoneStrengthRun(_HYPOTHESIS, tuple(map(ledger.record, policy.setups)), sim)
