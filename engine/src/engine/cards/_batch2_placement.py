"""Quasimodo point controls and the @R12 placement-date join."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from engine.cards._batch2_sample import _WINDOW_START_DAY, _WINDOW_STOP_DAY
from engine.cards._quasimodo_policy import (
    _Arm,
    _Branch,
    _branches,
    _cancelled,
    _Decision,
    _limit_at_arm,
    _Plan,
    _primary_arm,
    _QuasimodoPolicy,
    _recognition_rejection,
    _Setup,
)
from engine.cards._types import _Prices
from engine.cards.live_zones import ZoneCandidate
from engine.cards.quasimodo import (
    _ZONE_LIFE,
    Hypothesis,
    QuasimodoDetection,
    QuasimodoPattern,
    QuasimodoPriorHighRecord,
    QuasimodoRun,
    _first_true,
)
from engine.data import Candles
from engine.sim import CardIntent, Direction, SimConfig, SimResult, run_policy

_SIDES: tuple[Direction, Direction] = ("long", "short")
_FLIP: Final = "H-045B@R12"


@dataclass(frozen=True, slots=True)
class _PlacementWindow:
    first: int
    stop: int

    @classmethod
    def from_dates(cls, dates: NDArray[np.datetime64]) -> _PlacementWindow:
        # The ET clock produces ordered date keys, including across feed gaps.
        return cls(
            int(dates.searchsorted(_WINDOW_START_DAY)),
            int(dates.searchsorted(_WINDOW_STOP_DAY)),
        )

    def contains(self, row: int) -> bool:
        return self.first <= row < self.stop

    def intersects(self, first: int, last: int) -> bool:
        return max(self.first, first) <= min(self.stop - 1, last)


@dataclass(frozen=True, slots=True)
class _PlacementOrigin:
    card_id: int
    side: Direction
    history_bar: int


@dataclass(frozen=True, slots=True)
class _Placement:
    setup_id: int
    origin: _PlacementOrigin
    submission_bar: int
    fill_bar: int | None = None

    @property
    def credit_bar(self) -> int:
        return self.submission_bar if self.fill_bar is None else self.fill_bar


def _placement_ledger(
    sim: SimResult[CardIntent], sources: Mapping[int, _PlacementOrigin]
) -> tuple[_Placement, ...]:
    placed: dict[int, _Placement] = {}
    for event in sim.events:
        if event.kind not in ("placed", "filled"):
            continue
        setup_id = event.setup_id
        assert setup_id is not None
        if event.kind == "placed":
            assert setup_id not in placed
            placed[setup_id] = _Placement(
                setup_id, sources[event.intent_index], event.bar
            )
        else:
            placement = placed[setup_id]
            assert placement.fill_bar is None and placement.submission_bar < event.bar
            placed[setup_id] = replace(placement, fill_bar=event.bar)
    event_fills = {
        key: item.fill_bar for key, item in placed.items() if item.fill_bar is not None
    }
    actual_fills = {trade.setup_id: trade.fill_bar for trade in sim.trades}
    actual_fills.update(
        (position.setup_id, position.fill_bar) for position in sim.open_at_end
    )
    if event_fills != actual_fills:
        raise ValueError(
            "R12 placement ledger does not match the replay's actual fills"
        )
    return tuple(placed.values())


def _primary_placements(run: QuasimodoRun) -> tuple[_Placement, ...]:
    sources = {}
    for record in run.records:
        if not record.eligible:
            continue
        pattern = record.pattern
        history = (
            record.evidence.gap_start_bar
            if isinstance(record, QuasimodoPriorHighRecord)
            else pattern.earliest_bar
        )
        sources[record.events[0].intent_index] = _PlacementOrigin(
            pattern.card_id, pattern.side, history
        )
    return _placement_ledger(run.sim, sources)


def _credited_ids(
    placements: Sequence[_Placement], window: _PlacementWindow
) -> tuple[frozenset[int], frozenset[int]]:
    credited: dict[Direction, set[int]] = {"long": set(), "short": set()}
    for placement in placements:
        if window.contains(placement.credit_bar):
            credited[placement.origin.side].add(placement.origin.card_id)
    return frozenset(credited["long"]), frozenset(credited["short"])


@dataclass(frozen=True, slots=True)
class _ControlPlan:
    pattern: QuasimodoPattern
    zone: ZoneCandidate
    intent: CardIntent
    branch: _Branch

    @property
    def last_live_bar(self) -> int:
        assert self.intent.pending_bars is not None
        return self.intent.bar + self.intent.pending_bars


@dataclass(frozen=True, slots=True)
class _ControlReplay:
    sim: SimResult[CardIntent]
    placements: tuple[_Placement, ...]


def _sell_prices(candles: Candles) -> dict[Direction, _Prices]:
    return {
        "short": _Prices.for_side(candles, "long"),
        "long": _Prices.for_side(candles, "short"),
    }


def _control_intent(
    detection: QuasimodoDetection, pattern: QuasimodoPattern, a: int, e: int, flip: bool
) -> CardIntent | None:
    candles = detection.candles
    if candles.high[a] <= candles.low[a] or _cancelled(
        detection, pattern, a, point_flip=flip
    ):
        return None
    levels = (
        (pattern.flip_level, pattern.qml) if flip else (pattern.qml, pattern.head.price)
    )
    return _limit_at_arm(detection, pattern, a, e, levels).intent


def _control_arm(
    detection: QuasimodoDetection,
    pattern: QuasimodoPattern,
    branch: _Branch,
    prices: _Prices,
) -> _Arm | None:
    completion = pattern.completion
    assert completion is not None
    b, form = completion.bar, completion.visible_bar
    horizon = len(detection.candles.ts) - 1
    last = min(b + _ZONE_LIFE, horizon)
    if form >= last:
        return None

    sign = 1 if pattern.side == "short" else -1
    level = sign * pattern.qml
    flip = branch.hypothesis == _FLIP
    if flip:
        level = min(level, sign * pattern.flip_level)
    stale = _first_true(prices.high[b + 1 : last + 1] >= level, b + 1)
    point = replace(pattern, freshness_break_bar=stale)
    arm = _Arm(form) if flip else _primary_arm(detection, point, form, branch)
    if arm is None or arm.reason is not None or arm.bar >= last:
        return None
    if stale is not None and stale <= arm.bar:
        return None
    broken = pattern.structure_break_bar
    return None if broken is not None and broken < arm.bar else arm


def _control_plan(
    detection: QuasimodoDetection,
    pattern: QuasimodoPattern,
    branch: _Branch,
    prices: _Prices,
) -> _ControlPlan | None:
    completion = pattern.completion
    if completion is None or _recognition_rejection(pattern, branch) is not None:
        return None
    arm = _control_arm(detection, pattern, branch, prices)
    if arm is None:
        return None
    intent = _control_intent(
        detection,
        pattern,
        arm.bar,
        completion.bar + _ZONE_LIFE,
        branch.hypothesis == _FLIP,
    )
    if intent is None:
        return None
    zone = ZoneCandidate(
        bottom=pattern.qml,
        top=pattern.qml,
        side=pattern.side,
        form_bar=completion.visible_bar,
        origin_bar=pattern.earliest_bar,
        setup_id=pattern.card_id,
    )
    return _ControlPlan(pattern, zone, intent, branch)


def _control_plans(
    detection: QuasimodoDetection, hypothesis: Hypothesis
) -> tuple[_ControlPlan, ...]:
    prices = _sell_prices(detection.candles)
    plans = []
    for pattern, branch in zip(
        detection.patterns, _branches(detection, hypothesis), strict=True
    ):
        if plan := _control_plan(detection, pattern, branch, prices[pattern.side]):
            plans.append(plan)
    return tuple(
        sorted(
            plans,
            key=lambda plan: (
                plan.intent.bar,
                plan.zone.origin_bar,
                plan.zone.setup_id,
            ),
        )
    )


def _point_setup(plan: _ControlPlan) -> _Setup:
    intent = plan.intent
    return _Setup(
        plan.pattern,
        _Plan(plan.zone, _Decision(intent.bar, intent=intent), arm_bar=intent.bar),
        None,
        plan.branch,
        point_flip=plan.branch.hypothesis == _FLIP,
    )


def _control_origin(setup: _Setup) -> _PlacementOrigin:
    pattern, prior = setup.pattern, setup.branch.prior_highs
    history = pattern.earliest_bar if prior is None else prior.gap_start_bar
    return _PlacementOrigin(pattern.card_id, pattern.side, history)


def _replay_controls(
    detection: QuasimodoDetection, plans: Sequence[_ControlPlan], config: SimConfig
) -> _ControlReplay:
    policy = _QuasimodoPolicy(
        detection, tuple(map(_point_setup, plans)), point_controls=True
    )
    sim = run_policy(detection.candles, policy, detection.atr_values, config)
    sources = {
        index: _control_origin(item) for index, item in enumerate(policy.submissions)
    }
    return _ControlReplay(sim, _placement_ledger(sim, sources))
