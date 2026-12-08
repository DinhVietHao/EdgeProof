"""H-055C congestion and H-055R return plans and close actions."""

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal

from engine.cards._damir_retest_evidence import (
    CongestionCancel,
    DamirBreak,
    DamirBreakLeg,
    DamirBreakWindow,
    DamirCongestionRecord,
    DamirReturnRecord,
    DamirVariantLevel,
    VariantReason,
)
from engine.cards.damir_box import DamirBox, PreparedDamirInputs
from engine.cards.inputs import available_atr
from engine.data import Candles
from engine.sim import CancelOrder, CardIntent, OrderEvent, ReplaceOrder
from engine.sim._price_grid import round_order_level
from engine.sim.simulator import _TERMINAL_SETUP_KINDS

_DEPTH_DELAY = 2
_STOP_ATR = 0.05
_RISK = 0.01
_TARGET_MULTIPLE = 2.0
_SLOW_RATIO = 0.5
_MAX_RATIO = 0.8
_MIN_INSIDE = 3


def _far_stop(box: DamirBox, first: DamirBreak) -> float:
    pad = _STOP_ATR * first.atr
    return box.top + pad if first.side == "down" else box.bottom - pad


def _ratio(
    leg: DamirBreakLeg, first: DamirBreak, response: float, row: int
) -> float | None:
    if leg.speed is None or leg.end is None or row <= leg.end.extreme_index:
        return None
    distance = (
        response - leg.end.price if first.side == "down" else leg.end.price - response
    )
    ratio = (distance / (row - leg.end.extreme_index)) / leg.speed
    return ratio if isfinite(ratio) else None


@dataclass(frozen=True, slots=True)
class _VariantInputs:
    prepared: PreparedDamirInputs
    box: DamirBox
    first: DamirBreak
    window: DamirBreakWindow
    digits: int

    @property
    def candles(self) -> Candles:
        return self.prepared.candles

    @property
    def last(self) -> int:
        return len(self.candles.ts) - 1

    def level(
        self, row: int, entry: float | None, stop: float, life: int | None
    ) -> DamirVariantLevel:
        direction = self.first.direction
        return DamirVariantLevel(
            row,
            entry,
            stop,
            None
            if entry is None
            else round_order_level(
                entry, digits=self.digits, direction=direction, role="entry"
            ),
            round_order_level(
                stop, digits=self.digits, direction=direction, role="stop"
            ),
            life,
        )


@dataclass(frozen=True, slots=True)
class _OrderPlan:
    levels: tuple[DamirVariantLevel, ...]
    cancel: tuple[int, CongestionCancel] | None = None

    def intent(self, first: DamirBreak) -> CardIntent:
        arm = self.levels[0]
        return CardIntent(
            arm.bar,
            first.direction,
            "market" if arm.entry is None else "stop",
            arm.entry,
            arm.stop,
            _RISK,
            target_multiple=_TARGET_MULTIPLE,
            pending_bars=arm.life,
        )


@dataclass(frozen=True, slots=True)
class _InsideRun:
    start: int
    end: int
    terminal: int | None
    terminal_reason: Literal["terminal", "adverse_terminal", "eligibility"] | None
    adverse: bool


def _eligibility_end(inputs: _VariantInputs) -> int | None:
    closes = inputs.candles.close
    rows = range(inputs.first.bar + 1, inputs.window.last_observed_bar + 1)
    if inputs.first.side == "down":
        return next((row for row in rows if closes[row] >= inputs.box.bottom), None)
    return next((row for row in rows if closes[row] <= inputs.box.top), None)


def _ended_run(
    inputs: _VariantInputs, start: int, terminal: int, eligibility: bool
) -> _InsideRun:
    candles = inputs.candles
    rows = slice(start, terminal)
    close = candles.close[terminal]
    adverse = bool(
        close > candles.high[rows].max()
        if inputs.first.side == "down"
        else close < candles.low[rows].min()
    )
    reason: Literal["terminal", "adverse_terminal", "eligibility"] = "terminal"
    if eligibility:
        reason = "eligibility"
    elif adverse:
        reason = "adverse_terminal"
    return _InsideRun(start, terminal - 1, terminal, reason, adverse)


def _inside_runs(
    inputs: _VariantInputs, eligibility_end: int | None
) -> Iterator[_InsideRun]:
    end = inputs.window.break_leg.end
    assert end is not None
    start = None
    candles = inputs.candles
    last = inputs.window.last_observed_bar
    for row in range(end.confirm_index + 1, last + 1):
        # This is H-042's raw inclusive close test, excluding the reference row.
        inside = candles.low[row - 1] <= candles.close[row] <= candles.high[row - 1]
        ends_eligibility = row == eligibility_end
        if inside and not ends_eligibility:
            start = row if start is None else start
            continue
        if start is not None:
            yield _ended_run(inputs, start, row, ends_eligibility)
            start = None
        if ends_eligibility:
            return
    if start is not None:
        yield _InsideRun(start, last, None, None, False)


def _stop_updates(inputs: _VariantInputs, run: _InsideRun, confirm: int) -> _OrderPlan:
    first = inputs.first
    down = first.side == "down"
    prices = inputs.candles.low if down else inputs.candles.high
    extreme = float(
        prices[run.start : confirm + 1].min()
        if down
        else prices[run.start : confirm + 1].max()
    )
    protective_stop = _far_stop(inputs.box, first)
    levels: list[DamirVariantLevel] = []
    for row in range(confirm, min(run.end, first.window_end - 1) + 1):
        value = available_atr(inputs.prepared.atr_values, row)
        if value is None:
            return _OrderPlan(tuple(levels), (row, "atr_unavailable"))
        price = float(prices[row])
        extreme = min(extreme, price) if down else max(extreme, price)
        pad = _STOP_ATR * value
        entry = extreme - pad if down else extreme + pad
        risk = protective_stop - entry if down else entry - protective_stop
        if not isfinite(risk) or risk <= 0:
            return _OrderPlan(tuple(levels), (row, "invalid_order_geometry"))
        if row < inputs.last:
            levels.append(
                inputs.level(row, entry, protective_stop, first.window_end - row)
            )
    cancel = None
    if run.terminal is not None and run.terminal < first.window_end:
        assert run.terminal_reason is not None
        cancel = (run.terminal, run.terminal_reason)
    return _OrderPlan(tuple(levels), cancel)


def _plan_congestion(
    inputs: _VariantInputs, run: _InsideRun
) -> tuple[DamirCongestionRecord, _OrderPlan | None]:
    confirm = run.start + _MIN_INSIDE - 1
    record = DamirCongestionRecord(
        run.start,
        run.end,
        None,
        None,
        "unresolved",
        run.terminal,
        run.terminal_reason,
        run.adverse,
    )
    if confirm > run.end:
        if run.terminal is not None or run.end == inputs.first.window_end:
            record = replace(record, reason="too_few_inside")
        return record, None
    leg = inputs.window.break_leg
    assert leg.end is not None
    rows = slice(leg.end.extreme_index, confirm + 1)
    response = (
        float(inputs.candles.high[rows].max())
        if inputs.first.side == "down"
        else float(inputs.candles.low[rows].min())
    )
    ratio = _ratio(leg, inputs.first, response, confirm)
    record = replace(record, confirmation_bar=confirm, ratio=ratio)
    if ratio is None or ratio >= _SLOW_RATIO:
        return replace(record, reason="ratio_failed"), None
    if confirm == inputs.first.window_end:
        return replace(record, reason="window_end"), None
    return _congestion_order(inputs, run, record, confirm)


def _congestion_order(
    inputs: _VariantInputs, run: _InsideRun, record: DamirCongestionRecord, confirm: int
) -> tuple[DamirCongestionRecord, _OrderPlan | None]:
    plan = _stop_updates(inputs, run, confirm)
    if plan.levels:
        return replace(record, reason="armed"), plan
    if plan.cancel is not None:
        assert plan.cancel[1] in ("atr_unavailable", "invalid_order_geometry")
        return replace(record, reason=plan.cancel[1]), None
    return replace(record, reason="no_next_bar"), None


def _plan_congestions(
    inputs: _VariantInputs, eligibility: int | None
) -> Iterator[tuple[DamirCongestionRecord, _OrderPlan | None]]:
    window = inputs.window
    leg = window.break_leg
    if window.initiative_passed is not True or leg.end is None or leg.speed is None:
        return
    if eligibility is not None and eligibility <= leg.end.confirm_index:
        return
    for run in _inside_runs(inputs, eligibility):
        yield _plan_congestion(inputs, run)


def _return_signal(inputs: _VariantInputs, row: int) -> DamirReturnRecord:
    first, window = inputs.first, inputs.window
    leg = window.break_leg
    if (
        row < first.bar + _DEPTH_DELAY
        or leg.end is None
        or row < leg.end.confirm_index
        or row <= leg.end.extreme_index
    ):
        return DamirReturnRecord(row, None, "early_return")
    if window.initiative_passed is not True:
        return DamirReturnRecord(row, None, "depth_failed")
    if leg.speed is None:
        return DamirReturnRecord(row, None, "invalid_break_leg")
    ratio = _ratio(leg, first, float(inputs.candles.close[row]), row)
    reason: VariantReason = (
        "armed" if ratio is not None and ratio >= _MAX_RATIO else "ratio_failed"
    )
    return DamirReturnRecord(row, ratio, reason)


def _plan_return(
    inputs: _VariantInputs,
) -> tuple[DamirReturnRecord | None, _OrderPlan | None]:
    row = inputs.window.first_inside_bar
    if row is None:
        return None, None
    record = _return_signal(inputs, row)
    if record.reason != "armed":
        return record, None
    value = available_atr(inputs.prepared.atr_values, row)
    if value is None:
        return replace(record, reason="atr_unavailable"), None
    end = inputs.window.break_leg.end
    assert end is not None
    pad = _STOP_ATR * value
    stop = end.price - pad if inputs.first.side == "down" else end.price + pad
    if not isfinite(stop):
        return replace(record, reason="invalid_order_geometry"), None
    level = inputs.level(row, None, stop, None)
    if row == inputs.last:
        return replace(record, reason="no_next_bar", level=level), None
    return replace(record, level=level), _OrderPlan((level,))


type _PlanKey = tuple[int, int | None]  # box record index, then congestion index
type _CloseAction = DamirVariantLevel | CongestionCancel


class _VariantPolicy:
    """Replay close plans while the simulator owns touches and setup IDs."""

    def __init__(self) -> None:
        self.submissions: list[_PlanKey] = []
        self.plans: dict[_PlanKey, _OrderPlan] = {}
        self._arms: dict[int, list[tuple[_PlanKey, CardIntent]]] = defaultdict(list)
        self._actions: dict[int, list[tuple[_PlanKey, _CloseAction]]] = defaultdict(
            list
        )
        self._pending: dict[_PlanKey, int] = {}
        self._exhausted: set[int] = set()

    def add(self, key: _PlanKey, first: DamirBreak, plan: _OrderPlan) -> None:
        self.plans[key] = plan
        intent = plan.intent(first)
        self._arms[intent.bar].append((key, intent))
        for level in plan.levels[1:]:
            self._actions[level.bar].append((key, level))
        if plan.cancel is not None:
            row, reason = plan.cancel
            self._actions[row].append((key, reason))

    def _observe(self, events: Sequence[OrderEvent]) -> None:
        for event in events:
            if event.setup_id is None:
                continue
            key = self.submissions[event.intent_index]
            if event.kind == "placed":
                self._pending[key] = event.setup_id
            if event.kind not in _TERMINAL_SETUP_KINDS:
                continue
            resting_setup = self._pending.pop(key, None)
            # An opposing new submission has no resting order to touch.
            if resting_setup is not None and event.kind not in ("cancelled", "expired"):
                self._exhausted.add(key[0])

    def on_bar(
        self, bar: int, events: Sequence[OrderEvent]
    ) -> Sequence[CardIntent | CancelOrder | ReplaceOrder]:
        """Consume observed outcomes before applying the current close's plans."""
        self._observe(events)
        actions: list[CardIntent | CancelOrder | ReplaceOrder] = []
        for key, action in self._actions.pop(bar, ()):
            setup = self._pending.get(key)
            if setup is None:
                continue
            if isinstance(action, DamirVariantLevel):
                actions.append(
                    ReplaceOrder(
                        bar,
                        setup,
                        entry_level=action.entry,
                        stop_level=action.stop,
                        target_multiple=_TARGET_MULTIPLE,
                        pending_bars=action.life,
                    )
                )
            else:
                actions.append(CancelOrder(bar, setup))
        for key, intent in self._arms.pop(bar, ()):
            if key[0] not in self._exhausted:
                self.submissions.append(key)
                actions.append(intent)
        return actions
