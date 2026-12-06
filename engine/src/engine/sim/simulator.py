"""Replay order intents against OHLC bars using explicit execution policies."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import floor, isfinite
from typing import Literal, Protocol, cast

import numpy as np

from engine.data import Candles
from engine.indicators import FloatArray
from engine.sim._price_grid import (
    _BINARY64_DECIMAL_UNDERFLOW,
    OrderLevelRole,
    round_order_level,
)
from engine.sim.config import (
    CancelOrder,
    CardIntent,
    CardOrderAction,
    Direction,
    Intent,
    LotRules,
    OrderIntent,
    ReplaceOrder,
    SimConfig,
    StopIntent,
)

type _ExitReason = Literal[
    "sl", "breakeven_sl", "tp", "tp1", "tp2", "max_hold", "end_of_data"
]
type _EventKind = Literal[
    "placed",
    "filled",
    "expired",
    "skipped_busy",
    "rejected",
    "closed",
    "both_sides",
    "cancelled",
    "replaced",
]
type _RunEndReason = Literal["balance_stop", "end_of_data"]
type _RejectionReason = Literal["nonpositive_risk", "nonfinite_geometry", "gap_invalid"]
type _EventReason = _ExitReason | _RunEndReason | _RejectionReason

_LOT_STEP_TOLERANCE = Fraction(1, 10**9)
_TERMINAL_SETUP_KINDS = (
    "filled",
    "expired",
    "skipped_busy",
    "rejected",
    "both_sides",
    "cancelled",
)


@dataclass(frozen=True, slots=True)
class OrderEvent:
    """Lifecycle event with zero-based intent index, bar, price and reason.

    Prices are in execution price units and present for fills and closes.
    Reasons are present for rejections, closes and run-end expiries.
    R12 events carry a stable, zero-based setup ID.
    """

    kind: _EventKind
    intent_index: int
    bar: int
    price: float | None = None
    reason: _EventReason | None = None
    setup_id: int | None = None


class Policy[IntentT: Intent = Intent](Protocol):
    """Choose intents and R12 actions at each processed candle's close."""

    def on_bar(
        self, bar: int, events: Sequence[OrderEvent]
    ) -> Sequence[IntentT | CardOrderAction]:
        """Return intents and close actions with this candle index.

        Events are the ordered events emitted since the previous callback.
        The runner applies actions before new submissions on this close.
        """
        ...


@dataclass(frozen=True, slots=True)
class ExitFill:
    """One exit at a candle index, with price, lots and account-unit P&L and cost."""

    bar: int
    price: float
    lot: float
    reason: _ExitReason
    gross_pnl: float
    cost: float
    net_pnl: float


@dataclass(frozen=True, slots=True)
class TradeRecord[IntentT: Intent = OrderIntent]:
    """Closed position with fills, signed swap, P&L in R, and price excursions."""

    intent: IntentT
    fill_bar: int
    entry_price: float
    initial_lot: float
    initial_stop: float
    exits: tuple[ExitFill, ...]
    swap_total: float
    net_pnl: float
    risk_money: float
    r_multiple: float
    mfe_price: float
    mae_price: float
    setup_id: int | None = None


@dataclass(frozen=True, slots=True)
class OpenPosition[IntentT: Intent = OrderIntent]:
    """Discarded position with remaining lots, fills, and excursions in price units."""

    intent: IntentT
    fill_bar: int
    entry_price: float
    initial_lot: float
    remaining_lot: float
    stop_loss: float
    exits: tuple[ExitFill, ...]
    swap_total: float
    mfe_price: float
    mae_price: float
    setup_id: int | None = None


@dataclass(frozen=True, slots=True, eq=False)
class SimResult[IntentT: Intent = OrderIntent]:
    """Trades, discarded positions, per-bar balances and ordered events."""

    trades: tuple[TradeRecord[IntentT], ...]
    open_at_end: tuple[OpenPosition[IntentT], ...]
    balance: FloatArray
    equity: FloatArray
    final_balance: float
    stopped_at_bar: int | None
    expired_orders: int
    ignored_intents: int
    skipped_by_max_open: int
    cost_free: bool
    config: SimConfig
    rejected_at_fill: int = 0
    events: tuple[OrderEvent, ...] = ()

    @property
    def setup_outcomes(self) -> tuple[OrderEvent, ...]:
        """Return the terminal order event for each R12 setup in setup ID order."""
        outcomes = {
            event.setup_id: event
            for event in self.events
            if event.setup_id is not None and event.kind in _TERMINAL_SETUP_KINDS
        }
        return tuple(outcomes[setup_id] for setup_id in sorted(outcomes))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SimResult):
            return NotImplemented
        return (
            self.trades == other.trades
            and self.open_at_end == other.open_at_end
            and np.array_equal(self.balance, other.balance, equal_nan=True)
            and np.array_equal(self.equity, other.equity, equal_nan=True)
            and self.final_balance == other.final_balance
            and self.stopped_at_bar == other.stopped_at_bar
            and self.expired_orders == other.expired_orders
            and self.ignored_intents == other.ignored_intents
            and self.skipped_by_max_open == other.skipped_by_max_open
            and self.rejected_at_fill == other.rejected_at_fill
            and self.events == other.events
            and self.cost_free == other.cost_free
            and self.config == other.config
        )


@dataclass(frozen=True, slots=True)
class _Order[IntentT: Intent]:
    intent: IntentT
    intent_index: int
    stop: float
    entry_level: float | None
    setup_id: int | None = None
    target_price: float | None = None

    def event(
        self,
        kind: _EventKind,
        bar: int,
        price: float | None = None,
        reason: _EventReason | None = None,
    ) -> OrderEvent:
        return OrderEvent(kind, self.intent_index, bar, price, reason, self.setup_id)


@dataclass(frozen=True, slots=True)
class _RestingOrder[IntentT: Intent]:
    order: _Order[IntentT]
    armed_bar: int
    last_eligible_bar: int


@dataclass(frozen=True, slots=True)
class _CardTouch:
    setup_id: int
    armed_bar: int
    direction: Direction
    entry: float
    distance: float


@dataclass(slots=True)
class _Position[IntentT: Intent]:
    order: _Order[IntentT]
    fill_bar: int
    entry: float
    initial_lot: float
    remaining_lot: float
    stop: float
    target: float
    age: int = 1
    breakeven: bool = False
    tp1_done: bool = False
    exits: list[ExitFill] = field(default_factory=list)
    swap_total: float = 0.0
    mfe_price: float = 0.0
    mae_price: float = 0.0

    @property
    def sign(self) -> int:
        return 1 if self.order.intent.direction == "long" else -1

    def exit_bar(self, bar: _Bar, digits: int | None) -> _Bar:
        if isinstance(self.order.intent, CardIntent):
            assert digits is not None
            return bar.card_quote(digits, ask=self.sign < 0)
        if isinstance(self.order.intent, StopIntent) and self.sign < 0:
            return bar.on_ask()
        return bar

    def gross_pnl(self, price: float, contract_size: float, lot: float) -> float:
        return (price - self.entry) * self.sign * contract_size * lot

    def record_excursion(self, favorable_price: float, adverse_price: float) -> None:
        sign = self.sign
        self.mfe_price = max(self.mfe_price, (favorable_price - self.entry) * sign)
        self.mae_price = max(self.mae_price, (self.entry - adverse_price) * sign)

    def record_managed_range(self, bar: _Bar, digits: int | None) -> None:
        # Age advances only after management, excluding signal-close fills.
        if self.age == 1:
            return
        bar = self.exit_bar(bar, digits)
        if self.sign > 0:
            self.record_excursion(bar.high, bar.low)
        else:
            self.record_excursion(bar.low, bar.high)

    def snapshot(self) -> OpenPosition[IntentT]:
        return OpenPosition(
            self.order.intent,
            self.fill_bar,
            self.entry,
            self.initial_lot,
            self.remaining_lot,
            self.stop,
            tuple(self.exits),
            self.swap_total,
            self.mfe_price,
            self.mae_price,
            self.order.setup_id,
        )


def _price_at_least(
    price: float, level: float, digits: int | None, *, strict: bool = False
) -> bool:
    # Reverse the operands for downward comparisons. None selects legacy ordering.
    if digits is None or digits >= _BINARY64_DECIMAL_UNDERFLOW:
        return price > level if strict else price >= level
    epsilon = _card_epsilon(digits)
    difference = price - level
    return difference > epsilon if strict else difference >= -epsilon


def _card_epsilon(digits: int) -> float:
    return 0.0 if digits >= _BINARY64_DECIMAL_UNDERFLOW else 10 ** -(digits + 7)


@dataclass(frozen=True, slots=True)
class _Bar:
    index: int
    open: float
    high: float
    low: float
    close: float
    atr: float
    spread: float

    def on_ask(self) -> _Bar:
        return _Bar(
            self.index,
            self.open + self.spread,
            self.high + self.spread,
            self.low + self.spread,
            self.close + self.spread,
            self.atr,
            self.spread,
        )

    def _on_grid(self, digits: int) -> _Bar:
        return _Bar(
            self.index,
            round(self.open, digits),
            round(self.high, digits),
            round(self.low, digits),
            round(self.close, digits),
            self.atr,
            self.spread,
        )

    def card_quote(self, digits: int, *, ask: bool) -> _Bar:
        # Discard bid representation artifacts before adding the row's spread.
        bid = self._on_grid(digits)
        return bid.on_ask()._on_grid(digits) if ask else bid

    def adverse_touch(
        self, direction: Direction, price: float, digits: int | None = None
    ) -> bool:
        if direction == "long":
            return _price_at_least(price, self.low, digits)
        return _price_at_least(self.high, price, digits)

    def favorable_touch(
        self, direction: Direction, price: float, digits: int | None = None
    ) -> bool:
        if direction == "long":
            return _price_at_least(self.high, price, digits)
        return _price_at_least(price, self.low, digits)


def _floor_to_step(lot: float, step: float | None) -> float:
    if step is None:
        return lot
    decimal_step = Fraction(str(step))
    # Sizing arithmetic can land just below an intended decimal step boundary.
    steps = floor(Fraction(lot) / decimal_step + _LOT_STEP_TOLERANCE)
    return float(steps * decimal_step)


def _partial_lot(remaining: float, rules: LotRules) -> float:
    half = remaining / 2
    if rules.partial_below_min == "allow":
        return half
    stepped = _floor_to_step(half, rules.lot_step)
    return stepped if stepped >= rules.min_lot else 0.0


def _entry_price(
    order: _Order[Intent], bar: _Bar, digits: int | None = None
) -> float | None:
    intent = order.intent
    level = order.entry_level
    direction = intent.direction
    if isinstance(intent, StopIntent) and direction == "long":
        bar = bar.on_ask()
    if level is None:
        return bar.open
    if isinstance(intent, StopIntent) or (
        isinstance(intent, CardIntent) and intent.kind == "stop"
    ):
        gaps_through = (
            _price_at_least(bar.open, level, digits)
            if direction == "long"
            else _price_at_least(level, bar.open, digits)
        )
        if gaps_through:
            return bar.open
        return level if bar.favorable_touch(direction, level, digits) else None
    return level if bar.adverse_touch(direction, level, digits) else None


class _Simulation[IntentT: Intent]:
    def __init__(self, config: SimConfig) -> None:
        self.config = config
        self.balance = config.start_balance
        self.pending: list[_Order[IntentT]] = []
        self.resting: dict[int, _RestingOrder[IntentT]] = {}
        self.next_setup_id = 0
        self.open: list[_Position[IntentT]] = []
        self.trades: list[TradeRecord[IntentT]] = []
        self.events: list[OrderEvent] = []
        self.expired = 0
        self.skipped = 0
        self.rejected_at_fill = 0

    def _fill(self, order: _Order[IntentT], bar: _Bar, entry: float) -> bool:
        intent = order.intent
        sign = 1 if intent.direction == "long" else -1
        stop_distance = (entry - order.stop) * sign
        risk_per_lot = stop_distance * self.config.contract_size
        if isinstance(intent, CardIntent):
            target = self._card_fill_target(order, bar, entry, risk_per_lot)
            if target is None:
                return False
        elif not risk_per_lot > 0:
            self._reject(order, bar, "nonpositive_risk")
            return False
        elif isinstance(intent, StopIntent):
            target = entry + sign * intent.target_multiple * stop_distance
            if not isfinite(risk_per_lot) or not isfinite(target):
                self._reject(order, bar, "nonfinite_geometry")
                return False
        else:
            target = intent.tp2
        lot = self._size_lot(intent.risk_fraction, risk_per_lot)
        if isinstance(intent, CardIntent) and not isfinite(risk_per_lot * lot):
            self._reject(order, bar, "nonfinite_geometry")
            return False
        self.open.append(
            _Position(order, bar.index, entry, lot, lot, order.stop, target)
        )
        self.events.append(order.event("filled", bar.index, entry))
        return True

    def _card_fill_target(
        self, order: _Order[IntentT], bar: _Bar, entry: float, risk_per_lot: float
    ) -> float | None:
        intent = order.intent
        assert isinstance(intent, CardIntent)
        if not isfinite(risk_per_lot):
            self._reject(order, bar, "nonfinite_geometry")
            return None
        sign = 1 if intent.direction == "long" else -1
        digits = self.config.digits
        assert digits is not None
        absolute_target = order.target_price
        at_or_past_stop = _price_at_least(sign * order.stop, sign * entry, digits)
        at_or_past_target = absolute_target is not None and _price_at_least(
            sign * entry, sign * absolute_target, digits
        )
        if risk_per_lot <= 0 or at_or_past_stop or at_or_past_target:
            self._reject(order, bar, "gap_invalid")
            return None
        target = absolute_target
        if target is None:
            assert intent.target_multiple is not None
            target = entry + sign * intent.target_multiple * abs(entry - order.stop)
        if not isfinite(target):
            self._reject(order, bar, "nonfinite_geometry")
            return None
        if absolute_target is None:
            return round_order_level(
                target, digits=digits, direction=intent.direction, role="target"
            )
        return target

    def _reject(
        self,
        order: _Order[IntentT],
        bar: _Bar,
        reason: _RejectionReason,
    ) -> None:
        self.rejected_at_fill += 1
        self.events.append(order.event("rejected", bar.index, reason=reason))

    def _size_lot(self, risk_fraction: float, risk_per_lot: float) -> float:
        rules = self.config.lots
        sizing_balance = self.config.sizing_balance
        if sizing_balance is None:
            sizing_balance = self.balance
        raw_lot = sizing_balance * risk_fraction / risk_per_lot
        if not isfinite(raw_lot):
            if rules.max_lot is None:
                raise ValueError(
                    f"Lot sizing overflow: raw lot {raw_lot} requires max_lot"
                )
            return max(rules.max_lot, rules.min_lot)
        lot = _floor_to_step(raw_lot, rules.lot_step)
        if rules.max_lot is not None:
            lot = min(lot, rules.max_lot)
        return max(lot, rules.min_lot)

    def _expire(
        self, order: _Order[IntentT], bar: _Bar, reason: _RunEndReason | None = None
    ) -> None:
        # Preserve the historical counter for ordinary expiries.
        if reason is None:
            self.expired += 1
        self.events.append(order.event("expired", bar.index, reason=reason))

    def fill_pending(self, bar: _Bar) -> None:
        if self.resting:
            self._fill_card_orders(bar, busy=bool(self.open))
            return
        pending: list[_Order[IntentT]] = []
        for order in self.pending:
            entry = _entry_price(order, bar)
            if entry is not None:
                self._fill(order, bar, entry)
                continue
            max_age = (
                1
                if isinstance(order.intent, StopIntent)
                else self.config.max_pending_bars
            )
            if bar.index - order.intent.bar >= max_age:
                self._expire(order, bar)
                continue
            pending.append(order)
        self.pending = pending

    def _card_touches(self, bar: _Bar, digits: int) -> list[_CardTouch]:
        bid = bar.card_quote(digits, ask=False)
        ask = bar.card_quote(digits, ask=True)
        touched: list[_CardTouch] = []
        for setup_id, resting in self.resting.items():
            order = resting.order
            side = order.intent.direction
            quote = ask if side == "long" else bid
            entry = _entry_price(order, quote, digits)
            if entry is None:
                continue
            level = order.entry_level
            distance = abs(quote.open - level) if level is not None else 0.0
            touched.append(
                _CardTouch(setup_id, resting.armed_bar, side, entry, distance)
            )
        return touched

    def _consume_touches(
        self,
        touches: Sequence[_CardTouch],
        bar: _Bar,
        kind: Literal["skipped_busy", "both_sides"],
    ) -> None:
        for touch in touches:
            order = self.resting.pop(touch.setup_id).order
            self.events.append(order.event(kind, bar.index))

    def _arbitrate_touches(
        self, touches: list[_CardTouch], bar: _Bar, epsilon: float
    ) -> None:
        while touches:
            nearest = min(touch.distance for touch in touches)
            winner = min(
                (touch for touch in touches if touch.distance <= nearest + epsilon),
                key=lambda touch: (touch.armed_bar, touch.setup_id),
            )
            touches.remove(winner)
            order = self.resting.pop(winner.setup_id).order
            if self._fill(order, bar, winner.entry):
                self._consume_touches(touches, bar, "skipped_busy")
                return

    def _fill_card_orders(self, bar: _Bar, *, busy: bool) -> None:
        digits = self.config.digits
        assert digits is not None
        touches = self._card_touches(bar, digits)
        if busy:
            self._consume_touches(touches, bar, "skipped_busy")
        elif len({touch.direction for touch in touches}) > 1:
            self._consume_touches(touches, bar, "both_sides")
        else:
            self._arbitrate_touches(touches, bar, _card_epsilon(digits))
        for setup_id, resting in tuple(self.resting.items()):
            if bar.index == resting.last_eligible_bar:
                self._expire(resting.order, bar)
                del self.resting[setup_id]

    def _arm_card_order(self, order: _Order[IntentT], armed_bar: int) -> None:
        intent = order.intent
        assert isinstance(intent, CardIntent) and order.setup_id is not None
        life = intent.pending_bars or self.config.max_pending_bars
        if intent.kind == "market":
            life = 1
        self.resting[order.setup_id] = _RestingOrder(order, armed_bar, armed_bar + life)

    def _build_card_order(
        self, intent: IntentT, intent_index: int, setup_id: int | None
    ) -> _Order[IntentT]:
        digits = self.config.digits
        assert digits is not None and isinstance(intent, CardIntent)

        def round_level(level: float, role: OrderLevelRole) -> float:
            if not isfinite(level):
                return level
            return round_order_level(
                level, digits=digits, direction=intent.direction, role=role
            )

        entry, target = intent.entry_level, intent.target_price
        return _Order(
            intent,
            intent_index,
            round_level(intent.stop_level, "stop"),
            round_level(entry, "entry") if entry is not None else None,
            setup_id,
            target_price=round_level(target, "target") if target is not None else None,
        )

    def _submit_card_intents(
        self, intents: Sequence[tuple[int, IntentT]], bar: _Bar, last_bar: int
    ) -> None:
        opposing = len({intent.direction for _, intent in intents}) > 1
        for intent_index, intent in intents:
            order = self._build_card_order(intent, intent_index, self.next_setup_id)
            self.next_setup_id += 1
            if opposing:
                self.events.append(order.event("both_sides", bar.index))
                continue
            self.events.append(order.event("placed", bar.index))
            if bar.index == last_bar:
                self._expire(order, bar)
            else:
                self._arm_card_order(order, bar.index)

    def apply_card_action(self, action: CardOrderAction, bar: _Bar) -> None:
        setup_id = action.setup_id
        if type(setup_id) is not int or not 0 <= setup_id < self.next_setup_id:
            raise ValueError(f"unknown setup id {setup_id!r}")
        resting = self.resting.get(setup_id)
        if resting is None:
            return
        order = resting.order
        if isinstance(action, CancelOrder):
            del self.resting[setup_id]
            self.events.append(order.event("cancelled", bar.index))
            return
        self._replace_card_order(order, action, bar)

    def _replace_card_order(
        self, order: _Order[IntentT], action: ReplaceOrder, bar: _Bar
    ) -> None:
        original = order.intent
        assert isinstance(original, CardIntent)
        intent = replace(
            original,
            entry_level=action.entry_level,
            stop_level=action.stop_level,
            target_price=action.target_price,
            target_multiple=action.target_multiple,
            pending_bars=action.pending_bars,
        )
        # dataclasses.replace preserves the original intent's concrete type.
        updated = self._build_card_order(
            cast(IntentT, intent), order.intent_index, order.setup_id
        )
        self._arm_card_order(updated, bar.index)
        self.events.append(updated.event("replaced", bar.index))

    def submit_intents(
        self, intents: Sequence[tuple[int, IntentT]], bar: _Bar, last_bar: int
    ) -> None:
        if intents and isinstance(intents[0][1], CardIntent):
            self._submit_card_intents(intents, bar, last_bar)
            return
        for intent_index, intent in intents:
            self._submit_legacy(intent, intent_index, bar, last_bar)

    def _submit_legacy(
        self, intent: IntentT, intent_index: int, bar: _Bar, last_bar: int
    ) -> None:
        cap = self.config.max_open
        if cap is not None and len(self.pending) + len(self.open) >= cap:
            self.skipped += 1
            self.events.append(OrderEvent("skipped_busy", intent_index, bar.index))
            return
        self.events.append(OrderEvent("placed", intent_index, bar.index))
        assert not isinstance(intent, CardIntent)
        order: _Order[IntentT]
        if isinstance(intent, StopIntent):
            trigger, stop = intent.entry_level, intent.stop_level
            if intent.direction == "long":
                trigger += bar.spread
            else:
                stop += bar.spread
            order = _Order(intent, intent_index, stop, trigger)
            self.pending.append(order)
            return
        order = _Order(intent, intent_index, intent.stop_loss, intent.limit_price)
        if intent.kind == "limit":
            self.pending.append(order)
        elif self.config.market_fill == "signal_close":
            self._fill(order, bar, bar.close)
        elif bar.index == last_bar:
            self._expire(order, bar)
        else:
            self.pending.append(order)

    def _exit(
        self,
        position: _Position[IntentT],
        lot: float,
        bar: _Bar,
        event: tuple[float, _ExitReason],
    ) -> None:
        price, reason = event
        costs = self.config.costs
        spread = bar.spread if isinstance(position.order.intent, OrderIntent) else 0.0
        contract = self.config.contract_size
        cost = (
            spread + costs.slippage
        ) * contract * lot + costs.commission_per_lot * lot
        gross = position.gross_pnl(price, contract, lot)
        net = gross - cost
        position.exits.append(ExitFill(bar.index, price, lot, reason, gross, cost, net))
        position.remaining_lot -= lot
        self.balance += net

    def _close(
        self, position: _Position[IntentT], bar: _Bar, price: float, reason: _ExitReason
    ) -> None:
        self._exit(position, position.remaining_lot, bar, (price, reason))
        position.record_excursion(price, price)
        net = sum(fill.net_pnl for fill in position.exits) + position.swap_total
        order = position.order
        stop = order.stop
        risk = (
            abs(position.entry - stop)
            * self.config.contract_size
            * position.initial_lot
        )
        self.trades.append(
            TradeRecord(
                order.intent,
                position.fill_bar,
                position.entry,
                position.initial_lot,
                stop,
                tuple(position.exits),
                position.swap_total,
                net,
                risk,
                net / risk,
                position.mfe_price,
                position.mae_price,
                order.setup_id,
            )
        )
        self.events.append(order.event("closed", bar.index, price, reason))

    def _stop_price(
        self, position: _Position[IntentT], bar: _Bar, digits: int | None
    ) -> float:
        if self.config.gap_fill != "at_open":
            return position.stop
        intent = position.order.intent
        if (
            bar.index == position.fill_bar
            and isinstance(intent, CardIntent)
            and intent.kind == "limit"
        ):
            # The fixed limit fill cannot be followed by a stop at the earlier open.
            return position.stop
        sign = position.sign
        gaps_through = (
            (bar.open - position.stop) * sign < 0
            if digits is None
            else _price_at_least(
                sign * position.stop, sign * bar.open, digits, strict=True
            )
        )
        return bar.open if gaps_through else position.stop

    def _manage(self, position: _Position[IntentT], bar: _Bar) -> None:
        intent = position.order.intent
        bar = position.exit_bar(bar, self.config.digits)
        digits = self.config.digits if isinstance(intent, CardIntent) else None
        if bar.adverse_touch(intent.direction, position.stop, digits):
            reason: _ExitReason = "breakeven_sl" if position.breakeven else "sl"
            self._close(position, bar, self._stop_price(position, bar, digits), reason)
            return
        target_reason: _ExitReason = "tp"
        if isinstance(intent, OrderIntent):
            self._manage_legacy(position, bar, intent)
            target_reason = "tp2"
        max_hold = self.config.max_hold_bars
        if bar.favorable_touch(intent.direction, position.target, digits):
            self._close(position, bar, position.target, target_reason)
        elif max_hold is not None and position.age >= max_hold:
            self._close(position, bar, bar.close, "max_hold")

    def _manage_legacy(
        self, position: _Position[IntentT], bar: _Bar, intent: OrderIntent
    ) -> None:
        move = (bar.close - position.entry) * position.sign
        if (
            not position.breakeven
            and move >= self.config.breakeven_atr_multiple * bar.atr
        ):
            position.stop = position.entry
            position.breakeven = True
        if not position.tp1_done and bar.favorable_touch(intent.direction, intent.tp1):
            lot = _partial_lot(position.remaining_lot, self.config.lots)
            if lot > 0:
                self._exit(position, lot, bar, (intent.tp1, "tp1"))
            position.tp1_done = True

    def manage_open(self, bar: _Bar, previous_bar: _Bar | None) -> None:
        survivors = []
        for position in self.open:
            # A survivor's full range counts once a later bar is processed.
            # Finish can still liquidate at the previous bar's close.
            if previous_bar is not None:
                position.record_managed_range(previous_bar, self.config.digits)
            self._manage(position, bar)
            if position.remaining_lot > 0:
                position.age += 1
                survivors.append(position)
        self.open = survivors

    def apply_swap(self, bar: int) -> None:
        costs = self.config.costs
        if costs.rollover is None or not costs.rollover[bar]:
            return
        for position in self.open:
            rate = costs.swap_at(bar, position.order.intent.direction)
            swap = rate * position.remaining_lot
            position.swap_total += swap
            self.balance += swap

    def _expire_pending(self, bar: _Bar, reason: _RunEndReason) -> None:
        for order in self.pending:
            self._expire(order, bar, reason)
        self.pending.clear()
        for resting in self.resting.values():
            self._expire(resting.order, bar, reason)
        self.resting.clear()

    def finish(self, bar: _Bar, reason: _RunEndReason) -> None:
        self._expire_pending(bar, reason)
        if self.config.end_of_data == "discard":
            for position in self.open:
                position.record_managed_range(bar, self.config.digits)
            return
        for position in self.open:
            close = position.exit_bar(bar, self.config.digits).close
            self._close(position, bar, close, "end_of_data")
        self.open.clear()

    def equity(self, bar: _Bar) -> float:
        floating_pnl = 0.0
        contract = self.config.contract_size
        for position in self.open:
            close = position.exit_bar(bar, self.config.digits).close
            floating_pnl += position.gross_pnl(close, contract, position.remaining_lot)
        return self.balance + floating_pnl


def _validate_arrays(length: int, atr: FloatArray, config: SimConfig) -> None:
    for name, array in (
        ("atr", atr),
        ("spread", config.costs.spread),
        ("rollover", config.costs.rollover),
        ("swap_long_per_lot", config.costs.swap_long_per_lot),
        ("swap_short_per_lot", config.costs.swap_short_per_lot),
    ):
        if isinstance(array, np.ndarray) and array.shape != (length,):
            raise ValueError(
                f"{name} shape {array.shape!r} must match {length} candles"
            )


def _validate_intent(intent: Intent, length: int, digits: int | None) -> None:
    if not isinstance(intent.bar, int) or not 0 <= intent.bar < length:
        raise ValueError(f"intent bar {intent.bar!r} outside {length} candles")
    if isinstance(intent, StopIntent) and intent.bar == length - 1:
        raise ValueError(f"stop intent bar {intent.bar} has no next candle")
    if isinstance(intent, CardIntent) and digits is None:
        raise ValueError("SimConfig.digits is required for CardIntent")


def _check_intent_family(intent: Intent, card_run: bool | None) -> bool:
    card_intent = isinstance(intent, CardIntent)
    if card_run is not None and card_intent != card_run:
        raise ValueError("cannot mix CardIntent with legacy OrderIntent or StopIntent")
    return card_intent


def _count_ignored_intents(
    intents: Sequence[Intent], length: int, config: SimConfig
) -> int:
    previous = -1
    ignored = 0
    card_run: bool | None = None
    for intent in intents:
        _validate_intent(intent, length, config.digits)
        if intent.bar < previous:
            raise ValueError(f"intent bar {intent.bar} follows later bar {previous}")
        previous = intent.bar
        ignored += int(intent.bar < config.start_bar)
        card_run = _check_intent_family(intent, card_run)
    return ignored


def _actions_by_bar(
    actions: Sequence[CardOrderAction], length: int, start_bar: int
) -> dict[int, list[CardOrderAction]]:
    by_bar: dict[int, list[CardOrderAction]] = {}
    previous = -1
    for action in actions:
        bar = action.bar
        if type(bar) is not int or not start_bar <= bar < length:
            raise ValueError(f"action bar {bar!r} outside [{start_bar}, {length})")
        if bar < previous:
            raise ValueError(f"action bar {bar} follows later bar {previous}")
        by_bar.setdefault(bar, []).append(action)
        previous = bar
    return by_bar


def run[IntentT: Intent](
    candles: Candles,
    intents: Sequence[IntentT],
    atr: FloatArray,
    config: SimConfig,
    *,
    actions: Sequence[CardOrderAction] = (),
) -> SimResult[IntentT]:
    """Simulate sorted intents over OHLC candles and same-length ATR in price units.

    Return per-bar balance and equity, trades, open positions, counters and events.
    Apply sorted R12 actions at their decision closes before new submissions.
    Raise ValueError for incompatible lengths, invalid indices or actions, mixed
    intent families, or missing price-grid digits for CardIntent.
    """
    length = len(candles.ts)
    _validate_arrays(length, atr, config)
    ignored = _count_ignored_intents(intents, length, config)
    by_bar = _actions_by_bar(actions, length, config.start_bar)
    next_intent = ignored

    def submit(simulation: _Simulation[IntentT], bar: _Bar, last_bar: int) -> None:
        nonlocal next_intent
        for action in by_bar.get(bar.index, ()):
            simulation.apply_card_action(action, bar)
        batch = []
        while next_intent < len(intents) and intents[next_intent].bar == bar.index:
            batch.append((next_intent, intents[next_intent]))
            next_intent += 1
        simulation.submit_intents(batch, bar, last_bar)

    return _run(candles, atr, config, submit, ignored)


def run_policy[IntentT: Intent](
    candles: Candles, policy: Policy[IntentT], atr: FloatArray, config: SimConfig
) -> SimResult[IntentT]:
    """Simulate OHLC candles with a per-bar policy and same-length ATR in price units.

    Call the policy after pending orders, position management and swap, starting
    at config.start_bar. Apply close actions before new submissions. Return the
    same result fields as run, with no ignored intents. Raise ValueError for
    incompatible lengths, invalid indices or actions, mixed intent families, or
    missing price-grid digits for CardIntent.
    """
    length = len(candles.ts)
    _validate_arrays(length, atr, config)
    next_intent = 0
    event_cursor = 0
    card_run: bool | None = None

    def submit(simulation: _Simulation[IntentT], bar: _Bar, last_bar: int) -> None:
        nonlocal event_cursor, next_intent, card_run
        events = tuple(simulation.events[event_cursor:])
        event_cursor = len(simulation.events)
        actions: list[CardOrderAction] = []
        batch: list[tuple[int, IntentT]] = []
        for decision in policy.on_bar(bar.index, events):
            if isinstance(decision, (CancelOrder, ReplaceOrder)):
                _validate_policy_action(decision, bar.index)
                actions.append(decision)
                continue
            _validate_policy_intent(decision, bar.index, length, config.digits)
            card_run = _check_intent_family(decision, card_run)
            batch.append((next_intent, decision))
            next_intent += 1
        for action in actions:
            simulation.apply_card_action(action, bar)
        simulation.submit_intents(batch, bar, last_bar)

    return _run(candles, atr, config, submit, 0)


def _validate_policy_action(action: CardOrderAction, bar: int) -> None:
    if type(action.bar) is not int or action.bar != bar:
        raise ValueError(
            f"policy action bar {action.bar!r} must match current bar {bar}"
        )


def _validate_policy_intent(
    intent: Intent, bar: int, length: int, digits: int | None
) -> None:
    if intent.bar != bar:
        raise ValueError(
            f"policy intent bar {intent.bar!r} must match current bar {bar}"
        )
    _validate_intent(intent, length, digits)


def _run[IntentT: Intent](
    candles: Candles,
    atr: FloatArray,
    config: SimConfig,
    submit: Callable[[_Simulation[IntentT], _Bar, int], None],
    ignored: int,
) -> SimResult[IntentT]:
    length = len(candles.ts)
    simulation = _Simulation[IntentT](config)
    balance = np.full(length, np.nan, dtype=np.float64)
    equity = np.full(length, np.nan, dtype=np.float64)
    stopped = None
    last_simulated = None
    # Event ordering matters because fills use the realized balance at that point.
    for index in range(config.start_bar, length):
        if config.stop_on_ruin and simulation.balance <= 0:
            stopped = index
            break
        bar = _Bar(
            index,
            float(candles.open[index]),
            float(candles.high[index]),
            float(candles.low[index]),
            float(candles.close[index]),
            float(atr[index]),
            config.costs.spread_at(index),
        )
        simulation.fill_pending(bar)
        simulation.manage_open(bar, last_simulated)
        simulation.apply_swap(index)
        submit(simulation, bar, length - 1)
        balance[index] = simulation.balance
        equity[index] = simulation.equity(bar)
        last_simulated = bar
    if last_simulated is not None:
        reason: _RunEndReason = "balance_stop" if stopped is not None else "end_of_data"
        simulation.finish(last_simulated, reason)
        balance[last_simulated.index] = simulation.balance
        equity[last_simulated.index] = simulation.equity(last_simulated)
    return SimResult(
        tuple(simulation.trades),
        tuple(position.snapshot() for position in simulation.open),
        np.frombuffer(balance.tobytes(), dtype=balance.dtype),
        np.frombuffer(equity.tobytes(), dtype=equity.dtype),
        simulation.balance,
        stopped,
        simulation.expired,
        ignored,
        simulation.skipped,
        config.costs.cost_free,
        config,
        rejected_at_fill=simulation.rejected_at_fill,
        events=tuple(simulation.events),
    )
