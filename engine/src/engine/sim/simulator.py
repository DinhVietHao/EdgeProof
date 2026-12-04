"""Replay order intents against OHLC bars using explicit execution policies."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from math import floor
from typing import Literal

import numpy as np

from engine.data import Candles
from engine.indicators import FloatArray
from engine.sim.config import LotRules, OrderIntent, SimConfig

type _ExitReason = Literal[
    "sl", "breakeven_sl", "tp1", "tp2", "max_hold", "end_of_data"
]

_LOT_STEP_TOLERANCE = Fraction(1, 10**9)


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
class TradeRecord:
    """Closed position with fills, signed swap, P&L in R, and price excursions."""

    intent: OrderIntent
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


@dataclass(frozen=True, slots=True)
class OpenPosition:
    """Discarded position with remaining lots, fills, and excursions in price units."""

    intent: OrderIntent
    fill_bar: int
    entry_price: float
    initial_lot: float
    remaining_lot: float
    stop_loss: float
    exits: tuple[ExitFill, ...]
    swap_total: float
    mfe_price: float
    mae_price: float


@dataclass(frozen=True, slots=True, eq=False)
class SimResult:
    """Trades, discarded positions, per-bar balance and equity, and event counts."""

    trades: tuple[TradeRecord, ...]
    open_at_end: tuple[OpenPosition, ...]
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
            and self.cost_free == other.cost_free
            and self.config == other.config
        )


@dataclass(slots=True)
class _Pending:
    intent: OrderIntent
    age: int = 0


@dataclass(slots=True)
class _Position:
    intent: OrderIntent
    fill_bar: int
    entry: float
    initial_lot: float
    remaining_lot: float
    stop: float
    age: int = 1
    breakeven: bool = False
    tp1_done: bool = False
    exits: list[ExitFill] = field(default_factory=list)
    swap_total: float = 0.0
    mfe_price: float = 0.0
    mae_price: float = 0.0

    @property
    def sign(self) -> int:
        return 1 if self.intent.direction == "long" else -1

    def gross_pnl(self, price: float, contract_size: float, lot: float) -> float:
        return (price - self.entry) * self.sign * contract_size * lot

    def record_excursion(self, favorable_price: float, adverse_price: float) -> None:
        sign = self.sign
        self.mfe_price = max(self.mfe_price, (favorable_price - self.entry) * sign)
        self.mae_price = max(self.mae_price, (self.entry - adverse_price) * sign)

    def record_managed_range(self, bar: _Bar) -> None:
        # Age advances only after management, excluding signal-close fills.
        if self.age == 1:
            return
        if self.sign > 0:
            self.record_excursion(bar.high, bar.low)
        else:
            self.record_excursion(bar.low, bar.high)

    def snapshot(self) -> OpenPosition:
        return OpenPosition(
            self.intent,
            self.fill_bar,
            self.entry,
            self.initial_lot,
            self.remaining_lot,
            self.stop,
            tuple(self.exits),
            self.swap_total,
            self.mfe_price,
            self.mae_price,
        )


@dataclass(frozen=True, slots=True)
class _Bar:
    index: int
    open: float
    high: float
    low: float
    close: float
    atr: float

    def adverse_touch(self, intent: OrderIntent, price: float) -> bool:
        return self.low <= price if intent.direction == "long" else self.high >= price

    def favorable_touch(self, intent: OrderIntent, price: float) -> bool:
        return self.high >= price if intent.direction == "long" else self.low <= price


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


class _Simulation:
    def __init__(self, config: SimConfig) -> None:
        self.config = config
        self.balance = config.start_balance
        self.pending: list[_Pending] = []
        self.open: list[_Position] = []
        self.trades: list[TradeRecord] = []
        self.expired = 0
        self.skipped = 0
        self.rejected_at_fill = 0

    def _fill(self, intent: OrderIntent, bar: _Bar, entry: float) -> None:
        stop_distance = entry - intent.stop_loss
        if intent.direction == "short":
            stop_distance = -stop_distance
        risk_per_lot = stop_distance * self.config.contract_size
        if not risk_per_lot > 0:
            self.rejected_at_fill += 1
            return
        rules = self.config.lots
        lot = _floor_to_step(
            self.balance * intent.risk_fraction / risk_per_lot, rules.lot_step
        )
        if rules.max_lot is not None:
            lot = min(lot, rules.max_lot)
        lot = max(lot, rules.min_lot)
        self.open.append(
            _Position(intent, bar.index, entry, lot, lot, intent.stop_loss)
        )

    def fill_pending(self, bar: _Bar) -> None:
        pending: list[_Pending] = []
        for order in self.pending:
            limit = order.intent.limit_price
            if limit is None or bar.adverse_touch(order.intent, limit):
                self._fill(order.intent, bar, bar.open if limit is None else limit)
                continue
            order.age += 1
            if order.age >= self.config.max_pending_bars:
                self.expired += 1
                continue
            pending.append(order)
        self.pending = pending

    def submit(self, intent: OrderIntent, bar: _Bar, last_bar: int) -> None:
        cap = self.config.max_open
        if cap is not None and len(self.pending) + len(self.open) >= cap:
            self.skipped += 1
        elif intent.kind == "limit":
            self.pending.append(_Pending(intent))
        elif self.config.market_fill == "signal_close":
            self._fill(intent, bar, bar.close)
        elif bar.index == last_bar:
            self.expired += 1
        else:
            self.pending.append(_Pending(intent))

    def _exit(
        self,
        position: _Position,
        lot: float,
        bar: int,
        event: tuple[float, _ExitReason],
    ) -> None:
        price, reason = event
        costs = self.config.costs
        spread = (
            float(costs.spread[bar])
            if isinstance(costs.spread, np.ndarray)
            else costs.spread
        )
        contract = self.config.contract_size
        cost = (
            spread + costs.slippage
        ) * contract * lot + costs.commission_per_lot * lot
        gross = position.gross_pnl(price, contract, lot)
        net = gross - cost
        position.exits.append(ExitFill(bar, price, lot, reason, gross, cost, net))
        position.remaining_lot -= lot
        self.balance += net

    def _close(
        self, position: _Position, bar: int, price: float, reason: _ExitReason
    ) -> None:
        self._exit(position, position.remaining_lot, bar, (price, reason))
        position.record_excursion(price, price)
        net = sum(fill.net_pnl for fill in position.exits) + position.swap_total
        stop = position.intent.stop_loss
        risk = (
            abs(position.entry - stop)
            * self.config.contract_size
            * position.initial_lot
        )
        self.trades.append(
            TradeRecord(
                position.intent,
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
            )
        )

    def _stop_price(self, position: _Position, bar: _Bar) -> float:
        if (
            self.config.gap_fill == "at_open"
            and (bar.open - position.stop) * position.sign < 0
        ):
            return bar.open
        return position.stop

    def _manage(self, position: _Position, bar: _Bar) -> None:
        intent = position.intent
        if bar.adverse_touch(intent, position.stop):
            reason: _ExitReason = "breakeven_sl" if position.breakeven else "sl"
            self._close(position, bar.index, self._stop_price(position, bar), reason)
            return
        move = (bar.close - position.entry) * position.sign
        if (
            not position.breakeven
            and move >= self.config.breakeven_atr_multiple * bar.atr
        ):
            position.stop = position.entry
            position.breakeven = True
        if not position.tp1_done and bar.favorable_touch(intent, intent.tp1):
            self._take_partial(position, bar.index)
        if bar.favorable_touch(intent, intent.tp2):
            self._close(position, bar.index, intent.tp2, "tp2")
        elif position.age >= self.config.max_hold_bars:
            self._close(position, bar.index, bar.close, "max_hold")

    def _take_partial(self, position: _Position, bar: int) -> None:
        lot = _partial_lot(position.remaining_lot, self.config.lots)
        if lot > 0:
            self._exit(position, lot, bar, (position.intent.tp1, "tp1"))
        position.tp1_done = True

    def manage_open(self, bar: _Bar, previous_bar: _Bar | None) -> None:
        survivors = []
        for position in self.open:
            # A survivor's full range counts once a later bar is processed.
            # Finish can still liquidate at the previous bar's close.
            if previous_bar is not None:
                position.record_managed_range(previous_bar)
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
            rate = (
                costs.swap_long_per_lot
                if position.sign > 0
                else costs.swap_short_per_lot
            )
            swap = rate * position.remaining_lot
            position.swap_total += swap
            self.balance += swap

    def finish(self, bar: _Bar) -> None:
        if self.config.end_of_data == "discard":
            for position in self.open:
                position.record_managed_range(bar)
            return
        for position in self.open:
            self._close(position, bar.index, bar.close, "end_of_data")
        self.open.clear()

    def equity(self, close: float) -> float:
        floating_pnl = 0.0
        contract = self.config.contract_size
        for position in self.open:
            floating_pnl += position.gross_pnl(close, contract, position.remaining_lot)
        return self.balance + floating_pnl


def _validate_inputs(
    length: int, intents: Sequence[OrderIntent], atr: FloatArray, config: SimConfig
) -> int:
    for name, array in (
        ("atr", atr),
        ("spread", config.costs.spread),
        ("rollover", config.costs.rollover),
    ):
        if isinstance(array, np.ndarray) and array.shape != (length,):
            raise ValueError(
                f"{name} shape {array.shape!r} must match {length} candles"
            )
    previous = -1
    ignored = 0
    for intent in intents:
        if not isinstance(intent.bar, int) or not 0 <= intent.bar < length:
            raise ValueError(f"intent bar {intent.bar!r} outside {length} candles")
        if intent.bar < previous:
            raise ValueError(f"intent bar {intent.bar} follows later bar {previous}")
        previous = intent.bar
        ignored += int(intent.bar < config.start_bar)
    return ignored


def run(
    candles: Candles, intents: Sequence[OrderIntent], atr: FloatArray, config: SimConfig
) -> SimResult:
    """Simulate sorted intents over OHLC candles and same-length ATR in price units.

    Return per-bar balance and equity, trades, open positions and counters.
    Raise ValueError for incompatible lengths or invalid intent indices.
    """
    length = len(candles.ts)
    ignored = _validate_inputs(length, intents, atr, config)
    simulation = _Simulation(config)
    balance = np.full(length, np.nan, dtype=np.float64)
    equity = np.full(length, np.nan, dtype=np.float64)
    next_intent = ignored
    stopped = None
    last_simulated = None
    # Event ordering matters because fills use the realized balance at that point.
    for index in range(config.start_bar, length):
        if simulation.balance <= 0:
            stopped = index
            break
        bar = _Bar(
            index,
            float(candles.open[index]),
            float(candles.high[index]),
            float(candles.low[index]),
            float(candles.close[index]),
            float(atr[index]),
        )
        simulation.fill_pending(bar)
        simulation.manage_open(bar, last_simulated)
        simulation.apply_swap(index)
        while next_intent < len(intents) and intents[next_intent].bar == index:
            simulation.submit(intents[next_intent], bar, length - 1)
            next_intent += 1
        balance[index] = simulation.balance
        equity[index] = simulation.equity(bar.close)
        last_simulated = bar
    if last_simulated is not None:
        simulation.finish(last_simulated)
        balance[last_simulated.index] = simulation.balance
        equity[last_simulated.index] = simulation.equity(last_simulated.close)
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
    )
