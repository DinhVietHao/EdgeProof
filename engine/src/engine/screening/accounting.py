"""Mark a screening book and apply native-currency costs in one pass."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal

from engine.screening.data import M1Pair, SwapMode, SwapSpec
from engine.screening.execution import (
    THIRDS_PER_UNIT,
    Decision,
    ExecutionInterval,
    Expiry,
    Fill,
    Mark,
    NoOrder,
    Split,
    execution_intervals,
)

_STRESS_MULTIPLIER = 2


@dataclass(frozen=True, slots=True)
class Valuation:
    """Checkpoint swap, cash and NAV in native profit currency."""

    swap: Fraction
    cash: Fraction | None
    nav: Fraction | None


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """A weekday ET17 valuation in UTC epoch ms, immediately before decisions."""

    timestamp_ms: int
    holding_thirds: int
    mark: Mark | None
    stale: bool
    stale_ms: int | None
    x1: Valuation
    x2: Valuation


@dataclass(frozen=True, slots=True)
class Inconclusive:
    """A cause of an inconclusive scenario and its UTC epoch ms timestamp."""

    reason: Literal[
        "missing_mark", "missing_terminal_mark", "nonpositive_stressed_fill"
    ]
    timestamp_ms: int


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    """A scenario's cash at seal and the issues affecting its valuation."""

    final_cash: Fraction | None
    issues: tuple[Inconclusive, ...]

    @property
    def status(self) -> Literal["ok", "inconclusive"]:
        """Return whether the scenario has a complete valuation."""
        return "inconclusive" if self.issues else "ok"


@dataclass(frozen=True, slots=True)
class ScreeningResult:
    """Shared execution and marks plus x1 and x2 results in profit currency."""

    profit_currency: str
    holding_thirds: int
    fills: tuple[Fill, ...]
    expiries: tuple[Expiry, ...]
    no_orders: tuple[NoOrder, ...]
    checkpoints: tuple[Checkpoint, ...]
    x1: ScenarioResult
    x2: ScenarioResult


def _swap_amount(spec: SwapSpec, holding: Fraction, weekday: int) -> Fraction:
    rate = spec.swap_long if holding > 0 else spec.swap_short
    factor = spec.point if spec.mode is SwapMode.POINTS else 1 / spec.contract_size
    return rate * factor * spec.weekday_ratios[weekday] * abs(holding)


@dataclass
class _Book:
    cash: Fraction | None = Fraction(0)
    issues: list[Inconclusive] = field(default_factory=list)

    def fill(self, units: Fraction, price: Fraction, timestamp_ms: int) -> None:
        if price <= 0:
            self.issues.append(Inconclusive("nonpositive_stressed_fill", timestamp_ms))
            self.cash = None
        elif self.cash is not None:
            self.cash -= units * price

    def value(self, swap: Fraction, holding: Fraction, mark: Mark | None) -> Valuation:
        if self.cash is None:
            return Valuation(swap, None, None)
        self.cash += swap
        nav = self.cash + holding * mark.price if mark is not None else self.cash
        return Valuation(swap, self.cash, None if holding and mark is None else nav)

    def result(self) -> ScenarioResult:
        return ScenarioResult(self.cash, tuple(self.issues))


def _checkpoint(
    interval: ExecutionInterval,
    mark: Mark | None,
    swap: SwapSpec,
    base: _Book,
    stress: _Book,
) -> Checkpoint:
    assert interval.weekday is not None
    holding = Fraction(interval.holding_thirds, THIRDS_PER_UNIT)
    amount = _swap_amount(swap, holding, interval.weekday)
    stressed_amount = amount * _STRESS_MULTIPLIER if amount < 0 else amount
    return Checkpoint(
        timestamp_ms=interval.timestamp_ms,
        holding_thirds=interval.holding_thirds,
        mark=mark,
        stale=mark is not None and interval.mark is None,
        stale_ms=interval.timestamp_ms - mark.close_ms if mark is not None else None,
        x1=base.value(amount, holding, mark),
        x2=stress.value(stressed_amount, holding, mark),
    )


def _mark_issue(interval: ExecutionInterval, mark: Mark | None) -> Inconclusive | None:
    if not interval.holding_thirds:
        return None
    if interval.terminal and interval.mark is None:
        return Inconclusive("missing_terminal_mark", interval.timestamp_ms)
    if mark is None:
        return Inconclusive("missing_mark", interval.timestamp_ms)
    return None


def account_screening(
    split: Split,
    swap: SwapSpec,
    decisions: Iterable[Decision],
    minutes: Iterable[M1Pair],
) -> ScreeningResult:
    """Run both cost scenarios from flat, zero cash and no pre-split mark.

    Swap identifies the instrument and native profit currency. Decisions and
    paired minute labels are strictly increasing in UTC epoch ms. Invalid
    inputs raise ValueError. The paired stream is consumed once.
    """
    base, stress = _Book(), _Book()
    fills: list[Fill] = []
    expiries: list[Expiry] = []
    no_orders: list[NoOrder] = []
    checkpoints: list[Checkpoint] = []
    mark: Mark | None = None
    holding = 0
    for interval in execution_intervals(split, swap.instrument, decisions, minutes):
        event = interval.event
        if isinstance(event, Fill):
            fills.append(event)
            units = Fraction(event.delta_thirds, THIRDS_PER_UNIT)
            base.fill(units, event.price, event.timestamp_ms)
            stress.fill(units, event.stressed_price, event.timestamp_ms)
        elif isinstance(event, Expiry):
            expiries.append(event)
        elif isinstance(event, NoOrder):
            no_orders.append(event)

        holding = interval.holding_thirds
        mark = interval.mark or mark
        checkpoints.append(_checkpoint(interval, mark, swap, base, stress))
        if (issue := _mark_issue(interval, mark)) is not None:
            base.issues.append(issue)
            stress.issues.append(issue)
        if isinstance(interval.terminal_event, Expiry):
            expiries.append(interval.terminal_event)
        elif isinstance(interval.terminal_event, NoOrder):
            no_orders.append(interval.terminal_event)

    return ScreeningResult(
        swap.profit_currency,
        holding,
        tuple(fills),
        tuple(expiries),
        tuple(no_orders),
        tuple(checkpoints),
        base.result(),
        stress.result(),
    )
