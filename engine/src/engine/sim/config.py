"""Explicit inputs for a bar-event simulation."""

from dataclasses import KW_ONLY, dataclass
from math import isfinite
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from engine.indicators import FloatArray

type BoolArray = NDArray[np.bool_]
type Direction = Literal["long", "short"]
type EntryKind = Literal["market", "limit"]
type CardEntryKind = Literal["limit", "stop", "market"]


def _positive(name: str, value: float) -> None:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")


def _nonnegative(name: str, value: float) -> None:
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative, got {value!r}")


@dataclass(frozen=True, slots=True)
class OrderIntent:
    """Submit absolute price levels at a bar index.

    risk_fraction is a fraction of the sizing basis.
    Raise ValueError for invalid order kinds, price levels, or risk fractions.
    """

    bar: int
    direction: Direction
    kind: EntryKind
    limit_price: float | None
    stop_loss: float
    tp1: float
    tp2: float
    risk_fraction: float

    def __post_init__(self) -> None:
        if self.direction not in ("long", "short"):
            raise ValueError(f"invalid direction {self.direction!r}")
        if self.kind not in ("market", "limit"):
            raise ValueError(f"invalid entry kind {self.kind!r}")
        if (self.kind == "limit") != (self.limit_price is not None):
            raise ValueError(
                f"invalid limit_price {self.limit_price!r} for {self.kind}"
            )
        prices: tuple[float, ...] = (self.stop_loss, self.tp1, self.tp2)
        if self.limit_price is not None:
            prices += (self.limit_price,)
        if not all(map(isfinite, prices)):
            raise ValueError(f"non-finite order prices {prices!r}")
        _positive("risk_fraction", self.risk_fraction)


@dataclass(frozen=True, slots=True)
class StopIntent:
    """Submit a one-bar stop entry with bid levels and a target in initial R.

    The signal index is zero-based, levels are in price units, and
    risk_fraction is a fraction of the sizing basis. Raise ValueError for invalid
    direction, geometry or multipliers. The runner validates the signal index.
    """

    bar: int
    direction: Direction
    entry_level: float
    stop_level: float
    target_multiple: float
    risk_fraction: float

    def __post_init__(self) -> None:
        if self.direction not in ("long", "short"):
            raise ValueError(f"invalid direction {self.direction!r}")
        if not isfinite(self.entry_level) or not isfinite(self.stop_level):
            raise ValueError(
                f"non-finite stop entry/SL levels {self.entry_level!r}, "
                f"{self.stop_level!r}"
            )
        if self.entry_level == self.stop_level or (
            (self.entry_level > self.stop_level) != (self.direction == "long")
        ):
            raise ValueError(
                f"invalid {self.direction} stop entry/SL levels "
                f"{self.entry_level!r}, {self.stop_level!r}"
            )
        _positive("target_multiple", self.target_multiple)
        _positive("risk_fraction", self.risk_fraction)


@dataclass(frozen=True, slots=True)
class CardIntent:
    """Submit an R12 entry at a zero-based bar index with one full target.

    Levels are executable quote prices. Market entries use the next row's open
    and have no entry level. Supply a target price or a positive multiple of the
    initial fill-to-stop distance. Risk is a fraction of the sizing basis.
    A limit or stop can override its life in observed rows with pending_bars.
    Raise ValueError for invalid order fields; the runner validates the index.
    """

    bar: int
    direction: Direction
    kind: CardEntryKind
    entry_level: float | None
    stop_level: float
    risk_fraction: float
    _: KW_ONLY
    target_price: float | None = None
    target_multiple: float | None = None
    pending_bars: int | None = None

    def __post_init__(self) -> None:
        if self.direction not in ("long", "short"):
            raise ValueError(f"invalid direction {self.direction!r}")
        if self.kind not in ("limit", "stop", "market"):
            raise ValueError(f"invalid entry kind {self.kind!r}")
        self._validate_pending_bars()
        if (self.kind == "market") != (self.entry_level is None):
            raise ValueError(
                f"invalid entry_level {self.entry_level!r} for {self.kind}"
            )
        if (self.target_price is None) == (self.target_multiple is None):
            raise ValueError(
                "supply exactly one target: "
                f"target_price={self.target_price!r}, "
                f"target_multiple={self.target_multiple!r}"
            )
        _positive("risk_fraction", self.risk_fraction)
        if self.target_multiple is not None:
            _positive("target_multiple", self.target_multiple)
        self._validate_levels()

    def _validate_pending_bars(self) -> None:
        life = self.pending_bars
        if life is None:
            return
        if self.kind == "market":
            raise ValueError(f"market orders cannot specify pending_bars={life!r}")
        if type(life) is not int or life <= 0:
            raise ValueError(f"pending_bars must be a positive integer, got {life!r}")

    def _validate_levels(self) -> None:
        for name, level in (
            ("entry_level", self.entry_level),
            ("stop_level", self.stop_level),
            ("target_price", self.target_price),
        ):
            if level is not None and not isfinite(level):
                raise ValueError(f"{name} must be finite, got {level!r}")
        sign = 1 if self.direction == "long" else -1
        entry = self.entry_level
        target = self.target_price
        if entry is not None and (entry - self.stop_level) * sign <= 0:
            raise ValueError(
                f"invalid {self.direction} entry_level {entry!r} "
                f"and stop_level {self.stop_level!r}"
            )
        target_boundary = self.stop_level if entry is None else entry
        if target is not None and (target - target_boundary) * sign <= 0:
            raise ValueError(
                f"invalid {self.direction} target_price {target!r} "
                f"for entry_level {entry!r} and stop_level {self.stop_level!r}"
            )


type Intent = OrderIntent | StopIntent | CardIntent


@dataclass(frozen=True, slots=True)
class CancelOrder:
    """Cancel a resting R12 setup after processing this zero-based bar.

    The runner raises ValueError for an invalid bar or unknown setup ID.
    """

    bar: int
    setup_id: int


@dataclass(frozen=True, slots=True)
class ReplaceOrder:
    """Replace a resting R12 setup after processing this zero-based bar.

    Use executable quote levels and one absolute or initial-R target. Life is
    an optional count of observed rows after the decision bar. The runner
    raises ValueError for an invalid bar, unknown ID, or invalid live replacement.
    """

    bar: int
    setup_id: int
    _: KW_ONLY
    entry_level: float | None
    stop_level: float
    target_price: float | None = None
    target_multiple: float | None = None
    pending_bars: int | None = None


type CardOrderAction = CancelOrder | ReplaceOrder


def _validated_rate(
    name: str, rate: float | FloatArray, *, signed: bool
) -> float | FloatArray:
    if not isinstance(rate, np.ndarray):
        if not signed:
            _nonnegative(name, rate)
        elif not isfinite(rate):
            raise ValueError(f"{name} must be finite, got {rate!r}")
        return rate
    if rate.ndim != 1 or rate.dtype != np.dtype("float64"):
        raise ValueError(f"{name} must be a one-dimensional float64 array")
    if not signed and not np.all(np.isfinite(rate) & (rate >= 0)):
        raise ValueError(f"{name} contains non-finite or negative values")
    if signed and not np.all(np.isfinite(rate)):
        raise ValueError(f"{name} contains non-finite values")
    return np.frombuffer(rate.tobytes(), dtype=rate.dtype)


def _rate_at(rate: float | FloatArray, bar: int) -> float:
    return float(rate[bar]) if isinstance(rate, np.ndarray) else rate


@dataclass(frozen=True, slots=True, eq=False)
class CostModel:
    """Set spread and slippage in price units and commission and swap per lot.

    Arrays provide one value per candle. Raise ValueError for invalid magnitudes,
    dimensions, types, or inconsistent array lengths.
    """

    spread: float | FloatArray
    slippage: float
    commission_per_lot: float
    swap_long_per_lot: float | FloatArray
    swap_short_per_lot: float | FloatArray
    rollover: BoolArray | None

    def __post_init__(self) -> None:
        _nonnegative("slippage", self.slippage)
        _nonnegative("commission_per_lot", self.commission_per_lot)
        for name, rate, signed in (
            ("swap_long_per_lot", self.swap_long_per_lot, True),
            ("swap_short_per_lot", self.swap_short_per_lot, True),
            ("spread", self.spread, False),
        ):
            object.__setattr__(self, name, _validated_rate(name, rate, signed=signed))
        self._validate_rollover()
        self._validate_array_lengths()

    def _validate_array_lengths(self) -> None:
        first: tuple[str, int] | None = None
        for name, rate in (
            ("spread", self.spread),
            ("rollover", self.rollover),
            ("swap_long_per_lot", self.swap_long_per_lot),
            ("swap_short_per_lot", self.swap_short_per_lot),
        ):
            if not isinstance(rate, np.ndarray):
                continue
            if first is None:
                first = (name, len(rate))
            elif len(rate) != first[1]:
                raise ValueError(
                    f"{first[0]} and {name} lengths differ: {first[1]} and {len(rate)}"
                )

    def _validate_rollover(self) -> None:
        rollover = self.rollover
        if rollover is None:
            return
        if rollover.ndim != 1 or rollover.dtype != np.dtype("bool"):
            raise ValueError("rollover must be a one-dimensional bool array")
        object.__setattr__(
            self, "rollover", np.frombuffer(rollover.tobytes(), dtype=rollover.dtype)
        )

    def spread_at(self, bar: int) -> float:
        """Return spread in price units at a bar index.

        Raise IndexError when the index exceeds the length of a per-bar spread.
        """
        return _rate_at(self.spread, bar)

    def swap_at(self, bar: int, direction: Direction) -> float:
        """Return signed swap in account units per lot for a bar and side.

        Raise IndexError when the index exceeds the length of a per-bar rate.
        """
        rate = (
            self.swap_long_per_lot if direction == "long" else self.swap_short_per_lot
        )
        return _rate_at(rate, bar)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CostModel):
            return NotImplemented
        rollover = self.rollover
        other_rollover = other.rollover
        same_rollover = (
            rollover is other_rollover
            if rollover is None or other_rollover is None
            else np.array_equal(rollover, other_rollover)
        )
        return (
            np.array_equal(self.spread, other.spread)
            and self.slippage == other.slippage
            and self.commission_per_lot == other.commission_per_lot
            and np.array_equal(self.swap_long_per_lot, other.swap_long_per_lot)
            and np.array_equal(self.swap_short_per_lot, other.swap_short_per_lot)
            and same_rollover
        )

    @property
    def cost_free(self) -> bool:
        """Return whether all monetary cost components are zero."""
        return self.slippage == self.commission_per_lot == 0 and all(
            np.all(np.asarray(rate) == 0)
            for rate in (self.spread, self.swap_long_per_lot, self.swap_short_per_lot)
        )


@dataclass(frozen=True, slots=True)
class LotRules:
    """Set minimum, increment and cap in lots, and how TP1 handles small lots.

    Raise ValueError for invalid lot sizes or an invalid partial-close policy.
    """

    min_lot: float
    lot_step: float | None
    max_lot: float | None
    partial_below_min: Literal["allow", "skip"]

    def __post_init__(self) -> None:
        _positive("min_lot", self.min_lot)
        if self.lot_step is not None:
            _positive("lot_step", self.lot_step)
        if self.max_lot is not None:
            _positive("max_lot", self.max_lot)
            if self.max_lot < self.min_lot:
                raise ValueError(
                    f"max_lot {self.max_lot!r} is below min_lot {self.min_lot!r}"
                )
        if self.partial_below_min not in ("allow", "skip"):
            raise ValueError(f"invalid partial_below_min {self.partial_below_min!r}")


@dataclass(frozen=True, slots=True)
class SimConfig:
    """Set account balance, units per lot, bar counts, fill and exit policies.

    Size from current balance unless sizing_balance supplies fixed account units.
    With stop_on_ruin enabled, skip further bars after balance falls to zero or below.
    The digits field specifies the instrument's price decimal places for CardIntent.
    Raise ValueError for invalid numeric parameters or policies. The runner
    validates candle-relative array lengths.
    """

    start_balance: float
    contract_size: float
    start_bar: int
    max_hold_bars: int | None
    max_pending_bars: int
    breakeven_atr_multiple: float
    market_fill: Literal["signal_close", "next_open"]
    gap_fill: Literal["at_level", "at_open"]
    costs: CostModel
    lots: LotRules
    max_open: int | None
    end_of_data: Literal["discard", "close_at_last_close"]
    sizing_balance: float | None = None
    stop_on_ruin: bool = True
    digits: int | None = None

    def __post_init__(self) -> None:
        _positive("start_balance", self.start_balance)
        self._validate_sizing_balance()
        _positive("contract_size", self.contract_size)
        _nonnegative("breakeven_atr_multiple", self.breakeven_atr_multiple)
        if self.digits is not None and (
            type(self.digits) is not int or self.digits < 0
        ):
            raise ValueError(
                f"digits must be a nonnegative integer, got {self.digits!r}"
            )
        if not isinstance(self.start_bar, int) or self.start_bar < 0:
            raise ValueError(f"invalid start_bar {self.start_bar!r}")
        periods = {"max_pending_bars": self.max_pending_bars}
        if self.max_hold_bars is not None:
            periods["max_hold_bars"] = self.max_hold_bars
        if self.max_open is not None:
            periods["max_open"] = self.max_open
        for name, value in periods.items():
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        self._validate_policies()

    def _validate_sizing_balance(self) -> None:
        value = self.sizing_balance
        if value is None:
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"invalid sizing_balance {value!r}")
        _positive("sizing_balance", value)

    def _validate_policies(self) -> None:
        if self.market_fill not in ("signal_close", "next_open"):
            raise ValueError(f"invalid market_fill {self.market_fill!r}")
        if self.gap_fill not in ("at_level", "at_open"):
            raise ValueError(f"invalid gap_fill {self.gap_fill!r}")
        if self.end_of_data not in ("discard", "close_at_last_close"):
            raise ValueError(f"invalid end_of_data {self.end_of_data!r}")
        if not isinstance(self.stop_on_ruin, bool):
            raise ValueError(f"invalid stop_on_ruin {self.stop_on_ruin!r}")

    @classmethod
    def parity(cls) -> SimConfig:
        """Return the trading-copilot execution preset for H1 XAUUSD."""
        return cls(
            start_balance=1000,
            contract_size=100,
            start_bar=200,
            max_hold_bars=120,
            max_pending_bars=12,
            breakeven_atr_multiple=1.2,
            market_fill="signal_close",
            gap_fill="at_level",
            costs=CostModel(0.30, 0.15, 0, 0, 0, None),
            lots=LotRules(0.01, None, None, "allow"),
            max_open=None,
            end_of_data="discard",
        )
