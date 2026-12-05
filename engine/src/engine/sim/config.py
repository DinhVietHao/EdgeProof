"""Explicit inputs for a bar-event simulation."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from engine.indicators import FloatArray

type BoolArray = NDArray[np.bool_]
type Direction = Literal["long", "short"]
type EntryKind = Literal["market", "limit"]


def _positive(name: str, value: float) -> None:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")


def _nonnegative(name: str, value: float) -> None:
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative, got {value!r}")


@dataclass(frozen=True, slots=True)
class OrderIntent:
    """Submit absolute price levels at a bar index and risk a fraction of balance.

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
    risk_fraction is a fraction of balance. Raise ValueError for invalid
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


type Intent = OrderIntent | StopIntent


@dataclass(frozen=True, slots=True, eq=False)
class CostModel:
    """Set spread and slippage in price units and commission and swap per lot.

    Arrays provide one value per candle. Raise ValueError for invalid magnitudes,
    dimensions, types, or inconsistent array lengths.
    """

    spread: float | FloatArray
    slippage: float
    commission_per_lot: float
    swap_long_per_lot: float
    swap_short_per_lot: float
    rollover: BoolArray | None

    def __post_init__(self) -> None:
        _nonnegative("slippage", self.slippage)
        _nonnegative("commission_per_lot", self.commission_per_lot)
        for swap in (self.swap_long_per_lot, self.swap_short_per_lot):
            if not isfinite(swap):
                raise ValueError(f"swap per lot must be finite, got {swap!r}")
        self._validate_spread()
        self._validate_rollover()

    def _validate_spread(self) -> None:
        spread = self.spread
        if not isinstance(spread, np.ndarray):
            _nonnegative("spread", spread)
            return
        if spread.ndim != 1 or spread.dtype != np.dtype("float64"):
            raise ValueError("spread must be a one-dimensional float64 array")
        if not np.all(np.isfinite(spread) & (spread >= 0)):
            raise ValueError("spread contains non-finite or negative values")
        object.__setattr__(
            self, "spread", np.frombuffer(spread.tobytes(), dtype=spread.dtype)
        )

    def _validate_rollover(self) -> None:
        rollover = self.rollover
        if rollover is None:
            return
        if rollover.ndim != 1 or rollover.dtype != np.dtype("bool"):
            raise ValueError("rollover must be a one-dimensional bool array")
        if isinstance(self.spread, np.ndarray) and len(rollover) != len(self.spread):
            raise ValueError("spread and rollover lengths differ")
        object.__setattr__(
            self, "rollover", np.frombuffer(rollover.tobytes(), dtype=rollover.dtype)
        )

    def spread_at(self, bar: int) -> float:
        """Return spread in price units at a bar index.

        Raise IndexError when the index exceeds the length of a per-bar spread.
        """
        if isinstance(self.spread, np.ndarray):
            return float(self.spread[bar])
        return self.spread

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
            and self.swap_long_per_lot == other.swap_long_per_lot
            and self.swap_short_per_lot == other.swap_short_per_lot
            and same_rollover
        )

    @property
    def cost_free(self) -> bool:
        """Return whether all monetary cost components are zero."""
        return bool(np.all(np.asarray(self.spread) == 0)) and (
            self.slippage
            == self.commission_per_lot
            == self.swap_long_per_lot
            == self.swap_short_per_lot
            == 0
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

    def __post_init__(self) -> None:
        _positive("start_balance", self.start_balance)
        _positive("contract_size", self.contract_size)
        _nonnegative("breakeven_atr_multiple", self.breakeven_atr_multiple)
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

    def _validate_policies(self) -> None:
        if self.market_fill not in ("signal_close", "next_open"):
            raise ValueError(f"invalid market_fill {self.market_fill!r}")
        if self.gap_fill not in ("at_level", "at_open"):
            raise ValueError(f"invalid gap_fill {self.gap_fill!r}")
        if self.end_of_data not in ("discard", "close_at_last_close"):
            raise ValueError(f"invalid end_of_data {self.end_of_data!r}")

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
