"""Batch-1 public results and shared candle predicates."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from engine.cards._swing import DOWN, UP, SwingSeries
from engine.data import Candles
from engine.sim import Direction

type Card = Literal["H-041", "H-042", "H-043", "H-044A", "H-044B"]
type FloatArray = NDArray[np.float64]

_OFFSET_ATR = 0.02


@dataclass(frozen=True)
class CardSignal:
    """A candle-only candidate with zero-based signal and anchor indices.

    Entry and stop are in bid price units. Setup IDs reference the selected zone
    or the eligible patterns in newest-first order. The anchor belongs to the
    selected zone or newest eligible pattern when several setups qualify.
    """

    card: Card
    side: Direction
    signal_index: int
    anchor_index: int
    entry_bid: float
    sl_bid: float
    setup_ids: tuple[int, ...]
    tags: tuple[str, ...]


@dataclass(frozen=True)
class Zone:
    """H-042 interval in bid units, with formation and latest directional event.

    A flip changes the side and breakout index to the invalidation bar. Parent
    IDs are the zones replaced by a merge, including the incoming congestion.
    """

    zone_id: int
    bottom: float
    top: float
    fixed_index: int
    parent_ids: tuple[int, ...]
    breakout_index: int | None
    side: Direction | None
    flipped: bool


@dataclass(frozen=True)
class Batch1Signals:
    """Chronological card signals, zone history, H1 swing, and conflict counts."""

    signals: dict[Card, tuple[CardSignal, ...]]
    zones: tuple[Zone, ...]
    h1_swing: SwingSeries
    both_side_conflicts: dict[Card, int]


@dataclass(frozen=True)
class _Prices:
    open: FloatArray
    high: FloatArray
    low: FloatArray
    close: FloatArray
    span: FloatArray
    body: FloatArray
    lower_wick: FloatArray

    @classmethod
    def for_side(cls, candles: Candles, side: Direction) -> _Prices:
        # Reflect prices for sells so the same comparisons and wick rules apply.
        if side == "long":
            open_, high, low, close = (
                candles.open,
                candles.high,
                candles.low,
                candles.close,
            )
        else:
            open_, high, low, close = (
                -candles.open,
                -candles.low,
                -candles.high,
                -candles.close,
            )
        return cls(
            open_,
            high,
            low,
            close,
            high - low,
            np.abs(close - open_),
            np.minimum(open_, close) - low,
        )


@dataclass(frozen=True)
class _SideBars:
    side: Direction
    prices: _Prices
    swing: SwingSeries
    atr: FloatArray

    def matches(self, anchor: int) -> bool:
        direction = UP if self.side == "long" else DOWN
        return anchor >= 0 and bool(self.swing.state[anchor] == direction)

    def can_signal(self, index: int) -> bool:
        return bool(self.prices.span[index] > 0 and not np.isnan(self.atr[index]))

    def signal(self, index: int, setup: _Setup) -> CardSignal:
        offset = _OFFSET_ATR * self.atr[index]
        sign = 1 if self.side == "long" else -1
        return CardSignal(
            setup.card,
            self.side,
            index,
            setup.anchor,
            float(sign * (self.prices.high[index] + offset)),
            float(sign * (self.prices.low[index] - offset)),
            setup.ids,
            setup.tags,
        )


@dataclass(frozen=True)
class _Setup:
    card: Card
    anchor: int
    ids: tuple[int, ...] = ()
    tags: tuple[str, ...] = ()
