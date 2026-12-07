"""Shared R12 adjacent engulfing-pair geometry in raw bid prices."""

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from engine.cards._types import FloatArray, _Prices
from engine.cards.inputs import available_atr
from engine.data import Candles
from engine.sim import Direction
from engine.slicing import SliceBounds, candle_window

type EngulfingType = Literal["1", "2", "3A", "3B"]

_MARUBOZU_BODY_SHARE = 0.7


@dataclass(frozen=True, slots=True)
class EngulfingCluster:
    """Adjacent zero-based rows, exact bid zone bounds and optional R12 type."""

    side: Direction
    c1_bar: int
    c2_bar: int
    bottom: float
    top: float
    engulfing_type: EngulfingType | None

    @property
    def follow_bar(self) -> int:
        """Return the zero-based row at which follow-through is tested."""
        return self.c2_bar + 1

    def _sell_bounds(self) -> tuple[float, float]:
        if self.side == "short":
            return self.bottom, self.top
        return -self.top, -self.bottom


@dataclass(frozen=True, slots=True)
class _EngulfingBars:
    side: Direction
    prices: _Prices
    atr_values: FloatArray
    bearish_body: NDArray[np.bool_]

    @classmethod
    def from_candles(
        cls, candles: Candles, side: Direction, atr_values: FloatArray
    ) -> _EngulfingBars:
        # D-133 states the geometry in sell coordinates for both sides.
        prices = _Prices.for_side(candles, "long" if side == "short" else "short")
        bearish_body = (prices.close < prices.open) & (
            prices.body >= _MARUBOZU_BODY_SHARE * prices.span
        )
        return cls(side, prices, atr_values, bearish_body)

    def marubozu(self, bar: int) -> bool | None:
        if not self.bearish_body[bar]:
            return False
        value = available_atr(self.atr_values, bar)
        return None if value is None else bool(self.prices.span[bar] >= value)

    def possible_pair_rows(self) -> NDArray[np.intp]:
        return (
            np.flatnonzero(
                self.bearish_body[1:] & (self.prices.close[1:] < self.prices.low[:-1])
            )
            + 1
        )

    def geometry(self, c2_bar: int) -> EngulfingCluster:
        c1_bar = c2_bar - 1
        prices = self.prices
        bottom = float(prices.low[c1_bar])
        if prices.lower_wick[c1_bar] > prices.body[c1_bar]:
            bottom = float(min(prices.open[c1_bar], prices.close[c1_bar]))
        top = float(max(prices.high[c1_bar], prices.high[c2_bar]))
        kind = self._classify(c1_bar, c2_bar)
        if self.side == "long":
            bottom, top = -top, -bottom
        return EngulfingCluster(self.side, c1_bar, c2_bar, bottom, top, kind)

    def _classify(self, c1_bar: int, c2_bar: int) -> EngulfingType | None:
        prices = self.prices
        prior_high, high = prices.high[c1_bar], prices.high[c2_bar]
        prior_open, prior_close = prices.open[c1_bar], prices.close[c1_bar]
        if prior_high == high or prior_open == prior_close:
            return None
        if high > prior_high:
            return "1" if prior_close > prior_open else "2"
        return "3A" if prior_close > prior_open else "3B"


def detect_engulfing_pair(
    candles: Candles, *, c2_bar: int, side: Direction, atr_values: FloatArray
) -> EngulfingCluster | None:
    """Return the adjacent pair ending at c2_bar if its directional bar engulfs.

    Use raw bid Candles and Wilder ATR in price units at c2_bar. Return None
    for insufficient history, unavailable ATR or a failed candle test. The
    caller supplies any band, width and follow-through rules. Raise ValueError
    for an invalid side or ATR shape.
    """
    if side not in ("short", "long"):
        raise ValueError(f"invalid side {side!r}")
    if atr_values.shape != candles.close.shape:
        raise ValueError(f"ATR shape {atr_values.shape} must match candles")
    if not 0 < c2_bar < len(candles.ts):
        return None
    c1_bar = c2_bar - 1
    window = candle_window(candles, SliceBounds(1, c1_bar, c2_bar + 1))
    bars = _EngulfingBars.from_candles(window, side, atr_values[c1_bar : c2_bar + 1])
    if bars.marubozu(1) is not True or not bars.possible_pair_rows().size:
        return None
    return replace(bars.geometry(1), c1_bar=c1_bar, c2_bar=c2_bar)
