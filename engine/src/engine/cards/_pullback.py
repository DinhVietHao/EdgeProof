"""H-043 counter-trend failures and H-044 extension patterns."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np

from engine.cards._swing import Pivot
from engine.cards._types import CardSignal, FloatArray, _Setup, _SideBars

_TREND_BODY_FRACTION = 0.5
_MIN_COUNTERTREND_ATR = 0.5
_SIGNAL_WICK_FRACTION = 0.5
_PATTERN_PRIOR_BARS = 2

type _Variant = Literal["H-044A", "H-044B"]


def _failed_trend_bars(bars: _SideBars) -> Iterator[CardSignal]:
    prices = bars.prices
    trend = prices.body > _TREND_BODY_FRACTION * prices.span
    bearish_trend = trend & (prices.close < prices.open)
    qualifies = bearish_trend & (prices.span >= _MIN_COUNTERTREND_ATR * bars.atr)
    run_start = 0
    for i, qualifying in enumerate(qualifies):
        if qualifying:
            continue
        anchor = run_start - 1
        if (
            i > run_start
            and not bearish_trend[i]
            and bars.matches(anchor)
            and bars.can_signal(i)
            and prices.low[i] < prices.low[i - 1]
        ):
            tags = ("full_reversal",) if trend[i] else ()
            yield bars.signal(i, _Setup("H-043", anchor, tags=tags))
        run_start = i + 1


def _visible_pivot_prices(
    pivots: tuple[Pivot, ...], closed_h4: tuple[int, ...]
) -> FloatArray:
    confirms = [pivot.confirm_index for pivot in pivots]
    prices = np.array([np.nan, *(pivot.price for pivot in pivots)], dtype=float)
    # Slot zero means no confirmation. A pivot at the latest closed H4 is visible.
    slots = np.searchsorted(confirms, closed_h4, side="right")
    return prices[slots]


@dataclass
class _Pattern:
    pattern_id: int
    anchor: int
    limit: float
    last_extension: float
    joining: bool

    def joins(self, extension: float, low: float) -> bool:
        if self.joining and extension > self.last_extension:
            self.last_extension = extension
            self.limit = low
            return True
        self.joining = False
        return False


def _starting_patterns(extensions: FloatArray, variant: _Variant) -> dict[int, float]:
    first, second = extensions[:-1], extensions[1:]
    grows = second > first if variant == "H-044B" else second < first
    rows = np.flatnonzero(grows & (first > 0) & (second > 0))
    return {int(row) + _PATTERN_PRIOR_BARS: float(second[row]) for row in rows}


def _update_patterns(
    active: list[_Pattern], bars: _SideBars, index: int, extension: float
) -> list[_Pattern]:
    low = float(bars.prices.low[index])
    high = bars.prices.high[index]
    eligible = []
    survivors = []
    for pattern in active:
        if pattern.joins(extension, low):
            survivors.append(pattern)
        elif high >= pattern.limit:
            survivors.append(pattern)
            eligible.append(pattern)
    active[:] = survivors
    return eligible


def _matching_patterns(
    bars: _SideBars, variant: _Variant, pivots: FloatArray
) -> tuple[CardSignal, ...]:
    prices = bars.prices
    extensions = -np.diff(prices.low)
    starts = _starting_patterns(extensions, variant)
    active: list[_Pattern] = []
    signals: list[CardSignal] = []
    reversal = (prices.close > prices.open) | (
        prices.lower_wick >= _SIGNAL_WICK_FRACTION * prices.span
    )
    for index in range(_PATTERN_PRIOR_BARS, len(prices.close)):
        eligible = _update_patterns(active, bars, index, float(extensions[index - 1]))
        if (extension := starts.get(index)) is not None:
            _start_pattern(
                active,
                eligible,
                bars,
                index,
                extension if variant == "H-044B" else None,
            )
        if (
            reversal[index]
            and eligible
            and bars.can_signal(index)
            and (setup := _pullback_setup(eligible, variant, pivots[index])) is not None
        ):
            signals.append(bars.signal(index, setup))
    return tuple(signals)


def _start_pattern(
    active: list[_Pattern],
    eligible: list[_Pattern],
    bars: _SideBars,
    index: int,
    growing_extension: float | None,
) -> None:
    anchor = index - _PATTERN_PRIOR_BARS - 1
    if not bars.matches(anchor):
        return
    # The H1 formation index and side give stable IDs across truncations.
    pattern_id = 2 * index + int(bars.side == "short")
    pattern = _Pattern(
        pattern_id,
        anchor,
        float(bars.prices.low[index]),
        0.0 if growing_extension is None else growing_extension,
        growing_extension is not None,
    )
    active.append(pattern)
    if growing_extension is None:
        eligible.append(pattern)


def _pullback_setup(
    eligible: list[_Pattern], variant: _Variant, pivot: float
) -> _Setup | None:
    # Variant B's strictly descending pattern lows make the limit its minimum.
    if variant == "H-044B":
        if np.isnan(pivot):
            return None
        eligible = [pattern for pattern in eligible if pattern.limit >= pivot]
    if not eligible:
        return None
    return _Setup(
        variant, eligible[-1].anchor, tuple(p.pattern_id for p in reversed(eligible))
    )
