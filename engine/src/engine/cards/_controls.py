"""Candle eligibility for card-conditioned random baseline signals."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from math import floor
from statistics import median

import numpy as np

from engine.cards._congestion import (
    _ZONE_LIFE,
    _advance_zones,
    _congestions,
    _make_zone,
    _pattern_tags,
)
from engine.cards._pullback import (
    _MIN_COUNTERTREND_ATR,
    _PATTERN_PRIOR_BARS,
    _SIGNAL_WICK_FRACTION,
    _TREND_BODY_FRACTION,
    _Pattern,
    _pullback_setup,
    _start_pattern,
    _starting_patterns,
    _update_patterns,
    _Variant,
    _visible_pivot_prices,
)
from engine.cards._swing import SwingSeries, swing_series
from engine.cards._types import (
    Card,
    CardSignal,
    FloatArray,
    Zone,
    _Prices,
    _Setup,
    _SideBars,
)
from engine.clock import H4Bars
from engine.data import Candles
from engine.sim import Direction

_CONGESTION_ANCHOR_LAG = 2
_ZONE_DISTANCE_ATR = 1


@dataclass(frozen=True)
class _ControlPools:
    long: tuple[CardSignal, ...]
    short: tuple[CardSignal, ...]


def _anchor_lag(placed: Sequence[CardSignal], side: Direction) -> int | None:
    lags = [
        signal.signal_index - signal.anchor_index
        for signal in placed
        if signal.side == side
    ]
    return max(1, floor(median(lags) + 0.5)) if lags else None


def _eligible_bar(bars: _SideBars, index: int) -> bool:
    return (
        index < len(bars.atr) - 1
        and bool(0 < bars.atr[index] < np.inf)
        and bool(bars.prices.span[index] > 0)
    )


def _congestion_controls(bars: _SideBars) -> Iterator[CardSignal]:
    breakouts = {congestion.end for congestion in _congestions(bars.prices)}
    for index in range(_CONGESTION_ANCHOR_LAG, len(bars.atr) - 1):
        anchor = index - _CONGESTION_ANCHOR_LAG
        if (
            index - 1 not in breakouts
            and bars.matches(anchor)
            and _eligible_bar(bars, index)
        ):
            yield bars.signal(index, _Setup("H-041", anchor))


def _trend_controls(bars: _SideBars, lag: int | None) -> Iterator[CardSignal]:
    if lag is None:
        return
    prices = bars.prices
    trend = prices.body > _TREND_BODY_FRACTION * prices.span
    countertrend = (
        trend
        & (prices.close < prices.open)
        & (prices.span >= _MIN_COUNTERTREND_ATR * bars.atr)
    )
    for index in range(lag, len(bars.atr) - 1):
        anchor = index - lag
        if (
            not trend[index]
            and not countertrend[index - 1]
            and bars.matches(anchor)
            and _eligible_bar(bars, index)
        ):
            yield bars.signal(index, _Setup("H-043", anchor))


def _active_zone_bars(prices: _Prices) -> Iterator[tuple[int, tuple[Zone, ...]]]:
    # History stores only the last directional event. Replay the existing zone
    # transitions to see the same live zones at the time of each signal.
    history: list[Zone] = []
    live: dict[int, Zone] = {}
    by_end = {congestion.end: congestion for congestion in _congestions(prices)}
    for index in range(1, len(prices.close) - 1):
        _advance_zones(live, history, prices, index)
        if (formed := by_end.get(index)) is not None:
            _make_zone(history, live, formed)
        active = tuple(
            zone
            for zone in live.values()
            if zone.breakout_index is not None or index - zone.fixed_index <= _ZONE_LIFE
        )
        yield index, active


def _zone_control(
    bars: _SideBars, index: int, zones: Sequence[Zone], lag: int | None
) -> CardSignal | None:
    if lag is None or not bars.matches(index - lag) or not _eligible_bar(bars, index):
        return None
    tags = _pattern_tags(bars.prices, index)
    if not tags:
        return None
    point = bars.prices.low[index] if bars.side == "long" else -bars.prices.low[index]
    distance = _ZONE_DISTANCE_ATR * bars.atr[index]
    if any(max(zone.bottom - point, point - zone.top, 0) < distance for zone in zones):
        return None
    return bars.signal(index, _Setup("H-042", index - lag, tags=tags))


def _zone_controls(
    long: _SideBars, short: _SideBars, lags: tuple[int | None, int | None]
) -> _ControlPools:
    if lags == (None, None):
        return _ControlPools((), ())
    buys: list[CardSignal] = []
    sells: list[CardSignal] = []
    for index, zones in _active_zone_bars(long.prices):
        if (buy := _zone_control(long, index, zones, lags[0])) is not None:
            buys.append(buy)
        if (sell := _zone_control(short, index, zones, lags[1])) is not None:
            sells.append(sell)
    return _ControlPools(tuple(buys), tuple(sells))


def _pullback_controls(
    bars: _SideBars, variant: _Variant, pivots: FloatArray
) -> Iterator[CardSignal]:
    prices = bars.prices
    extensions = -np.diff(prices.low)
    first, second = extensions[:-1], extensions[1:]
    fits = second >= first if variant == "H-044A" else second <= first
    starts = frozenset(
        np.flatnonzero(fits & (first > 0) & (second > 0)) + _PATTERN_PRIOR_BARS
    )
    opposite: _Variant = "H-044B" if variant == "H-044A" else "H-044A"
    overlap_tag = "growing" if variant == "H-044A" else "shrinking"
    overlap = _starting_patterns(extensions, opposite)
    reversal = (prices.close > prices.open) | (
        prices.lower_wick >= _SIGNAL_WICK_FRACTION * prices.span
    )
    active: list[_Pattern] = []
    for index in range(_PATTERN_PRIOR_BARS, len(prices.close) - 1):
        # Control patterns never join. Start them after killing older patterns.
        eligible = _update_patterns(active, bars, index, float(extensions[index - 1]))
        if index in starts:
            on_formation = eligible if variant == "H-044A" else []
            _start_pattern(active, on_formation, bars, index, None)
        if not reversal[index] or not _eligible_bar(bars, index):
            continue
        if (setup := _pullback_setup(eligible, variant, pivots[index])) is None:
            continue
        # Pattern IDs encode formation index and side, as in the primary detector.
        if any(pattern_id // 2 in overlap for pattern_id in setup.ids):
            setup = replace(setup, tags=(overlap_tag,))
        yield bars.signal(index, setup)


@dataclass(frozen=True)
class _ControlBars:
    long: _SideBars
    short: _SideBars
    h4: H4Bars

    @classmethod
    def from_candles(
        cls, candles: Candles, h1: SwingSeries, atr: FloatArray, h4: H4Bars
    ) -> _ControlBars:
        return cls(
            _SideBars("long", _Prices.for_side(candles, "long"), h1, atr),
            _SideBars("short", _Prices.for_side(candles, "short"), h1, atr),
            h4,
        )

    def pools(self, card: Card, lags: tuple[int | None, int | None]) -> _ControlPools:
        if card == "H-041":
            return _ControlPools(
                tuple(_congestion_controls(self.long)),
                tuple(_congestion_controls(self.short)),
            )
        if card == "H-042":
            return _zone_controls(self.long, self.short, lags)
        if card == "H-043":
            return _ControlPools(
                tuple(_trend_controls(self.long, lags[0])),
                tuple(_trend_controls(self.short, lags[1])),
            )
        h4 = self.h4
        swing = swing_series(
            [bar.high for bar in h4.h4],
            [bar.low for bar in h4.h4],
            [bar.close for bar in h4.h4],
        )
        lows = _visible_pivot_prices(swing.pivot_lows, h4.last_closed_h4)
        highs = -_visible_pivot_prices(swing.pivot_highs, h4.last_closed_h4)
        return _ControlPools(
            tuple(_pullback_controls(self.long, card, lows)),
            tuple(_pullback_controls(self.short, card, highs)),
        )
