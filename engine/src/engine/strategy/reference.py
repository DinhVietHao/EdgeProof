"""Build order intents from trading-copilot crossovers and volume spread analysis."""

from collections.abc import Sequence
from math import isfinite, isnan
from typing import Literal

import numpy as np

from engine.data import Candles
from engine.indicators import FloatArray, sma
from engine.sim import BoolArray, Direction, OrderIntent
from engine.strategy.config import ReferenceParams

type Bias = Literal["bull", "bear"] | None
type _HtfRow = tuple[Bias, Bias]

_LIMIT_RANGE_FRACTION = 0.5


def _group_bias(
    closes: FloatArray, group_size: int, params: ReferenceParams
) -> list[Bias]:
    # The trailing partial group cannot supply a previous closed group's bias.
    group_closes = closes[group_size - 1 :: group_size]
    fast = sma(group_closes, params.fast_period)
    slow = sma(group_closes, params.slow_period)
    known: list[Bias] = []
    for bar in range(len(closes)):
        previous_group = bar // group_size - 1
        if previous_group < 0:
            known.append(None)
            continue
        previous_fast = fast[previous_group]
        previous_slow = slow[previous_group]
        if isnan(previous_fast) or isnan(previous_slow):
            known.append(None)
            continue
        known.append("bull" if previous_fast > previous_slow else "bear")
    return known


def htf_bias(candles: Candles, params: ReferenceParams) -> tuple[_HtfRow, ...]:
    """Return one (H4, D1) bias pair per H1 candle from the preceding closed groups.

    Pass the complete dataset so groups start at its first row. Slice the result
    alongside the candles. Bias is None when either SMA is unavailable and bear
    on an SMA tie.
    """
    h4 = _group_bias(candles.close, params.h4_group_size, params)
    d1 = _group_bias(candles.close, params.d1_group_size, params)
    return tuple(zip(h4, d1, strict=True))


def _vsa_support(
    candles: Candles, params: ReferenceParams
) -> tuple[BoolArray, BoolArray]:
    """Return per-bar long and short support masks for the reference VSA patterns."""
    long = np.zeros(len(candles.ts), dtype=np.bool_)
    short = np.zeros_like(long)
    start = max(params.vsa_window, params.trend_lookback + 1)
    if start >= len(long):
        return long, short

    spread = candles.high - candles.low
    # SMA sums oldest to newest like Array.reduce. Shift to exclude the current bar.
    average_volume = sma(candles.volume, params.vsa_window)[start - 1 : -1]
    average_spread = sma(spread, params.vsa_window)[start - 1 : -1]
    volume = candles.volume[start:]
    current_spread = spread[start:]
    low_volume = volume < params.volume_low_multiple * average_volume
    high_volume = volume > params.volume_high_multiple * average_volume
    climax = volume > params.volume_climax_multiple * average_volume
    narrow = current_spread < params.spread_narrow_multiple * average_spread
    wide = current_spread > params.spread_wide_multiple * average_spread

    prior_close = candles.close[start - 1 : -1]
    trend_base = candles.close[
        start - 1 - params.trend_lookback : -1 - params.trend_lookback
    ]
    change = prior_close - trend_base
    threshold = trend_base * params.trend_threshold
    uptrend = change > threshold
    downtrend = ~uptrend & (change < -threshold)

    close = candles.close[start:]
    open_price = candles.open[start:]
    nonzero = current_spread != 0
    position = np.divide(
        close - candles.low[start:],
        current_spread,
        out=np.zeros_like(close),
        where=nonzero,
    )
    near_high = nonzero & (position >= params.close_near_high)
    near_low = nonzero & (position <= params.close_near_low)
    no_supply = (close <= open_price) & low_volume & narrow
    no_demand = (close > open_price) & low_volume & narrow
    selling_climax = climax & wide & near_high
    buying_climax = climax & wide & near_low
    stopping_volume = high_volume & ~near_low
    long[start:] = downtrend & (no_supply | selling_climax | stopping_volume)
    short[start:] = uptrend & (no_demand | buying_climax)
    return long, short


def _intent(
    candles: Candles,
    crossover: tuple[int, Direction],
    averages: tuple[float, float],
    atr: float,
    params: ReferenceParams,
) -> OrderIntent:
    bar, direction = crossover
    fast, master = averages
    close = float(candles.close[bar])
    is_long = direction == "long"
    with_trend = is_long == (close > master)
    risk = params.with_trend_risk if with_trend else params.against_trend_risk
    stretched = abs(close - fast) > params.stretch_atr_multiple * atr
    entry = close
    if stretched:
        low = float(candles.low[bar])
        entry = low + _LIMIT_RANGE_FRACTION * (float(candles.high[bar]) - low)
    sign = 1 if is_long else -1
    return OrderIntent(
        bar=bar,
        direction=direction,
        kind="limit" if stretched else "market",
        limit_price=entry if stretched else None,
        stop_loss=entry - sign * (atr * params.stop_atr_multiple),
        tp1=entry + sign * (atr * params.tp1_atr_multiple),
        tp2=entry + sign * (atr * params.tp2_atr_multiple),
        risk_fraction=risk,
    )


def reference_intents(
    candles: Candles,
    atr: FloatArray,
    params: ReferenceParams,
    htf: Sequence[_HtfRow] | None = None,
) -> list[OrderIntent]:
    """Return time-ordered trade intents, including those before sim start_bar.

    Supply ATR in price units using the chosen period and seed, one value per
    candle. With HTF pairs, both biases must match the crossover direction.
    Raise ValueError for incompatible ATR or HTF lengths.
    """
    length = len(candles.ts)
    if atr.shape != (length,):
        raise ValueError(f"atr shape {atr.shape!r} must match {length} candles")
    if htf is not None and len(htf) != length:
        raise ValueError(f"htf length {len(htf)} must match {length} candles")

    fast = sma(candles.close, params.fast_period)
    slow = sma(candles.close, params.slow_period)
    master = sma(candles.close, params.master_period)
    bull_cross = (fast[:-1] <= slow[:-1]) & (fast[1:] > slow[1:])
    bear_cross = (fast[:-1] >= slow[:-1]) & (fast[1:] < slow[1:])
    long, short = _vsa_support(candles, params)

    intents: list[OrderIntent] = []
    for offset in np.flatnonzero(bull_cross | bear_cross):
        bar = int(offset) + 1
        atr_at_bar = float(atr[bar])
        if not isfinite(atr_at_bar) or atr_at_bar <= 0:
            continue
        required: Bias = "bull" if bull_cross[offset] else "bear"
        if htf is not None and htf[bar] != (required, required):
            continue
        support = long if required == "bull" else short
        if not support[max(0, bar - params.vsa_match_lookback) : bar + 1].any():
            continue
        direction: Direction = "long" if required == "bull" else "short"
        intents.append(
            _intent(
                candles,
                (bar, direction),
                (float(fast[bar]), float(master[bar])),
                atr_at_bar,
                params,
            )
        )
    return intents
