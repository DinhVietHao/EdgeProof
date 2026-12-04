"""Causal, float64 indicators with NaN warm-up."""

from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

type FloatArray = NDArray[np.float64]
type AtrSeed = Literal["talib", "first_bar_range"]


def _series(values: ArrayLike) -> FloatArray:
    series = np.asarray(values, dtype=np.float64)
    if series.ndim != 1:
        raise ValueError(f"expected a one-dimensional series, got shape {series.shape}")
    return series


def _check_period(n: int) -> None:
    if n < 1:
        raise ValueError(f"period must be at least 1, got {n}")


def _prepare(values: ArrayLike, n: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    _check_period(n)
    series = _series(values)
    valid_indices = np.flatnonzero(~np.isnan(series))
    start = int(valid_indices[0]) if valid_indices.size else len(series)
    valid = series[start:]
    if np.isnan(valid).any():
        raise ValueError("NaN after the first valid value")
    result = np.full_like(series, np.nan)
    return valid, result, result[start:]


def sma(values: ArrayLike, n: int) -> FloatArray:
    """Return n-bar simple means; reject invalid period or interior NaN."""
    valid, result, output = _prepare(values, n)
    if len(valid) >= n:
        windows = sliding_window_view(valid, n)
        totals = np.zeros(len(windows), dtype=np.float64)
        # Accumulate across the window in chronological order for strict signal ties.
        for offset in range(n):
            totals += windows[:, offset]
        output[n - 1 :] = totals / n
    return result


def wma(values: ArrayLike, n: int) -> FloatArray:
    """Return n-bar means weighted 1…n oldest first.

    Reject an invalid period or NaN after the first valid value.
    """
    valid, result, output = _prepare(values, n)
    if len(valid) >= n:
        weights = np.arange(1, n + 1, dtype=np.float64)
        output[n - 1 :] = sliding_window_view(valid, n) @ weights / (n * (n + 1) / 2)
    return result


def ema(values: ArrayLike, n: int) -> FloatArray:
    """Return SMA-seeded n-bar EMA; reject invalid period or interior NaN."""
    valid, result, output = _prepare(values, n)
    if len(valid) < n:
        return result
    alpha = 2 / (n + 1)
    average = valid[:n].mean()
    output[n - 1] = average
    # Each EMA depends on the preceding EMA.
    for index in range(n, len(valid)):
        average = valid[index] * alpha + average * (1 - alpha)
        output[index] = average
    return result


def _wilder(values: FloatArray, n: int) -> FloatArray:
    result = np.full_like(values, np.nan)
    if len(values) < n:
        return result
    # Trading-copilot and TA-Lib accumulate seed values in chronological order.
    total = 0.0
    for value in values[:n]:
        total = total + float(value)
    average = total / n
    result[n - 1] = average
    # Wilder smoothing uses the preceding smoothed value.
    for index in range(n, len(values)):
        average = (average * (n - 1) + values[index]) / n
        result[index] = average
    return result


def rsi(values: ArrayLike, n: int) -> FloatArray:
    """Return n-change Wilder RSI (0–100); reject invalid period or interior NaN."""
    valid, result, output = _prepare(values, n)
    if len(valid) <= n:
        return result
    changes = np.diff(valid)
    gains = _wilder(np.maximum(changes, 0), n)[n - 1 :]
    losses = _wilder(np.maximum(-changes, 0), n)[n - 1 :]
    has_losses = losses != 0
    strengths = gains[has_losses] / losses[has_losses]
    scores = np.empty_like(gains)
    scores[has_losses] = 100 - 100 / (1 + strengths)
    scores[~has_losses] = np.where(gains[~has_losses] > 0, 100, 50)
    output[n:] = scores
    return result


def true_range(high: ArrayLike, low: ArrayLike, close: ArrayLike) -> FloatArray:
    """Return per-bar true range in price units; reject unequal lengths or NaNs."""
    highs, lows, closes = map(_series, (high, low, close))
    if not (len(highs) == len(lows) == len(closes)):
        raise ValueError("high, low, and close must have equal lengths")
    if any(np.isnan(series).any() for series in (highs, lows, closes)):
        raise ValueError("high, low, and close must not contain NaN")
    ranges = highs - lows
    ranges[1:] = np.maximum(
        ranges[1:],
        np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])),
    )
    return ranges


def atr(
    high: ArrayLike,
    low: ArrayLike,
    close: ArrayLike,
    n: int = 14,
    *,
    seed: AtrSeed = "talib",
) -> FloatArray:
    """Return Wilder ATR in price units with NaN warm-up.

    The talib seed starts at index n; first_bar_range starts at n - 1
    when there are more than n bars. Trading-copilot uses zeros for warm-up.
    Both warm-ups fail the strategy's ATR > 0 gate.
    Raise ValueError for invalid period, seed, or true-range inputs.
    """
    _check_period(n)
    if seed not in ("talib", "first_bar_range"):
        raise ValueError(f"unknown ATR seed {seed!r}")
    ranges = true_range(high, low, close)
    result = np.full_like(ranges, np.nan)
    if len(ranges) > n:
        start = 1 if seed == "talib" else 0
        result[start:] = _wilder(ranges[start:], n)
    return result
