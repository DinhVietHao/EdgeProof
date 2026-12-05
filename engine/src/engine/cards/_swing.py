"""H-001 three-bar swing state and confirmed pivots."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

_LOOKBACK = 3
UNDEFINED = 0
UP = 1
DOWN = -1


@dataclass(frozen=True)
class Pivot:
    """A swing extreme in price units and its zero-based extreme and turn indices."""

    price: float
    extreme_index: int
    confirm_index: int


@dataclass(frozen=True)
class SwingSeries:
    """Per-bar H-001 state, unchanged outside bars, and pivots in confirmation order."""

    state: NDArray[np.int8]
    outside_unchanged: NDArray[np.bool_]
    pivot_lows: tuple[Pivot, ...]
    pivot_highs: tuple[Pivot, ...]


def _next_state(prior: int, up: bool, down: bool, close_change: float) -> int:
    if up and down:
        close_direction = UP if close_change > 0 else DOWN if close_change < 0 else 0
        return (
            close_direction
            if prior == UNDEFINED or close_direction == -prior
            else prior
        )
    if up:
        return UP
    if down:
        return DOWN
    return prior


def swing_series(high: ArrayLike, low: ArrayLike, close: ArrayLike) -> SwingSeries:
    """Return H-001 state and pivots for chronological OHLC prices in the same units.

    State is recorded after each bar; a pivot is confirmed at the opposite turn.
    Raise ValueError if the columns are not equally sized one-dimensional arrays.
    """
    highs, lows, closes = (
        np.asarray(values, dtype=float) for values in (high, low, close)
    )
    if highs.ndim != 1 or lows.shape != highs.shape or closes.shape != highs.shape:
        raise ValueError("swing high, low and close must be equally sized 1-D arrays")
    size = len(highs)
    states = np.zeros(size, dtype=np.int8)
    unchanged = np.zeros(size, dtype=np.bool_)
    if size <= _LOOKBACK:
        return SwingSeries(states, unchanged, (), ())

    up = highs[_LOOKBACK:] > sliding_window_view(highs[:-1], _LOOKBACK).max(axis=1)
    down = lows[_LOOKBACK:] < sliding_window_view(lows[:-1], _LOOKBACK).min(axis=1)
    pivot_lows: list[Pivot] = []
    pivot_highs: list[Pivot] = []
    state = UNDEFINED
    extreme = _LOOKBACK
    for i in range(_LOOKBACK, size):
        up_break, down_break = bool(up[i - _LOOKBACK]), bool(down[i - _LOOKBACK])
        next_state = _next_state(
            state, up_break, down_break, float(closes[i] - closes[i - 1])
        )
        states[i] = next_state
        unchanged[i] = up_break and down_break and next_state == state
        # The turning bar contributes to both legs; ties keep the first extreme.
        if state == UP and highs[i] > highs[extreme]:
            extreme = i
        elif state == DOWN and lows[i] < lows[extreme]:
            extreme = i
        if next_state == state:
            continue
        if state == UP:
            pivot_highs.append(Pivot(float(highs[extreme]), extreme, i))
        elif state == DOWN:
            pivot_lows.append(Pivot(float(lows[extreme]), extreme, i))
        extreme = i
        state = next_state
    return SwingSeries(states, unchanged, tuple(pivot_lows), tuple(pivot_highs))
