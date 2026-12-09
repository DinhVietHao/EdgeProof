"""D prior-high and E first-trigger queries over prepared Quasimodo inputs."""

from bisect import bisect_left
from itertools import pairwise

import numpy as np

from engine.cards._swing import Pivot
from engine.cards.engulfing import _EngulfingBars
from engine.cards.inputs import available_atr, has_lookback
from engine.cards.quasimodo import (
    _BAND_ATR,
    QuasimodoDetection,
    QuasimodoFakeout,
    QuasimodoPattern,
    QuasimodoPriorHighs,
    QuasimodoTrigger,
)

_PRIOR_HIGH_ROWS = 50
_MIN_PRIOR_HIGHS = 2


def _prior_highs(
    detection: QuasimodoDetection, pattern: QuasimodoPattern, pivots: tuple[Pivot, ...]
) -> QuasimodoPriorHighs:
    j, k = pattern.head.extreme_index, pattern.card_id
    first, last = j - _PRIOR_HIGH_ROWS, j - 1
    if not has_lookback(last, _PRIOR_HIGH_ROWS):
        return QuasimodoPriorHighs(
            first, last, False, k, None, (), None, pattern.earliest_bar
        )

    # Successive H-001 legs of the same kind have increasing extreme rows.
    # Confirmation can lag outside the extreme-row window.
    start = bisect_left(pivots, first, key=lambda pivot: pivot.extreme_index)
    stop = bisect_left(pivots, j, lo=start, key=lambda pivot: pivot.extreme_index)
    candidates = tuple(
        dict.fromkeys(pivot for pivot in pivots[start:stop] if pivot.confirm_index <= k)
    )
    value = (
        available_atr(detection.atr_values, k)
        if len(candidates) >= _MIN_PRIOR_HIGHS
        else None
    )
    matches = None
    if value is not None:
        half_band = _BAND_ATR * value
        sign = 1 if pattern.side == "short" else -1
        qml = sign * pattern.qml
        matches = tuple(
            pivot
            for pivot in candidates
            if qml - half_band <= sign * pivot.price <= qml + half_band
        )
    return QuasimodoPriorHighs(
        first,
        last,
        True,
        k,
        value,
        candidates,
        matches,
        min(pattern.earliest_bar, first),
    )


def _prior_high_rejection(evidence: QuasimodoPriorHighs) -> str | None:
    if not evidence.full_window:
        return "insufficient_prior_high_history"
    if len(evidence.candidates) < _MIN_PRIOR_HIGHS:
        return "insufficient_prior_highs"
    if evidence.matches is None:
        return "atr_unavailable_prior_highs"
    if len(evidence.matches) < _MIN_PRIOR_HIGHS:
        return "insufficient_prior_highs"
    return None


def _trigger_close(
    bars: _EngulfingBars, first: int, last: int, level: float
) -> tuple[int, float | None] | None:
    # The directional candle helper is prepared for the opposite side, so
    # negate its close to compare with the fakeout high in sell coordinates.
    window = slice(first, last + 1)
    possible = bars.bearish_body[window] & (-bars.prices.close[window] > level)
    for offset in np.flatnonzero(possible):
        row = first + int(offset)
        value = available_atr(bars.atr_values, row)
        if value is None or bars.prices.span[row] >= value:
            return row, value
    return None


def _first_trigger(
    bars: _EngulfingBars,
    first: int,
    last: int,
    fakeouts: tuple[QuasimodoFakeout, ...],
) -> QuasimodoTrigger | None:
    # Each confirmation changes the possible anchors from the next row.
    # Between confirmations one close test covers every possible latest high.
    ends = (*(item.pivot.confirm_index for item in fakeouts), last)
    sign = 1 if bars.side == "long" else -1
    known = None
    unknown: list[QuasimodoFakeout] = []
    for fakeout, (confirm, end) in zip(fakeouts, pairwise(ends), strict=True):
        if fakeout.atr_available:
            known = fakeout
            unknown.clear()
        else:
            unknown.append(fakeout)
        start = max(first, confirm + 1)
        if start > end:
            continue
        anchors = unknown if known is None else [known, *unknown]
        level = min(sign * item.pivot.price for item in anchors)
        if (trigger := _trigger_close(bars, start, end, level)) is not None:
            row, value = trigger
            close = float(-sign * bars.prices.close[row])
            return QuasimodoTrigger(row, close, value, known, tuple(unknown))
    return None
