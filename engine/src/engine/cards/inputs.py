"""Shared causal inputs for R12 cards."""

from math import isfinite

import numpy as np
from numpy.typing import ArrayLike, NDArray

from engine.indicators import FloatArray, sma

_VOLUME_WINDOW = 20
_SPIKE_MULTIPLE = 3
UNKNOWN = -1
NON_SPIKE = 0
SPIKE = 1


def volume_ma20(volume: ArrayLike) -> FloatArray:
    """Return float64 mean tick volume over 20 rows ending at each row.

    The chronological volume series includes all spikes. The first 19 rows
    are NaN. Raise ValueError for invalid series shape or interior NaN.
    """
    return sma(volume, _VOLUME_WINDOW)


def spike_mask(volume: ArrayLike) -> NDArray[np.int8]:
    """Classify each chronological tick volume against its own 20-row window.

    Return int8 codes UNKNOWN for the first 19 rows, SPIKE when a bar's
    volume strictly exceeds three times its window mean, and NON_SPIKE
    otherwise. Raise ValueError for nonintegral, negative or nonfinite counts
    or an input other than a one-dimensional numeric series.
    """
    series = np.asarray(volume)
    if series.ndim != 1 or series.dtype.kind not in "iuf":
        raise ValueError(
            f"expected a one-dimensional tick volume series, got {series.shape} "
            f"with dtype {series.dtype}"
        )
    invalid = ~np.isfinite(series) | (series < 0)
    if series.dtype.kind == "f":
        invalid |= series != np.trunc(series)
    if invalid.any():
        row = int(invalid.argmax())
        raise ValueError(
            f"expected a nonnegative integer tick volume at row {row}, "
            f"got {series[row]}"
        )

    # Python integers keep both sides exact even when the products exceed int64.
    ticks = [int(value) for value in series]
    mask = np.full(len(ticks), UNKNOWN, dtype=np.int8)
    prior_rows = _VOLUME_WINDOW - 1
    total = sum(ticks[:prior_rows])
    for row in range(prior_rows, len(ticks)):
        current = ticks[row]
        total += current
        mask[row] = (
            SPIKE if _VOLUME_WINDOW * current > _SPIKE_MULTIPLE * total else NON_SPIKE
        )
        total -= ticks[row - prior_rows]
    return mask


def spike_excluded_mean(
    volume: FloatArray, mask: NDArray[np.int8], first: int, last: int
) -> float | None:
    """Return mean tick volume over the inclusive zero-based row range.

    The mask must classify the same volume series. Return None for an empty
    or out-of-bounds range, unknown status in the range, or no retained rows.
    Raise ValueError for mismatched volume and mask shapes.
    """
    if volume.ndim != 1 or mask.shape != volume.shape:
        raise ValueError(
            f"volume shape {volume.shape} and mask shape {mask.shape} "
            "must match as one-dimensional arrays"
        )
    if not 0 <= first <= last < len(volume):
        return None
    rows = slice(first, last + 1)
    statuses = mask[rows]
    if np.any(statuses == UNKNOWN):
        return None
    retained = volume[rows][statuses == NON_SPIKE]
    return float(retained.mean()) if retained.size else None


def has_lookback(bar: int, rows: int) -> bool:
    """Return whether a positive row count ending at zero-based bar fits history."""
    return rows > 0 and bar >= rows - 1


def available_atr(
    atr_values: FloatArray, bar: int, *, require_positive: bool = True
) -> float | None:
    """Read production Wilder ATR at a zero-based bar, in price units.

    Return None for a missing bar or nonfinite ATR. Rules requiring positive
    ATR also receive None for nonpositive values.
    """
    if not 0 <= bar < len(atr_values):
        return None
    value = float(atr_values[bar])
    if not isfinite(value) or (require_positive and value <= 0):
        return None
    return value
