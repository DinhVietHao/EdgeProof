"""Shared causal inputs for R12 cards."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike, NDArray

from engine.data import Candles
from engine.indicators import FloatArray, sma

_VOLUME_WINDOW = 20
_SPIKE_MULTIPLE = 3
_MAX_FLOAT_TICK_COUNT = 2**53
UNKNOWN = -1
NON_SPIKE = 0
SPIKE = 1


def validate_raw_candles(candles: Candles) -> None:
    """Check raw bid OHLC prices and strictly increasing minute timestamps.

    Ignore volume and accept empty input. Raise ValueError at the first
    zero-based row with invalid OHLC or time.
    """
    bad_prices = ~(
        np.isfinite(candles.open)
        & np.isfinite(candles.high)
        & np.isfinite(candles.low)
        & np.isfinite(candles.close)
        & (candles.low <= np.minimum(candles.open, candles.close))
        & (np.maximum(candles.open, candles.close) <= candles.high)
    )
    bad_times = np.isnat(candles.ts)
    bad_times[1:] |= candles.ts[1:] <= candles.ts[:-1]
    bad = np.flatnonzero(bad_prices | bad_times)
    if bad.size:
        row = int(bad[0])
        problem = (
            "invalid OHLC" if bad_prices[row] else "invalid or non-increasing time"
        )
        raise ValueError(f"row {row}: {problem}")


def _tick_count(value: object, row: int) -> int:
    if (
        isinstance(value, (int, np.integer))
        and not isinstance(value, (bool, np.timedelta64))
        and value >= 0
    ):
        return int(value)
    if isinstance(value, (float, np.floating)) and isfinite(value):
        count = int(value)
        if 0 <= count <= _MAX_FLOAT_TICK_COUNT and value == count:
            return count
    raise ValueError(
        f"expected a nonnegative integer tick volume at row {row}, got {value!r}; "
        f"floating-point counts must be at most {_MAX_FLOAT_TICK_COUNT}"
    )


def _tick_counts(volume: ArrayLike) -> list[int]:
    # Inferred dtypes can round a mix of signed and unsigned integer counts.
    series = (
        volume if isinstance(volume, np.ndarray) else np.asarray(volume, dtype=object)
    )
    if series.ndim != 1:
        raise ValueError(
            f"expected a one-dimensional tick volume series, got {series.shape}"
        )
    values = series.tolist() if series.dtype.kind in "iuf" else series
    return [_tick_count(value, row) for row, value in enumerate(values)]


def volume_ma20(volume: ArrayLike) -> FloatArray:
    """Return float64 mean tick volume over 20 rows ending at each row.

    The chronological volume series includes all spikes. The first 19 rows
    are NaN. Raise ValueError for an invalid series shape or tick count.
    """
    return sma(_tick_counts(volume), _VOLUME_WINDOW)


def spike_mask(volume: ArrayLike) -> NDArray[np.int8]:
    """Classify each chronological tick volume against its own 20-row window.

    Return int8 codes UNKNOWN for the first 19 rows, SPIKE when a bar's
    volume strictly exceeds three times its window mean, and NON_SPIKE
    otherwise. Raise ValueError unless the series is one-dimensional and each
    count is a nonnegative integer or an integral float up to 2**53.
    """
    return np.array(_spike_statuses(_tick_counts(volume)), dtype=np.int8)


def _spike_statuses(ticks: Sequence[int]) -> list[int]:
    # Python integers keep both sides exact even when the products exceed int64.
    statuses = [UNKNOWN] * len(ticks)
    prior_rows = _VOLUME_WINDOW - 1
    total = sum(ticks[:prior_rows])
    for row in range(prior_rows, len(ticks)):
        current = ticks[row]
        total += current
        statuses[row] = (
            SPIKE if _VOLUME_WINDOW * current > _SPIKE_MULTIPLE * total else NON_SPIKE
        )
        total -= ticks[row - prior_rows]
    return statuses


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class PreparedVolumeSeries:
    """Keep an immutable snapshot of tick counts and statuses for repeated queries."""

    _ticks: tuple[int, ...]
    _statuses: tuple[int, ...]

    def __init__(
        self, volume: ArrayLike, *, mask: NDArray[np.int8] | None = None
    ) -> None:
        """Snapshot a series in ticks and compute statuses unless a mask is supplied.

        A supplied mask must classify the same counts. Raise ValueError for
        invalid tick counts or incompatible volume and mask shapes.
        """
        ticks = _tick_counts(volume)
        if mask is not None and mask.shape != (len(ticks),):
            raise ValueError(
                f"volume shape {(len(ticks),)} and mask shape {mask.shape} "
                "must match as one-dimensional arrays"
            )
        statuses = _spike_statuses(ticks) if mask is None else mask.tolist()
        object.__setattr__(self, "_ticks", tuple(ticks))
        object.__setattr__(self, "_statuses", tuple(statuses))

    def spike_excluded_mean(self, first: int, last: int) -> float | None:
        """Return the correctly rounded mean in ticks for inclusive zero-based rows.

        Return None for an empty or out-of-bounds range, unknown spike status
        in the range, or no retained rows.
        """
        if not 0 <= first <= last < len(self._ticks):
            return None
        rows = slice(first, last + 1)
        statuses = self._statuses[rows]
        if UNKNOWN in statuses:
            return None
        retained = [
            tick
            for tick, status in zip(self._ticks[rows], statuses, strict=True)
            if status == NON_SPIKE
        ]
        return sum(retained) / len(retained) if retained else None


def spike_excluded_mean(
    volume: ArrayLike, mask: NDArray[np.int8], first: int, last: int
) -> float | None:
    """Return the correctly rounded mean tick volume over an inclusive range.

    The mask must classify the same chronological counts and use zero-based
    rows. Return None for an empty or out-of-bounds range, unknown status in
    the range, or no retained rows. Raise ValueError for invalid counts or
    incompatible volume and mask shapes.
    """
    return PreparedVolumeSeries(volume, mask=mask).spike_excluded_mean(first, last)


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
