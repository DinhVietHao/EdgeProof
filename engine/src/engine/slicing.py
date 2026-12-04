"""Split a candle dataset into contiguous reference windows."""

from dataclasses import dataclass, replace

from engine.data import Candles


@dataclass(frozen=True, slots=True)
class SliceBounds:
    """Identify a one-based slice with zero-based, end-exclusive row bounds."""

    number: int
    start: int
    end: int


def slice_bounds(n_rows: int, count: int) -> tuple[SliceBounds, ...]:
    """Partition n_rows into count slices, adding the remainder to the last.

    Raise ValueError if count is less than one or a slice would be empty.
    """
    if count < 1:
        raise ValueError(f"slice count must be positive, got {count}")
    size = n_rows // count
    if size < 1:
        raise ValueError(f"cannot split {n_rows} rows into {count} nonempty slices")
    return tuple(
        SliceBounds(
            index + 1,
            index * size,
            n_rows if index == count - 1 else (index + 1) * size,
        )
        for index in range(count)
    )


def candle_window(candles: Candles, bounds: SliceBounds) -> Candles:
    """Return the candle rows in bounds, retaining the dataset metadata."""
    window = slice(bounds.start, bounds.end)
    return replace(
        candles,
        ts=candles.ts[window],
        open=candles.open[window],
        high=candles.high[window],
        low=candles.low[window],
        close=candles.close[window],
        volume=candles.volume[window],
    )
