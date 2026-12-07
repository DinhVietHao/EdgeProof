"""Raw candle validation shared by H-045 and H-046."""

from collections.abc import Callable
from dataclasses import replace
from math import inf, nan

import numpy as np
import pytest
from engine.cards.inputs import validate_raw_candles
from engine.cards.midzone import detect_midzone
from engine.cards.quasimodo import detect_quasimodo
from engine.data import Candles

from ._fixtures import Bar, candles

OFF_GRID: Bar = (100.003, 100.007, 100.001, 100.005)
READERS = (validate_raw_candles, detect_midzone, detect_quasimodo)


@pytest.mark.parametrize("reader", READERS)
def test_raw_validation_accepts_empty_flat_off_grid_and_ignored_volume(
    reader: Callable[[Candles], object],
) -> None:
    reader(candles([]))
    source = candles([OFF_GRID, (100, 100, 100, 100)])
    reader(replace(source, volume=np.array([nan, -1])))


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize(
    "bad_bar",
    [
        (nan, 102, 99, 101),
        (100, inf, 99, 101),
        (100, 102, -inf, 101),
        (100, 102, 99, nan),
        (100, 102, 100.5, 101),
        (100, 100.5, 99, 101),
    ],
)
def test_raw_validation_reports_first_bad_price_row(
    reader: Callable[[Candles], object],
    bad_bar: Bar,
) -> None:
    source = candles([OFF_GRID, bad_bar, OFF_GRID])
    timestamps = source.ts.copy()
    timestamps[2] = timestamps[1]
    with pytest.raises(ValueError, match=r"^row 1: invalid OHLC$"):
        reader(replace(source, ts=timestamps))


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("offset", [None, 0, -1], ids=["NaT", "equal", "backward"])
def test_raw_validation_reports_first_bad_time_row(
    reader: Callable[[Candles], object],
    offset: int | None,
) -> None:
    source = candles([OFF_GRID, OFF_GRID, (100, 101, 99, nan)])
    timestamps = source.ts.copy()
    timestamps[1] = (
        np.datetime64("NaT", "m")
        if offset is None
        else timestamps[0] + np.timedelta64(offset, "m")
    )
    with pytest.raises(ValueError, match=r"^row 1: invalid or non-increasing time$"):
        reader(replace(source, ts=timestamps))
