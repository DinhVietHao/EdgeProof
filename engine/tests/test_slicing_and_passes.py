"""Check reference slice boundaries and inputs shared by both passes."""

from dataclasses import replace

import numpy as np
import pytest
from engine.data import Candles
from engine.passes import run_reference_passes
from engine.sim import SimConfig
from engine.slicing import SliceBounds, candle_window, slice_bounds
from engine.strategy import ReferenceParams


@pytest.fixture
def candles() -> Candles:
    """Supply seven distinguishable candle rows and dataset metadata."""
    rows = np.arange(7, dtype=np.float64)
    return Candles(
        ts=rows.astype("datetime64[m]"),
        open=rows + 10,
        high=rows + 20,
        low=rows + 5,
        close=rows + 15,
        volume=rows + 100,
        volume_kind="tick",
        timezone="UTC",
        source_sha256="synthetic",
    )


def test_slice_bounds_puts_all_remainder_in_the_last_slice() -> None:
    assert slice_bounds(11, 3) == (
        SliceBounds(1, 0, 3),
        SliceBounds(2, 3, 6),
        SliceBounds(3, 6, 11),
    )


@pytest.mark.parametrize(("rows", "count"), [(7, 0), (7, -1), (2, 3), (0, 1)])
def test_slice_bounds_rejects_invalid_count_or_empty_slices(
    rows: int, count: int
) -> None:
    with pytest.raises(ValueError, match=rf"\b{count}\b" if count >= 0 else "-1"):
        slice_bounds(rows, count)


def test_candle_window_keeps_columns_and_metadata_aligned(candles: Candles) -> None:
    window = candle_window(candles, SliceBounds(2, 2, 5))
    for name in ("ts", "open", "high", "low", "close", "volume"):
        column = getattr(window, name)
        np.testing.assert_array_equal(column, getattr(candles, name)[2:5])
        assert not column.flags.writeable
    assert window.volume_kind == candles.volume_kind
    assert window.timezone == candles.timezone
    assert window.source_sha256 == candles.source_sha256


def test_reference_passes_reject_short_slice(candles: Candles) -> None:
    with pytest.raises(ValueError, match="slice 1 has 3 rows, needs 4"):
        run_reference_passes(
            candles, ReferenceParams.parity(), SimConfig.parity(), 2, 4
        )


def test_reference_passes_align_per_bar_costs_to_each_slice(candles: Candles) -> None:
    parity = SimConfig.parity()
    spread = np.arange(len(candles.ts), dtype=np.float64)
    rollover = spread % 2 == 0
    config = replace(
        parity, costs=replace(parity.costs, spread=spread, rollover=rollover)
    )

    slices = run_reference_passes(candles, ReferenceParams.parity(), config, 2, 3)

    for result in slices:
        window = slice(result.bounds.start, result.bounds.end)
        for sim in (result.raw, result.filtered):
            np.testing.assert_array_equal(sim.config.costs.spread, spread[window])
            np.testing.assert_array_equal(sim.config.costs.rollover, rollover[window])
