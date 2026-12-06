"""Pin the reused pivot and closed-bar lookups needed by R12 cards."""

from datetime import datetime, timedelta

import numpy as np
import pytest
from engine.cards import Pivot, swing_series
from engine.data import Candles
from numpy.typing import NDArray

from engine import clock


def _candles(labels: NDArray[np.datetime64]) -> Candles:
    prices = np.full(labels.size, 10.0)
    return Candles(
        ts=labels.astype("datetime64[m]"),
        open=prices,
        high=prices + 1,
        low=prices - 1,
        close=prices,
        volume=np.ones(labels.size),
        volume_kind="tick",
        timezone=None,
        source_sha256="synthetic",
    )


@pytest.mark.parametrize("side", [1, -1], ids=["pivot-low", "pivot-high"])
def test_h1_pivot_is_visible_from_the_confirming_bar_close(side: int) -> None:
    highs = np.array([9, 9, 9, 8, 8, 9, 10, 10])
    lows = np.array([3, 3, 3, 2, 1, 1, 2, 2])
    if side == -1:
        highs, lows = -lows, -highs
    closes = np.full(8, 4 * side)
    pivot = Pivot(float(side), 4, 6)

    for count, expected in [(5, ()), (6, ()), (7, (pivot,)), (8, (pivot,))]:
        swing = swing_series(highs[:count], lows[:count], closes[:count])
        assert (swing.pivot_lows if side == 1 else swing.pivot_highs) == expected


def test_d1_lookback_includes_the_day_only_from_its_exact_scheduled_close() -> None:
    first_day = np.array("2018-01-01", dtype="datetime64[D]")
    days = np.busday_offset(first_day, np.arange(250))
    raw_16_et = days + np.timedelta64(23, "h")
    final_15_et = raw_16_et[-1] - np.timedelta64(1, "h")
    h1 = _candles(np.insert(raw_16_et, -1, final_15_et))
    bars = clock.build_d1_w1(h1)
    schedules = clock._period_closes(bars.d1, 0)

    scheduled_close = datetime(2018, 12, 14, 17)
    assert len(bars.d1) == 250
    assert schedules[-1] == scheduled_close
    assert bars.last_closed_d1[-2:] == (248, 249)

    second = timedelta(seconds=1)
    queries = [scheduled_close - second, scheduled_close, scheduled_close + second]
    closed = clock._last_closed(queries, schedules)
    assert closed == (248, 249, 249)
    assert [len(bars.d1[max(0, end - 249) : end + 1]) for end in closed] == [
        249,
        250,
        250,
    ]


def test_m15_last_completed_lookup_handles_partial_buckets_and_gaps() -> None:
    labels = np.array(
        [
            "2021-03-22T10:04",
            "2021-03-22T10:14",
            "2021-03-22T10:16",
            "2021-03-22T10:49",
        ],
        dtype="datetime64[m]",
    )
    bars = clock.build_minute_bars(_candles(labels), 15)
    queries = np.datetime64("2021-03-22T04:00:00") + np.array(
        [899, 900, 901, 1799, 1800, 2700, 3599, 3600, 3601], dtype="timedelta64[s]"
    )

    np.testing.assert_array_equal(bars.n_m1, [2, 1, 1])
    np.testing.assert_array_equal(
        clock.last_closed_minute_bar(bars, queries), [-1, 0, 0, 0, 1, 1, 1, 2, 2]
    )
