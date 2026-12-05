"""Check minute-bar aggregation, clock alignment, and scheduled closes."""

from datetime import datetime, timedelta
from typing import Literal

import numpy as np
import pytest
from engine.clock import build_minute_bars, last_closed_minute_bar
from engine.data import Candles

from engine import clock


def _candles(*labels: str) -> Candles:
    rows = np.arange(1, len(labels) + 1, dtype=np.float64)
    prices = 100 + np.where(rows % 2 == 0, rows, -rows)
    return Candles(
        ts=np.array(labels, dtype="datetime64[m]"),
        open=prices,
        high=prices + 3,
        low=prices - 2,
        close=prices + 1,
        volume=rows,
        volume_kind="real",
        timezone="synthetic clock",
        source_sha256="synthetic",
    )


def test_minute_buckets_keep_partial_counts_and_omit_gaps() -> None:
    m1 = _candles(
        "2021-03-22T10:04",
        "2021-03-22T10:05",
        "2021-03-22T10:07",
        "2021-03-22T10:59",
        "2021-03-22T11:00",
    )
    bars = build_minute_bars(m1, 5)

    assert bars.minutes == 5
    expected_ts = [
        "2021-03-22T10:00",
        "2021-03-22T10:05",
        "2021-03-22T10:55",
        "2021-03-22T11:00",
    ]
    np.testing.assert_array_equal(
        bars.candles.ts, np.array(expected_ts, dtype="datetime64[m]")
    )
    np.testing.assert_array_equal(bars.n_m1, [1, 2, 1, 1])
    np.testing.assert_array_equal(bars.first_m1, [0, 1, 3, 4])
    np.testing.assert_array_equal(bars.last_m1, [0, 2, 3, 4])
    np.testing.assert_array_equal(bars.candles.open, [99, 102, 104, 95])
    np.testing.assert_array_equal(bars.candles.high, [102, 105, 107, 98])
    np.testing.assert_array_equal(bars.candles.low, [97, 95, 102, 93])
    np.testing.assert_array_equal(bars.candles.close, [100, 98, 105, 96])
    np.testing.assert_array_equal(bars.candles.volume, [1, 5, 4, 5])
    assert bars.candles.volume_kind == m1.volume_kind
    assert bars.candles.timezone == m1.timezone
    assert bars.candles.source_sha256 == m1.source_sha256


def test_sixty_minutes_aggregates_to_hourly_ohlcv() -> None:
    m1 = _candles(
        "2021-03-22T10:00",
        "2021-03-22T10:15",
        "2021-03-22T10:59",
        "2021-03-22T11:00",
        "2021-03-22T11:02",
    )
    bars = build_minute_bars(m1, 60)

    np.testing.assert_array_equal(bars.candles.ts, m1.ts[[0, 3]])
    np.testing.assert_array_equal(bars.n_m1, [3, 2])
    np.testing.assert_array_equal(bars.candles.open, [99, 104])
    np.testing.assert_array_equal(bars.candles.high, [105, 107])
    np.testing.assert_array_equal(bars.candles.low, [95, 93])
    np.testing.assert_array_equal(bars.candles.close, [98, 96])
    np.testing.assert_array_equal(bars.candles.volume, [6, 9])


def test_minute_et_opens_follow_cutoff_weekend_and_session_boundaries() -> None:
    m1 = _candles(
        "2020-10-23T23:59", "2020-10-26T00:00", "2020-10-26T22:59", "2020-10-26T23:00"
    )
    bars = build_minute_bars(m1, 5)

    expected_opens = np.array(
        [
            "2020-10-23T16:55",
            "2020-10-25T18:00",
            "2020-10-26T16:55",
            "2020-10-26T17:00",
        ],
        dtype="datetime64[m]",
    )
    np.testing.assert_array_equal(bars.et_open, expected_opens)
    np.testing.assert_array_equal(
        bars.scheduled_close, expected_opens + np.timedelta64(5, "m")
    )
    np.testing.assert_array_equal(
        bars.session_date,
        np.array(
            ["2020-10-23", "2020-10-26", "2020-10-26", "2020-10-27"],
            dtype="datetime64[D]",
        ),
    )


@pytest.mark.parametrize(
    ("label", "reason"),
    [
        ("2020-10-24T00:01", "closed market time 2020-10-23 17:00:00 ET"),
        ("2020-10-25T00:01", "closed market time 2020-10-24 17:00:00 ET"),
        ("2021-03-28T03:30", "nonexistent Europe/Athens"),
        ("2021-10-31T03:30", "ambiguous Europe/Athens"),
    ],
)
def test_minute_bars_propagate_clock_errors(label: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        build_minute_bars(_candles(label), 5)


@pytest.mark.parametrize("minutes", [0, 1, 10, 45, 120, True, 5.0])
def test_minute_bars_reject_unsupported_widths(minutes: int) -> None:
    with pytest.raises(ValueError, match="minutes must be an integer"):
        build_minute_bars(_candles("2021-03-22T10:00"), minutes)


@pytest.mark.parametrize("minutes", [5, 60])
def test_minute_bars_reject_a_non_whole_hour_offset(
    monkeypatch: pytest.MonkeyPatch, minutes: int
) -> None:
    convert = clock.raw_to_et

    def half_hour_offset(label: datetime | np.datetime64) -> datetime:
        return convert(label) + timedelta(minutes=30)

    monkeypatch.setattr(clock, "raw_to_et", half_hour_offset)
    with pytest.raises(ValueError, match="whole-hour offset"):
        build_minute_bars(_candles("2021-03-22T10:10", "2021-03-22T10:40"), minutes)


def test_minute_bars_convert_each_observed_raw_hour_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    convert = clock.raw_to_et
    calls: list[np.datetime64] = []

    def track_conversion(label: np.datetime64) -> datetime:
        calls.append(label)
        return convert(label)

    monkeypatch.setattr(clock, "raw_to_et", track_conversion)
    m1 = _candles("2021-03-22T10:03", "2021-03-22T10:30", "2021-03-22T12:05")
    build_minute_bars(m1, 15)

    np.testing.assert_array_equal(
        calls, np.array(["2021-03-22T10:00", "2021-03-22T12:00"], dtype="datetime64[m]")
    )


@pytest.mark.parametrize(
    ("labels", "reason"),
    [
        (("2021-03-22T10:01", "2021-03-22T10:00"), "strictly increasing"),
        (("2021-03-22T10:00", "2021-03-22T10:00"), "strictly increasing"),
        (("NaT",), "got NaT"),
    ],
)
def test_minute_bars_require_valid_increasing_m1_labels(
    labels: tuple[str, ...], reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        build_minute_bars(_candles(*labels), 5)


def test_minute_bar_columns_have_read_only_dtypes() -> None:
    bars = build_minute_bars(_candles("2021-03-22T10:04"), 30)
    candles = bars.candles
    for column, expected_dtype in (
        (candles.ts, "datetime64[m]"),
        (bars.et_open, "datetime64[m]"),
        (bars.scheduled_close, "datetime64[m]"),
        (bars.session_date, "datetime64[D]"),
        (bars.n_m1, "int64"),
        (bars.first_m1, "int64"),
        (bars.last_m1, "int64"),
        (candles.open, "float64"),
        (candles.high, "float64"),
        (candles.low, "float64"),
        (candles.close, "float64"),
        (candles.volume, "float64"),
    ):
        assert column.dtype == np.dtype(expected_dtype)
        assert not column.flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE"):
            column.setflags(write=True)


def test_last_closed_minute_bar_keeps_shape_and_respects_partial_schedules() -> None:
    bars = build_minute_bars(_candles("2021-03-22T10:04", "2021-03-22T10:10"), 5)
    queries = np.array(
        [
            ["2021-03-22T04:15:00", "2021-03-22T04:04:59", "2021-03-22T04:05:00"],
            ["2021-03-22T04:14:59", "NaT", "2021-03-22T04:30:15"],
        ],
        dtype="datetime64[s]",
    )
    result = last_closed_minute_bar(bars, queries)

    assert result.dtype == np.int64
    np.testing.assert_array_equal(result, [[1, -1, 0], [0, -1, 1]])


def test_last_closed_minute_bar_returns_minus_one_for_empty_bars() -> None:
    bars = build_minute_bars(_candles(), 15)

    assert bars.candles.ts.size == 0
    assert bars.n_m1.size == 0
    result = last_closed_minute_bar(bars, np.datetime64("2021-03-22T04:15"))
    assert result.shape == ()
    assert result.item() == -1


@pytest.mark.parametrize(
    ("label", "close", "query", "unit"),
    [
        ("2021-03-22T10:00", "2021-03-22T04:05", "1970-01-01T00:00", "ps"),
        ("2300-01-04T10:00", "2300-01-04T03:05", "2021-01-01T00:00", "ns"),
    ],
    ids=["picoseconds", "nanoseconds"],
)
def test_last_closed_minute_bar_avoids_promotion_overflow(
    label: str, close: str, query: str, unit: Literal["ps", "ns"]
) -> None:
    bars = build_minute_bars(_candles(label), 5)
    assert bars.scheduled_close[0] == np.datetime64(close, "m")
    result = last_closed_minute_bar(bars, np.datetime64(query, unit))
    assert result.shape == ()
    assert result.dtype == np.int64
    assert result.item() == -1


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns", "m"])
def test_last_closed_minute_bar_includes_exact_close(
    unit: Literal["s", "ms", "us", "ns", "m"],
) -> None:
    bars = build_minute_bars(_candles("2021-03-22T10:00", "2021-03-22T10:05"), 5)
    close = np.datetime64("2021-03-22T04:10", unit)
    queries = np.array([close - np.timedelta64(1, unit), close])
    np.testing.assert_array_equal(last_closed_minute_bar(bars, queries), [0, 1])


@pytest.mark.parametrize(("unit", "ticks"), [("s", -30), ("7s", -1), ("as", -1)])
def test_last_closed_minute_bar_floors_negative_subminute_queries(
    unit: str, ticks: int
) -> None:
    bars = build_minute_bars(_candles("1970-01-01T06:55"), 5)
    queries = np.array([ticks, 0], dtype=f"datetime64[{unit}]")
    np.testing.assert_array_equal(last_closed_minute_bar(bars, queries), [-1, 0])


@pytest.mark.parametrize("unit", ["h", "D", "W", "2D"])
def test_last_closed_minute_bar_converts_coarse_units_exactly(unit: str) -> None:
    bars = build_minute_bars(_candles("1970-01-01T06:55", "1970-01-01T07:00"), 5)
    queries = np.array([-1, 0, 1_000_000, "NaT"], dtype=f"M8[{unit}]")
    np.testing.assert_array_equal(last_closed_minute_bar(bars, queries), [-1, 0, 1, -1])


@pytest.mark.parametrize("ticks", [np.iinfo(np.int64).min + 1, np.iinfo(np.int64).max])
def test_last_closed_minute_bar_rejects_minute_overflow(ticks: int) -> None:
    bars = build_minute_bars(_candles("2021-03-22T10:00"), 5)
    with pytest.raises(ValueError, match="int64 minute range"):
        last_closed_minute_bar(bars, np.datetime64(ticks, "h"))


@pytest.mark.parametrize(
    "dtype", ["datetime64", "datetime64[M]", "datetime64[Y]", "int64"]
)
def test_last_closed_minute_bar_rejects_dtypes_without_fixed_datetime_units(
    dtype: str,
) -> None:
    bars = build_minute_bars(_candles("2021-03-22T10:00"), 5)
    with pytest.raises(TypeError, match="fixed datetime64 unit"):
        last_closed_minute_bar(bars, np.empty(0, dtype=dtype))
