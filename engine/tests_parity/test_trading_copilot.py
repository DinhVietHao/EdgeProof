"""Compare each registered XAU slice to the trading-copilot ee60ee3 formulas."""

import numpy as np
import pytest
from engine.data import load_registered
from engine.indicators import FloatArray, atr, sma

_SMA_PERIODS = (10, 21, 200)
_ATR_PERIOD = 14
_SLICE_COUNT = 10
_TOLERANCE = 1e-9


def _reference_sma(values: list[float], n: int) -> list[float | None]:
    averages: list[float | None] = [None] * len(values)
    for i in range(n - 1, len(values)):
        acc = 0.0
        for value in values[i - n + 1 : i + 1]:
            acc = acc + value
        averages[i] = acc / n
    return averages


def _reference_atr(
    high: list[float], low: list[float], close: list[float], n: int = 14
) -> list[float]:
    averages = [0.0] * len(close)
    if len(close) <= n:
        return averages
    ranges = [high[0] - low[0]]
    for i in range(1, len(close)):
        ranges.append(
            max(
                high[i] - low[i],
                abs(high[i] - close[i - 1]),
                abs(low[i] - close[i - 1]),
            )
        )
    acc = 0.0
    for value in ranges[:n]:
        acc = acc + value
    smoothed = acc / n
    averages[n - 1] = smoothed
    for i in range(n, len(close)):
        smoothed = (smoothed * (n - 1) + ranges[i]) / n
        averages[i] = smoothed
    return averages


def _max_difference(actual: FloatArray, expected: FloatArray) -> float:
    warmup = np.isnan(expected)
    np.testing.assert_array_equal(np.isnan(actual), warmup)
    return float(np.max(np.abs(actual[~warmup] - expected[~warmup])))


def _sign_mismatches(
    close: FloatArray,
    actual_sma: dict[int, FloatArray],
    reference_sma: dict[int, FloatArray],
    actual_atr: FloatArray,
    reference_atr: FloatArray,
) -> tuple[int, int, int]:
    trend = (close - actual_sma[200] > 0) != (close - reference_sma[200] > 0)
    defined = ~np.isnan(reference_sma[10]) & ~np.isnan(reference_sma[21])
    cross = (actual_sma[10] - actual_sma[21] > 0) != (
        reference_sma[10] - reference_sma[21] > 0
    )
    volatility = (actual_atr > 0) != (reference_atr > 0)
    return (
        int(np.count_nonzero(trend)),
        int(np.count_nonzero(cross & defined)),
        int(np.count_nonzero(volatility)),
    )


@pytest.mark.parametrize("slice_index", range(_SLICE_COUNT))
def test_indicator_parity(
    slice_index: int,
    candles: tuple[FloatArray, FloatArray, FloatArray],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Match warm-up, values, and strategy conditions on one independent slice."""
    highs, lows, closes = candles
    size = len(closes) // _SLICE_COUNT
    stop = len(closes) if slice_index == _SLICE_COUNT - 1 else (slice_index + 1) * size
    window = slice(slice_index * size, stop)
    high, low, close = highs[window], lows[window], closes[window]
    actual_sma = {n: sma(close, n) for n in _SMA_PERIODS}
    reference_sma = {
        n: np.array(_reference_sma(close.tolist(), n), dtype=np.float64)
        for n in _SMA_PERIODS
    }
    differences = {
        n: _max_difference(actual_sma[n], reference_sma[n]) for n in _SMA_PERIODS
    }
    actual_atr = atr(high, low, close, _ATR_PERIOD, seed="first_bar_range")
    reference_atr = np.array(
        _reference_atr(high.tolist(), low.tolist(), close.tolist(), _ATR_PERIOD)
    )
    np.testing.assert_array_equal(reference_atr[: _ATR_PERIOD - 1], 0)
    expected_atr = reference_atr.copy()
    expected_atr[: _ATR_PERIOD - 1] = np.nan
    atr_difference = _max_difference(actual_atr, expected_atr)
    mismatches = _sign_mismatches(
        close, actual_sma, reference_sma, actual_atr, reference_atr
    )
    with capsys.disabled():
        print(
            f"slice {slice_index + 1:02d}: "
            f"sma10={differences[10]:.12g} sma21={differences[21]:.12g} "
            f"sma200={differences[200]:.12g} atr14={atr_difference:.12g} "
            f"sign mismatches (trend, cross, ATR)={mismatches}"
        )
    assert max(*differences.values(), atr_difference) <= _TOLERANCE
    assert mismatches == (0, 0, 0)


@pytest.fixture(scope="module")
def candles() -> tuple[FloatArray, FloatArray, FloatArray]:
    """Read the verified local dataset once; missing configuration fails setup."""
    dataset = load_registered("XAU_1h_data.csv")
    return dataset.high, dataset.low, dataset.close
