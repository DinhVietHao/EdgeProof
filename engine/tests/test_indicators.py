"""Compare indicators against exact rational reference values."""

from collections.abc import Callable
from fractions import Fraction
from math import fsum

import numpy as np
import pytest
from engine.indicators import AtrSeed, FloatArray, atr, ema, rsi, sma, true_range, wma
from numpy.typing import ArrayLike

# Synthetic OHLCV includes flat closes, reversals, and gaps beyond the prior range.
BARS = (
    (10, 12, 9, 11, 100),
    (11, 13, 10, 12, 110),
    (14, 16, 14, 15, 120),
    (15, 17, 14, 16, 125),
    (16, 16, 15, 16, 90),
    (15, 16, 12, 13, 140),
    (13, 15, 11, 12, 160),
    (12, 14, 10, 14, 145),
    (14, 16, 13, 15, 130),
    (15, 19, 14, 18, 190),
    (18, 20, 17, 19, 170),
    (19, 21, 18, 18, 100),
    (16, 17, 14, 15, 180),
    (15, 16, 13, 15, 100),
    (15, 16, 14, 16, 105),
    (16, 19, 15, 18, 140),
    (18, 19, 17, 17, 100),
    (17, 18, 16, 16, 120),
    (15, 16, 14, 15, 100),
    (15, 20, 14, 19, 190),
    (19, 21, 18, 19, 130),
    (19, 21, 17, 18, 110),
    (18, 19, 17, 17, 140),
    (17, 18, 12, 13, 170),
    (13, 15, 12, 14, 185),
    (14, 16, 13, 16, 150),
    (17, 19, 16, 18, 130),
    (18, 19, 16, 16, 115),
    (16, 18, 15, 17, 110),
    (17, 19, 16, 18, 120),
)

type Rational = list[Fraction]
type Indicator = Callable[[ArrayLike, int], FloatArray]


def _mean(values: Rational) -> Fraction:
    return sum(values, Fraction(0)) / len(values)


def _smooth(values: Rational, n: int, alpha: Fraction) -> Rational:
    averages = [_mean(values[:n])]
    for value in values[n:]:
        averages.append(averages[-1] + alpha * (value - averages[-1]))
    return averages


def _compare(actual: FloatArray, expected: Rational, warmup: int = 0) -> None:
    target = np.array([np.nan] * warmup + [float(value) for value in expected])
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(target))
    np.testing.assert_allclose(actual, target, rtol=1e-12, atol=0)


@pytest.mark.parametrize("n", [1, 5, 14])
def test_price_indicators_match_fraction_reference(n: int) -> None:
    close = [Fraction(bar[3]) for bar in BARS]
    prices = [float(price) for price in close]
    windows = [close[start : start + n] for start in range(len(close) - n + 1)]
    weights = list(range(1, n + 1))
    weighted = [
        sum(
            (value * weight for value, weight in zip(window, weights, strict=True)),
            Fraction(0),
        )
        / sum(weights)
        for window in windows
    ]
    changes = [right - left for left, right in zip(close, close[1:])]
    gains = _smooth([max(change, Fraction(0)) for change in changes], n, Fraction(1, n))
    losses = _smooth(
        [max(-change, Fraction(0)) for change in changes], n, Fraction(1, n)
    )
    scores = [_rsi_score(gain, loss) for gain, loss in zip(gains, losses, strict=True)]
    _compare(sma(prices, n), [_mean(window) for window in windows], n - 1)
    _compare(wma(prices, n), weighted, n - 1)
    _compare(ema(prices, n), _smooth(close, n, Fraction(2, n + 1)), n - 1)
    _compare(rsi(prices, n), scores, n)


def _rsi_score(gain: Fraction, loss: Fraction) -> Fraction:
    total = gain + loss
    return 100 * gain / total if total else Fraction(50)


def test_true_range_and_both_atr_seeds_match_fraction_reference() -> None:
    n = 14
    _, highs, lows, closes, _ = zip(*BARS, strict=True)
    prior_closes = (closes[0], *closes[:-1])
    ranges = [
        Fraction(max(high, previous) - min(low, previous))
        for high, low, previous in zip(highs, lows, prior_closes, strict=True)
    ]
    _compare(true_range(highs, lows, closes), ranges)
    _compare(atr(highs, lows, closes), _smooth(ranges[1:], n, Fraction(1, n)), n)
    _compare(
        atr(highs, lows, closes, seed="first_bar_range"),
        _smooth(ranges, n, Fraction(1, n)),
        n - 1,
    )


@pytest.mark.parametrize("seed", ["talib", "first_bar_range"])
@pytest.mark.parametrize("bar_count", [1, 2])
def test_atr_is_all_nan_with_at_most_n_bars(seed: AtrSeed, bar_count: int) -> None:
    _, highs, lows, closes, _ = zip(*BARS[:bar_count], strict=True)
    np.testing.assert_array_equal(
        atr(highs, lows, closes, 2, seed=seed), [np.nan] * bar_count
    )


def test_atr_seed_boundaries_with_n_plus_one_bars() -> None:
    # True ranges are 3, 3, 4; the two seeds use different pairs.
    highs, lows, closes = [12, 13, 16], [9, 10, 14], [11, 12, 15]
    np.testing.assert_array_equal(
        atr(highs, lows, closes, 2, seed="talib"), [np.nan, np.nan, 3.5]
    )
    np.testing.assert_array_equal(
        atr(highs, lows, closes, 2, seed="first_bar_range"), [np.nan, 3.0, 3.5]
    )


@pytest.mark.parametrize(
    ("seed", "first_seed_bar"), [("talib", 1), ("first_bar_range", 0)]
)
def test_atr_wilder_seed_sums_left_to_right(seed: AtrSeed, first_seed_bar: int) -> None:
    seed_ranges = [1e16] + [1.0] * 14
    n = len(seed_ranges)
    highs = [0.0] * first_seed_bar + seed_ranges
    highs = highs + [1.0] * (n + 1 - len(highs))
    zeros = [0.0] * len(highs)
    total = 0.0
    for value in seed_ranges:
        total = total + value

    actual = atr(highs, zeros, zeros, n, seed=seed)

    assert actual[first_seed_bar + n - 1] == total / n


def test_sma_hand_values() -> None:
    np.testing.assert_array_equal(sma([1, 2, 3, 4], 2), [np.nan, 1.5, 2.5, 3.5])


def test_sma_sums_each_window_oldest_to_newest() -> None:
    prices = [1e16, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1e16, 3.0]
    n = 9
    actual = sma(prices, n)

    assert np.isnan(actual[: n - 1]).all()
    for end in range(n, len(prices) + 1):
        window = prices[end - n : end]
        total = 0.0
        for value in window:
            total += value

        # The first window distinguishes the reference fold from other reductions.
        if end == n:
            assert total != np.sum(window)
            assert total / n != np.mean(window)
            assert total != fsum(window)
            assert total != sum(window)
        assert actual[end - 1] == total / n


@pytest.mark.parametrize(
    ("prices", "score"),
    [([2, 2, 2], 50), ([1, 2, 3], 100), ([3, 2, 1], 0)],
    ids=["flat", "rising", "falling"],
)
def test_rsi_hand_values(prices: list[int], score: int) -> None:
    np.testing.assert_array_equal(rsi(prices[:2], 2), [np.nan, np.nan])
    np.testing.assert_array_equal(rsi(prices, 2), [np.nan, np.nan, score])


@pytest.mark.parametrize("indicator", [sma, ema, wma, rsi])
def test_price_indicator_is_all_nan_with_fewer_than_n_prices(
    indicator: Indicator,
) -> None:
    np.testing.assert_array_equal(indicator([1, 2], 3), [np.nan, np.nan])


@pytest.mark.parametrize("indicator", [sma, ema, wma, rsi])
def test_price_indicator_warmup_starts_at_first_valid_value(
    indicator: Indicator,
) -> None:
    prices = [1, 2, 3, 4]
    np.testing.assert_array_equal(
        indicator([np.nan, *prices], 2), [np.nan, *indicator(prices, 2)]
    )
    np.testing.assert_array_equal(indicator([np.nan], 2), [np.nan])
    assert indicator([], 2).size == 0


@pytest.mark.parametrize("indicator", [sma, ema, wma, rsi])
def test_price_indicator_rejects_nan_after_first_valid_price(
    indicator: Indicator,
) -> None:
    with pytest.raises(ValueError, match="NaN after the first valid value"):
        indicator([np.nan, 1, np.nan, 2], 2)


@pytest.mark.parametrize("indicator", [sma, ema, wma, rsi])
@pytest.mark.parametrize("n", [0, -1])
def test_price_indicator_rejects_nonpositive_period(
    indicator: Indicator, n: int
) -> None:
    with pytest.raises(ValueError, match="period"):
        indicator([1, 2], n)


@pytest.mark.parametrize("indicator", [true_range, atr])
@pytest.mark.parametrize(
    ("high", "low", "close"),
    [([np.nan], [1], [1]), ([1], [np.nan], [1]), ([1], [1], [np.nan])],
    ids=["high", "low", "close"],
)
def test_range_indicator_rejects_nan_in_any_input(
    indicator: Callable[[ArrayLike, ArrayLike, ArrayLike], FloatArray],
    high: ArrayLike,
    low: ArrayLike,
    close: ArrayLike,
) -> None:
    with pytest.raises(ValueError, match="NaN"):
        indicator(high, low, close)


@pytest.mark.parametrize("n", [0, -1])
def test_atr_rejects_nonpositive_period(n: int) -> None:
    with pytest.raises(ValueError, match="period"):
        atr([1], [1], [1], n)
