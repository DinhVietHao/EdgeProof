"""Compare indicators against exact rational reference values."""

from collections.abc import Callable
from fractions import Fraction

import numpy as np
import pytest
from engine.indicators import FloatArray, atr, ema, rsi, sma, true_range, wma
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
    assert np.isnan(atr(highs[:n], lows[:n], closes[:n], seed="first_bar_range")).all()


def test_sma_hand_values() -> None:
    np.testing.assert_array_equal(sma([1, 2, 3, 4], 2), [np.nan, 1.5, 2.5, 3.5])


@pytest.mark.parametrize(
    ("prices", "score"),
    [([2, 2, 2], 50), ([1, 2, 3], 100), ([3, 2, 1], 0)],
    ids=["flat", "rising", "falling"],
)
def test_rsi_hand_values(prices: list[int], score: int) -> None:
    np.testing.assert_array_equal(rsi(prices, 2), [np.nan, np.nan, score])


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
def test_price_indicator_rejects_interior_nan_or_zero_period(
    indicator: Indicator,
) -> None:
    with pytest.raises(ValueError, match="NaN"):
        indicator([1, np.nan, 2], 2)
    with pytest.raises(ValueError, match="period"):
        indicator([1, 2], 0)


def test_range_indicators_reject_any_nan_and_atr_rejects_zero_period() -> None:
    with pytest.raises(ValueError, match="NaN"):
        true_range([np.nan], [1], [1])
    with pytest.raises(ValueError, match="NaN"):
        atr([1], [1], [np.nan])
    with pytest.raises(ValueError, match="period"):
        atr([1], [1], [1], 0)
