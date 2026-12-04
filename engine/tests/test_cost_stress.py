"""Verify doubled costs and the cost-stress decision on synthetic candles."""

from dataclasses import replace
from math import isnan
from sys import float_info

import numpy as np
import pytest
from engine.cost_stress import cost_stress, stressed_costs
from engine.data import Candles
from engine.indicators import FloatArray
from engine.metrics import StatsConfig, trade_stats
from engine.sim import CostModel, OrderIntent, SimConfig, run

_COSTS = CostModel(0.5, 0.0, 0.0, 0.0, 0.0, None)
_CONFIG = replace(SimConfig.parity(), start_bar=0, max_hold_bars=1, costs=_COSTS)
_WINNING_INTENT = OrderIntent(0, "long", "market", None, 99, 110, 120, 0.02)
_FLAT_INTENT = OrderIntent(2, "long", "market", None, 90, 110, 120, 0.02)


@pytest.fixture
def candles() -> Candles:
    """Make candles for a winning max-hold exit and a flat max-hold exit."""
    close = np.array([100.0, 104.0, 100.0, 100.0, 100.0])
    return Candles(
        np.arange(len(close)).astype("datetime64[m]"),
        close,
        close + 0.25,
        close - 0.25,
        close,
        np.ones(len(close)),
        "unknown",
        None,
        "synthetic",
    )


@pytest.fixture
def volatility(candles: Candles) -> FloatArray:
    """Supply an ATR of one price unit per candle."""
    return np.ones(len(candles.ts))


@pytest.mark.parametrize(
    ("rates", "expected_rates"),
    [((-3.0, 4.0), (-6.0, 4.0)), ((0.0, -7.0), (0.0, -14.0))],
    ids=["long-debit-short-credit", "long-zero-short-debit"],
)
def test_doubles_scalar_costs_and_only_negative_swaps(
    rates: tuple[float, float], expected_rates: tuple[float, float]
) -> None:
    rollover = np.array([True, False, True])
    costs = CostModel(0.5, 0.25, 2.0, *rates, rollover)

    stressed = stressed_costs(costs)

    assert stressed is not costs
    assert stressed == CostModel(1.0, 0.5, 4.0, *expected_rates, rollover)
    assert costs == CostModel(0.5, 0.25, 2.0, *rates, rollover)
    np.testing.assert_array_equal(rollover, [True, False, True])


def test_doubles_per_bar_spread_and_preserves_input() -> None:
    spread = np.array([0.0, 0.25, 1.5], dtype=np.float64)
    costs = replace(_COSTS, spread=spread)

    stressed = stressed_costs(costs)

    assert isinstance(stressed.spread, np.ndarray)
    assert stressed.spread.dtype == np.float64
    assert stressed.spread.shape == spread.shape
    np.testing.assert_array_equal(stressed.spread, [0.0, 0.5, 3.0])
    np.testing.assert_array_equal(costs.spread, [0.0, 0.25, 1.5])
    np.testing.assert_array_equal(spread, [0.0, 0.25, 1.5])


@pytest.mark.parametrize(
    ("costs", "message"),
    [
        (replace(_COSTS, spread=float_info.max), "spread must be finite"),
        (
            replace(_COSTS, spread=np.array([0.5, float_info.max])),
            "spread contains non-finite",
        ),
        (
            replace(_COSTS, commission_per_lot=float_info.max),
            "commission_per_lot must be finite",
        ),
    ],
    ids=["scalar-spread", "array-spread", "commission"],
)
def test_overflow_is_rejected_by_cost_model(costs: CostModel, message: str) -> None:
    with np.errstate(over="raise"), pytest.raises(ValueError, match=message):
        stressed_costs(costs)


def test_rejects_cost_free_config_before_simulating(candles: Candles) -> None:
    config = replace(_CONFIG, costs=replace(_COSTS, spread=0.0))
    # The runner would reject this ATR shape if invoked before the cost check.
    with pytest.raises(ValueError, match="nonzero costs"):
        cost_stress(candles, (), np.empty(0), config)


def test_passes_with_positive_stressed_expectancy_and_no_stop(
    candles: Candles, volatility: FloatArray
) -> None:
    result = cost_stress(candles, (_WINNING_INTENT,), volatility, _CONFIG)

    assert result.stressed.expectancy_r > 0
    assert result.stressed_stopped_at_bar is None
    assert result.passes is True


@pytest.mark.parametrize("spread", [2.0, 2.5], ids=["zero-r", "negative-r"])
def test_fails_with_nonpositive_stressed_expectancy(
    candles: Candles, volatility: FloatArray, spread: float
) -> None:
    config = replace(_CONFIG, costs=replace(_COSTS, spread=spread))
    result = cost_stress(candles, (_WINNING_INTENT,), volatility, config)

    assert result.base.expectancy_r > 0
    assert result.stressed.expectancy_r <= 0
    assert result.stressed_stopped_at_bar is None
    assert result.passes is False


def test_fails_at_balance_stop_even_with_positive_stressed_expectancy(
    candles: Candles, volatility: FloatArray
) -> None:
    config = replace(_CONFIG, costs=replace(_COSTS, spread=1.0))
    # The flat trade's spread takes 60% of balance at x1 and 120% at x2.
    intents = (_WINNING_INTENT, replace(_FLAT_INTENT, risk_fraction=6.0))
    result = cost_stress(candles, intents, volatility, config)

    assert result.stressed.expectancy_r > 0
    assert result.base_stopped_at_bar is None
    assert result.stressed_stopped_at_bar == 4
    assert result.passes is False


def test_no_closed_trades_returns_nan_expectancy_and_fails(
    candles: Candles, volatility: FloatArray
) -> None:
    result = cost_stress(candles, (), volatility, _CONFIG)

    assert result.base.n == result.stressed.n == 0
    assert isnan(result.base.expectancy_r)
    assert isnan(result.stressed.expectancy_r)
    assert result.passes is False


def test_both_stats_match_direct_simulations(
    candles: Candles, volatility: FloatArray
) -> None:
    intents = (_WINNING_INTENT, _FLAT_INTENT)
    result = cost_stress(candles, intents, volatility, _CONFIG)
    base = run(candles, intents, volatility, _CONFIG)
    stressed_config = replace(_CONFIG, costs=stressed_costs(_CONFIG.costs))
    stressed = run(candles, intents, volatility, stressed_config)

    assert result.base == trade_stats(base.trades, StatsConfig.default())
    assert result.stressed == trade_stats(stressed.trades, StatsConfig.default())
    assert result.base_stopped_at_bar == base.stopped_at_bar
    assert result.stressed_stopped_at_bar == stressed.stopped_at_bar
