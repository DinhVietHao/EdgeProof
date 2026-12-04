"""Check parity metric thresholds and arithmetic order on exact inputs."""

from math import inf, nan

import numpy as np
import pytest
from engine.metrics import (
    MetricsConfig,
    PassMetrics,
    max_drawdown_pct,
    mean_pf,
    profit_factor,
    worst_max_dd,
)
from engine.sim import OrderIntent, SimConfig, TradeRecord
from engine.sim.simulator import SimResult


def test_pf_band_edges_are_excluded_but_counted_as_closed_trades() -> None:
    intent = OrderIntent(0, "long", "market", None, 90.0, 110.0, 120.0, 0.01)
    trades = tuple(
        TradeRecord(intent, 0, 100.0, 1.0, 90.0, (), 0.0, pnl, 1000.0, pnl / 1000)
        for pnl in (0.01, -0.01, 8.0, -2.0)
    )
    result = SimResult(
        trades=trades,
        open_at_end=(),
        balance=np.array([nan, 1006.0, nan]),
        final_balance=1006.0,
        stopped_at_bar=2,
        expired_orders=0,
        ignored_intents=0,
        skipped_by_max_open=0,
        cost_free=False,
        config=SimConfig.parity(),
    )

    assert PassMetrics.from_result(result, MetricsConfig.parity()) == PassMetrics(
        trades=4, pf=4.0, max_dd=0.0, final_balance=1006.0, stopped_at_bar=2
    )


@pytest.mark.parametrize(("pnls", "expected"), [([2.0], inf), ([0.01, -0.01], 0.0)])
def test_pf_without_losses(pnls: list[float], expected: float) -> None:
    assert profit_factor(pnls, band=0.01) == expected


def test_profit_factor_preserves_left_to_right_addition() -> None:
    first_profit = float(2**53)
    # At this magnitude each 1.0 rounds away on its own, but sum() recovers both.
    assert profit_factor([first_profit, 1.0, 1.0, -1.0], band=0.01) == first_profit


def test_mean_pf_counts_infinity_as_zero_when_enabled() -> None:
    assert mean_pf([1.5, inf, 3.0], infinite_as_zero=True) == 1.5
    assert mean_pf([1.5, inf, 3.0], infinite_as_zero=False) == inf


def test_mean_pf_preserves_left_to_right_addition() -> None:
    first_pf = float(2**53)
    assert mean_pf([first_pf, 1.0, 1.0], infinite_as_zero=True) == first_pf / 3


def test_max_drawdown_skips_unsimulated_bars_and_seeds_the_peak() -> None:
    assert max_drawdown_pct([nan, 900.0, 1100.0, 1045.0, nan], 1000.0) == 10.0
    assert max_drawdown_pct([nan, 1200.0, 900.0, nan], 1000.0) == 25.0
    assert max_drawdown_pct([nan, nan], 1000.0) == 0.0
    assert worst_max_dd([10.0, 25.0, 0.0]) == 25.0


@pytest.mark.parametrize("balance", [[nan, -inf], [1000.0, inf], [990.0, -inf]])
def test_max_drawdown_rejects_infinite_balances(balance: list[float]) -> None:
    with pytest.raises(ValueError, match="Infinite balance at bar index 1"):
        max_drawdown_pct(balance, 1000.0)


@pytest.mark.parametrize("start_balance", [0.0, -1.0, nan, inf])
def test_max_drawdown_rejects_invalid_start_balance(start_balance: float) -> None:
    with pytest.raises(ValueError, match="start_balance must be finite and positive"):
        max_drawdown_pct([1000.0], start_balance)
