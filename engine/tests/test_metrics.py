"""Check parity and R metrics against independently calculated values."""

from math import inf, isnan, nan, sqrt

import numpy as np
import pytest
from engine.metrics import (
    MetricsConfig,
    PassMetrics,
    StatsConfig,
    excursion_r,
    max_drawdown_pct,
    mean_pf,
    profit_factor,
    trade_stats,
    worst_max_dd,
)
from engine.sim import OrderIntent, SimConfig, TradeRecord
from engine.sim.simulator import SimResult


def _trade(pnl: float, r_multiple: float) -> TradeRecord:
    intent = OrderIntent(0, "long", "market", None, 90.0, 110.0, 120.0, 0.01)
    return TradeRecord(
        intent, 0, 100.0, 1.0, 90.0, (), 0.0, pnl, 1000.0, r_multiple, 15.0, 5.0
    )


def test_pass_metrics_use_paired_curves_and_keep_parity_pf_band() -> None:
    trades = tuple(_trade(pnl, pnl / 1000) for pnl in (0.01, -0.01, 8.0, -2.0))
    result = SimResult(
        trades=trades,
        open_at_end=(),
        balance=np.array([nan, 1006.0, nan]),
        equity=np.array([nan, 900.0, nan]),
        final_balance=1006.0,
        stopped_at_bar=2,
        expired_orders=0,
        ignored_intents=0,
        skipped_by_max_open=0,
        cost_free=False,
        config=SimConfig.parity(),
    )

    assert PassMetrics.from_result(result, MetricsConfig.parity()) == PassMetrics(
        trades=4,
        pf=4.0,
        max_dd=0.0,
        final_balance=1006.0,
        stopped_at_bar=2,
        equity_max_dd=10.0,
    )


def test_trade_stats_mixed_sample_uses_sample_sd() -> None:
    trades = [_trade(0.03, 3.0), _trade(0.02, 2.0), _trade(-0.01, -1.0), _trade(0, 0)]
    stats = trade_stats(trades, StatsConfig.default())
    assert (stats.n, stats.wins, stats.losses) == (4, 2, 1)
    assert stats.win_rate == 0.5
    assert stats.avg_win_r == 2.5
    assert stats.avg_loss_r == -1.0
    assert stats.expectancy_r == 1.0
    assert stats.breakeven_win_rate == pytest.approx(2 / 7)
    assert stats.sd_r == pytest.approx(sqrt(10 / 3))
    assert stats.t_stat == pytest.approx(sqrt(6 / 5))
    assert stats.pooled_pf == pytest.approx(5.0)
    assert not stats.no_losing_trades


def test_trade_stats_required_trades_is_exactly_eight() -> None:
    # R = 0, 2 gives a mean of 1 and sample variance of 2.
    trades = [_trade(0.0, 0.0), _trade(2.0, 2.0)]
    assert trade_stats(trades, StatsConfig.default()).required_trades == 8


def test_trade_stats_required_trades_is_exactly_one() -> None:
    # R = 1, 2, 3 gives a mean of 2 and sample variance of 1.
    trades = [_trade(r, r) for r in (1.0, 2.0, 3.0)]
    assert trade_stats(trades, StatsConfig.default()).required_trades == 1


def test_trade_stats_rounds_required_trades_up() -> None:
    # R = 2, 1, 0, -1 gives a mean of 1/2 and sample variance 5/3.
    trades = [_trade(r, r) for r in (2.0, 1.0, 0.0, -1.0)]
    assert trade_stats(trades, StatsConfig.default()).required_trades == 27


def test_trade_stats_required_trades_can_exceed_float_range() -> None:
    trades = [_trade(r, r) for r in (1e150, -1e150, 3e-200)]
    required = trade_stats(trades, StatsConfig.default()).required_trades
    assert required is not None and required > 10**700


def test_trade_stats_expectancy_adds_r_left_to_right() -> None:
    large_r = float(2**53)
    trades = [_trade(10.0, large_r), _trade(1.0, 1.0), _trade(1.0, 1.0)]
    # Each 1.0 rounds away in a left fold. Python's sum() recovers both.
    assert trade_stats(trades, StatsConfig.default()).expectancy_r == large_r / 3


def test_trade_stats_empty_sample_has_undefined_rates() -> None:
    stats = trade_stats([], StatsConfig.default())
    assert (stats.n, stats.wins, stats.losses) == (0, 0, 0)
    assert isnan(stats.win_rate)
    assert isnan(stats.avg_win_r)
    assert isnan(stats.avg_loss_r)
    assert isnan(stats.expectancy_r)
    assert isnan(stats.breakeven_win_rate)
    assert isnan(stats.sd_r)
    assert isnan(stats.t_stat)
    assert stats.required_trades is None
    assert isnan(stats.pooled_pf)
    assert not stats.no_losing_trades
    assert not stats.adequate


def test_trade_stats_single_win_has_infinite_pf_and_undefined_sd() -> None:
    stats = trade_stats([_trade(10, 2)], StatsConfig(1, 0.0))
    assert (stats.n, stats.wins, stats.losses) == (1, 1, 0)
    assert stats.win_rate == 1.0
    assert stats.avg_win_r == stats.expectancy_r == 2.0
    assert isnan(stats.avg_loss_r)
    assert isnan(stats.breakeven_win_rate)
    assert isnan(stats.sd_r)
    assert isnan(stats.t_stat)
    assert stats.required_trades is None
    assert stats.pooled_pf == inf
    assert stats.no_losing_trades
    assert not stats.adequate


def test_trade_stats_identical_wins_have_zero_sd_and_no_required_trades() -> None:
    stats = trade_stats([_trade(10, 1), _trade(20, 1)], StatsConfig.default())
    assert stats.sd_r == 0.0
    assert stats.expectancy_r == 1.0
    assert isnan(stats.t_stat)
    assert stats.required_trades is None


def test_trade_stats_no_wins_has_zero_pf_when_there_is_a_loss() -> None:
    stats = trade_stats([_trade(-20, -2), _trade(0, 0)], StatsConfig.default())
    assert (stats.n, stats.wins, stats.losses) == (2, 0, 1)
    assert stats.win_rate == stats.pooled_pf == 0.0
    assert stats.avg_loss_r == -2.0
    assert stats.expectancy_r == -1.0
    assert stats.t_stat == pytest.approx(-1.0)
    assert isnan(stats.avg_win_r)
    assert isnan(stats.breakeven_win_rate)
    assert stats.required_trades is None
    assert not stats.no_losing_trades


def test_trade_stats_all_zero_pnl_has_undefined_pf_without_flag() -> None:
    stats = trade_stats([_trade(0, 0), _trade(0, 0)], StatsConfig.default())
    assert (stats.n, stats.wins, stats.losses) == (2, 0, 0)
    assert stats.win_rate == stats.expectancy_r == stats.sd_r == 0.0
    assert isnan(stats.pooled_pf)
    assert not stats.no_losing_trades


@pytest.mark.parametrize(("pnl", "r"), [(nan, 1), (inf, 1), (1, -inf), (1, nan)])
def test_trade_stats_rejects_nonfinite_inputs(pnl: float, r: float) -> None:
    with pytest.raises(ValueError, match="index 1: r_multiple=.+, net_pnl="):
        trade_stats([_trade(1, 1), _trade(pnl, r)], StatsConfig.default())


def test_trade_stats_adequacy_requires_both_thresholds() -> None:
    config = StatsConfig.default()
    assert config == StatsConfig(min_trades=30, min_t_stat=2.0)
    trades = [_trade(10, 1), _trade(20, 2)] * 15
    assert trade_stats(trades, config).adequate
    assert not trade_stats(trades[:-1], config).adequate
    mixed = [_trade(10, 1), _trade(-10, -1)] * 15
    assert not trade_stats(mixed, config).adequate
    assert trade_stats(mixed, StatsConfig(30, 0.0)).adequate


def test_excursion_r_divides_both_prices_by_initial_stop_distance() -> None:
    assert excursion_r(_trade(3.0, 1.0)) == (1.5, 0.5)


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
