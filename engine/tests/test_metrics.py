"""Check parity and R metrics against independently calculated values."""

from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from math import inf, isfinite, isnan, nan, nextafter, sqrt, ulp
from sys import float_info

import numpy as np
import pytest
from engine.metrics import (
    MetricsConfig,
    PassMetrics,
    StatsConfig,
    _sqrt_round,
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


def _decimal_sqrt(value: Fraction) -> float:
    with localcontext() as context:
        context.prec = 120
        return float((Decimal(value.numerator) / Decimal(value.denominator)).sqrt())


@pytest.mark.parametrize("root", [Fraction(0), Fraction(9, 8), Fraction(2**300)])
def test_sqrt_round_returns_exact_representable_roots(root: Fraction) -> None:
    assert _sqrt_round(root**2) == float(root)


@pytest.mark.parametrize(
    "radicand",
    [
        Fraction(2),
        Fraction(1, 3),
        Fraction(123456789, 987654321),
        Fraction(3, 2**2150),
        Fraction(float_info.max) ** 2 - 1,
    ],
    ids=["two", "one-third", "ratio", "subnormal-root", "near-max-root"],
)
def test_sqrt_round_matches_high_precision_decimal(radicand: Fraction) -> None:
    assert _sqrt_round(radicand) == _decimal_sqrt(radicand)


def test_sqrt_round_distinguishes_midpoint_from_just_above() -> None:
    midpoint = Fraction(1) + Fraction(1, 2**53)
    assert _sqrt_round(midpoint**2) == 1.0
    assert _sqrt_round(midpoint**2 + Fraction(1, 2**200)) == nextafter(1.0, inf)


def test_sqrt_round_distinguishes_subnormal_midpoint_from_just_above() -> None:
    midpoint_squared = Fraction(1, 2**2150)
    assert _sqrt_round(midpoint_squared) == 0.0
    assert _sqrt_round(midpoint_squared + Fraction(1, 2**2350)) == ulp(0.0)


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


def test_trade_stats_required_trades_uses_unrounded_variance() -> None:
    # For R = 0, s, the ratio 4 * (s²/2) / (s/2)² is exactly 8 for any s > 0.
    # Here s²/2 rounded to binary64 is above its exact value.
    trades = [_trade(0.0, 0.0), _trade(0.1, 0.1)]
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


def test_trade_stats_expectancy_rounds_once_after_exact_sum() -> None:
    large_r = float(2**53)
    trades = [_trade(10.0, large_r), _trade(1.0, 1.0), _trade(1.0, 1.0)]
    expected = float(Fraction(2**53 + 2, 3))
    stats = trade_stats(trades, StatsConfig.default())
    assert stats.expectancy_r == stats.avg_win_r == expected


@pytest.mark.parametrize("scale", [1e-200, 1e155])
def test_trade_stats_sd_and_t_stat_at_extreme_scales(scale: float) -> None:
    trades = [_trade(1.0, scale), _trade(1.0, 2 * scale)]
    stats = trade_stats(trades, StatsConfig.default())
    assert stats.sd_r == _decimal_sqrt(Fraction(scale) ** 2 / 2)
    assert isfinite(stats.t_stat) and stats.t_stat == 3.0


def test_trade_stats_uses_positive_variance_when_sd_rounds_to_zero() -> None:
    trades = [_trade(1.0, ulp(0.0))] + [_trade(0.0, 0.0)] * 4
    stats = trade_stats(trades, StatsConfig.default())
    assert stats.expectancy_r == stats.sd_r == 0.0
    assert stats.t_stat == 1.0
    assert stats.required_trades == 20


def test_trade_stats_rejects_sd_outside_float_range() -> None:
    trades = [_trade(1.0, float_info.max), _trade(-1.0, -float_info.max)]
    with pytest.raises(ValueError, match="sd_r"):
        trade_stats(trades, StatsConfig.default())


def test_trade_stats_pooled_pf_rounds_once_after_exact_sum() -> None:
    pnls = [float(2**53), 1.0, 1.0, -1.0]
    trades = [_trade(pnl, 0.0) for pnl in pnls]
    assert trade_stats(trades, StatsConfig.default()).pooled_pf == float(2**53 + 2)


@pytest.mark.parametrize(
    "pnls",
    [(float_info.max, -1e-300), (float_info.max, 1.0, -1.0)],
    ids=["huge-win-tiny-loss", "above-max-by-one"],
)
def test_trade_stats_rejects_pooled_pf_outside_float_range(
    pnls: tuple[float, ...],
) -> None:
    trades = [_trade(pnl, 0.0) for pnl in pnls]
    with pytest.raises(ValueError, match="pooled_pf"):
        trade_stats(trades, StatsConfig.default())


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


def test_excursion_r_rounds_once_after_exact_distance_and_division() -> None:
    trade = replace(
        _trade(3.0, 1.0),
        entry_price=1.0,
        initial_stop=3 * 2.0**-55,
        mfe_price=1.0,
        mae_price=1.0,
    )
    assert excursion_r(trade) == (1.0, 1.0)


def test_excursion_r_allows_exact_distance_above_float_range() -> None:
    maximum = float_info.max
    trade = replace(
        _trade(3.0, 1.0),
        entry_price=maximum,
        initial_stop=-maximum,
        mfe_price=maximum,
        mae_price=maximum,
    )
    assert excursion_r(trade) == (0.5, 0.5)


def test_excursion_r_rejects_zero_distance() -> None:
    trade = replace(_trade(3.0, 1.0), initial_stop=100.0)
    with pytest.raises(ValueError, match="distance"):
        excursion_r(trade)


@pytest.mark.parametrize(
    ("prices", "field"),
    [
        ((inf, 90.0, 15.0, 5.0), "entry_price"),
        ((100.0, nan, 15.0, 5.0), "initial_stop"),
        ((100.0, 90.0, inf, 5.0), "mfe_price"),
        ((100.0, 90.0, 15.0, nan), "mae_price"),
    ],
)
def test_excursion_r_rejects_nonfinite_prices(
    prices: tuple[float, float, float, float], field: str
) -> None:
    entry_price, initial_stop, mfe_price, mae_price = prices
    trade = replace(
        _trade(3.0, 1.0),
        entry_price=entry_price,
        initial_stop=initial_stop,
        mfe_price=mfe_price,
        mae_price=mae_price,
    )
    with pytest.raises(ValueError, match=field):
        excursion_r(trade)


@pytest.mark.parametrize(
    ("mfe", "mae", "field"), [(1.0, 0.0, "mfe_r"), (0.0, 1.0, "mae_r")]
)
def test_excursion_r_rejects_out_of_range_ratio(
    mfe: float, mae: float, field: str
) -> None:
    trade = replace(
        _trade(3.0, 1.0),
        entry_price=0.0,
        initial_stop=ulp(0.0),
        mfe_price=mfe,
        mae_price=mae,
    )
    with pytest.raises(ValueError, match=field):
        excursion_r(trade)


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
