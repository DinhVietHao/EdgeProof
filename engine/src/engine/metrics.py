"""Summarize balances, equity, and fully closed positions."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, inf, isfinite, isnan, nan, sqrt

from engine.sim import SimResult, TradeRecord

_PARITY_PF_BAND = 0.01


@dataclass(frozen=True, slots=True)
class MetricsConfig:
    """Set the PF exclusion band in account units and the mean's infinity policy."""

    pf_band: float
    infinite_pf_as_zero: bool

    @classmethod
    def parity(cls) -> MetricsConfig:
        """Return the trading-copilot PF and mean PF settings."""
        return cls(pf_band=_PARITY_PF_BAND, infinite_pf_as_zero=True)


@dataclass(frozen=True, slots=True)
class PassMetrics:
    """Report trade count, PF, percentage drawdowns, final balance and stop bar."""

    trades: int
    pf: float
    max_dd: float
    final_balance: float
    stopped_at_bar: int | None
    equity_max_dd: float

    @classmethod
    def from_result(cls, result: SimResult, config: MetricsConfig) -> PassMetrics:
        """Summarize trades in close order and both account curves in bar order."""
        return cls(
            trades=len(result.trades),
            pf=profit_factor(
                (trade.net_pnl for trade in result.trades), config.pf_band
            ),
            max_dd=max_drawdown_pct(result.balance, result.config.start_balance),
            final_balance=result.final_balance,
            stopped_at_bar=result.stopped_at_bar,
            equity_max_dd=max_drawdown_pct(result.equity, result.config.start_balance),
        )


@dataclass(frozen=True, slots=True)
class StatsConfig:
    """Set the minimum closed trade count and t-statistic for adequacy."""

    min_trades: int
    min_t_stat: float

    @classmethod
    def default(cls) -> StatsConfig:
        """Require at least 30 trades and a t-statistic of at least 2."""
        return cls(min_trades=30, min_t_stat=2.0)


@dataclass(frozen=True, slots=True)
class TradeStats:
    """Closed-trade counts, decimal rates, R statistics, pooled PF, and adequacy."""

    n: int
    wins: int
    losses: int
    win_rate: float
    avg_win_r: float
    avg_loss_r: float
    expectancy_r: float
    breakeven_win_rate: float
    sd_r: float
    t_stat: float
    required_trades: int | None
    pooled_pf: float
    no_losing_trades: bool
    adequate: bool


def _sample_sd(trades: Sequence[TradeRecord], mean_r: float) -> float:
    if len(trades) < 2:
        return nan
    squared_deviations = 0.0
    for trade in trades:
        deviation = trade.r_multiple - mean_r
        squared_deviations += deviation * deviation
    return sqrt(squared_deviations / (len(trades) - 1))


def _required_trades(mean_r: float, sd_r: float) -> int | None:
    if not (mean_r > 0 and isfinite(sd_r) and sd_r > 0):
        return None
    # D-074 uses a target t-statistic of 2 for the sample size estimate.
    target_t = 2
    scaled = target_t * (sd_r / mean_r)
    estimate = scaled * scaled
    if 0 < estimate < inf:
        return ceil(estimate)
    # Preserve the integer result when the estimate overflows or underflows.
    return ceil((target_t * Fraction(sd_r) / Fraction(mean_r)) ** 2)


def trade_stats(trades: Sequence[TradeRecord], config: StatsConfig) -> TradeStats:
    """Summarize trades in close order using R and account-unit net P&L.

    Undefined float statistics are NaN and undefined required trades are None.
    Raise ValueError for nonfinite R or net P&L.
    """
    n = len(trades)
    wins = losses = 0
    total_r = winning_r = losing_r = 0.0
    for index, trade in enumerate(trades):
        r_multiple, net_pnl = trade.r_multiple, trade.net_pnl
        if not isfinite(r_multiple) or not isfinite(net_pnl):
            raise ValueError(
                f"Nonfinite trade at index {index}: {r_multiple=}, {net_pnl=}"
            )
        total_r += r_multiple
        if net_pnl > 0:
            wins += 1
            winning_r += r_multiple
        elif net_pnl < 0:
            losses += 1
            losing_r += r_multiple

    win_rate = wins / n if n else nan
    expectancy_r = total_r / n if n else nan
    avg_win_r = winning_r / wins if wins else nan
    avg_loss_r = losing_r / losses if losses else nan
    loss_magnitude = abs(avg_loss_r)
    breakeven_denominator = avg_win_r + loss_magnitude
    breakeven_rate = (
        loss_magnitude / breakeven_denominator if breakeven_denominator else nan
    )
    sd_r = _sample_sd(trades, expectancy_r)
    t_stat = expectancy_r / (sd_r / sqrt(n)) if sd_r > 0 else nan
    pooled_pf = (
        profit_factor((trade.net_pnl for trade in trades), band=0.0)
        if wins or losses
        else nan
    )
    return TradeStats(
        n=n,
        wins=wins,
        losses=losses,
        win_rate=win_rate,
        avg_win_r=avg_win_r,
        avg_loss_r=avg_loss_r,
        expectancy_r=expectancy_r,
        breakeven_win_rate=breakeven_rate,
        sd_r=sd_r,
        t_stat=t_stat,
        required_trades=_required_trades(expectancy_r, sd_r),
        pooled_pf=pooled_pf,
        no_losing_trades=wins > 0 and losses == 0,
        adequate=n >= config.min_trades and t_stat >= config.min_t_stat,
    )


def excursion_r(trade: TradeRecord) -> tuple[float, float]:
    """Return favorable and adverse price excursions in units of initial risk.

    Raise ZeroDivisionError if the initial stop equals the entry price.
    """
    risk_price = abs(trade.entry_price - trade.initial_stop)
    return trade.mfe_price / risk_price, trade.mae_price / risk_price


def profit_factor(net_pnls: Iterable[float], band: float) -> float:
    """Return gross profit over absolute gross loss, excluding [-band, band].

    P&L and band are in account units. With no loss, return infinity when
    profit is positive and zero otherwise.
    """
    profit = loss = 0.0
    # Match the producer's floating-point addition in close order.
    for pnl in net_pnls:
        if pnl > band:
            profit += pnl
        elif pnl < -band:
            loss += abs(pnl)
    if loss > 0:
        return profit / loss
    return inf if profit > 0 else 0.0


def max_drawdown_pct(balance: Iterable[float], start_balance: float) -> float:
    """Return the largest peak-to-trough percentage, skipping NaN bars.

    Balances are in account units. Seed the peak with start_balance.
    Raise ValueError for an infinite bar or a nonfinite or nonpositive start_balance.
    """
    if not isfinite(start_balance) or start_balance <= 0:
        raise ValueError(
            f"start_balance must be finite and positive, got {start_balance}"
        )
    peak = start_balance
    max_dd = 0.0
    for bar_index, bar_balance in enumerate(balance):
        if isnan(bar_balance):
            continue
        if not isfinite(bar_balance):
            raise ValueError(
                f"Infinite balance at bar index {bar_index}: {bar_balance}"
            )
        peak = max(peak, bar_balance)
        drawdown = (peak - bar_balance) / peak * 100
        max_dd = max(max_dd, drawdown)
    return max_dd


def mean_pf(pfs: Sequence[float], infinite_as_zero: bool) -> float:
    """Average unrounded slice PFs in order, optionally treating nonfinite as zero.

    Raise ZeroDivisionError if pfs is empty.
    """
    total = 0.0
    # The producer uses a plain left fold before dividing by the slice count.
    for pf in pfs:
        total += 0.0 if infinite_as_zero and not isfinite(pf) else pf
    return total / len(pfs)


def worst_max_dd(drawdowns: Iterable[float]) -> float:
    """Return the largest slice drawdown percentage, or raise ValueError if empty."""
    return max(drawdowns)
