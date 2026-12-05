"""Summarize balances, equity, and fully closed positions."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, inf, isfinite, isnan, isqrt, nan
from sys import float_info

from engine.sim import SimResult, TradeRecord

_PARITY_PF_BAND = 0.01
_MAX_FLOAT = Fraction(float_info.max)
_MAX_FLOAT_SQUARED = _MAX_FLOAT**2
_SQRT_PRECISION_BITS = float_info.mant_dig + 64
_REQUIRED_TRADES_TARGET_T = 2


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


def _sqrt_round(x: Fraction) -> float:
    if not x:
        return float(x)
    numerator, denominator = x.as_integer_ratio()
    exponent = (numerator.bit_length() - denominator.bit_length()) // 2
    shift = _SQRT_PRECISION_BITS - exponent
    numerator <<= 2 * max(shift, 0)
    denominator <<= 2 * max(-shift, 0)
    root = isqrt(numerator // denominator)
    # Binary64 rounding midpoints align with the scaled grid. The sticky bit
    # distinguishes an exact midpoint from a root just above it, even subnormal.
    sticky = root * root * denominator != numerator
    root = (root << 1) | sticky
    shift += 1
    return float(Fraction(root << max(-shift, 0), 1 << max(shift, 0)))


def _round_float(
    value: Fraction | None, field: str, *, square_root: bool = False
) -> float:
    if value is None:
        return nan
    limit = _MAX_FLOAT_SQUARED if square_root else _MAX_FLOAT
    if abs(value) > limit:
        raise ValueError(f"{field} exceeds the finite float range")
    return _sqrt_round(value) if square_root else float(value)


def _sample_statistics(
    multiples: Sequence[Fraction], mean_r: Fraction | None
) -> tuple[float, float, int | None]:
    n = len(multiples)
    if n < 2 or mean_r is None:
        return nan, nan, None
    squared_deviations = sum(((r - mean_r) ** 2 for r in multiples), start=Fraction())
    variance = squared_deviations / (n - 1)
    sd_r = _round_float(variance, "sd_r", square_root=True)
    if not variance:
        return sd_r, nan, None

    mean_squared = mean_r**2
    t_magnitude = _round_float(n * mean_squared / variance, "t_stat", square_root=True)
    t_stat = -t_magnitude if mean_r < 0 else t_magnitude
    # D-074 uses a target t-statistic of 2 for the sample size estimate.
    required_trades = (
        ceil(_REQUIRED_TRADES_TARGET_T**2 * variance / mean_squared)
        if mean_r > 0
        else None
    )
    return sd_r, t_stat, required_trades


def _breakeven_win_rate(
    avg_win_r: Fraction | None, avg_loss_r: Fraction | None
) -> float:
    if avg_win_r is None or avg_loss_r is None:
        return nan
    loss_magnitude = abs(avg_loss_r)
    denominator = avg_win_r + loss_magnitude
    ratio = loss_magnitude / denominator if denominator else None
    return _round_float(ratio, "breakeven_win_rate")


def _pooled_profit_factor(profit: Fraction, loss: Fraction) -> float:
    if loss:
        return _round_float(profit / loss, "pooled_pf")
    return inf if profit else nan


def trade_stats(trades: Sequence[TradeRecord], config: StatsConfig) -> TradeStats:
    """Summarize trades in close order using R and account-unit net P&L.

    Undefined float statistics are NaN and undefined required trades are None.
    TradeRecord.r_multiple is the simulator's float value. Aggregates use it
    directly, with one rounding per reported float. Raise ValueError for
    nonfinite R or net P&L, or for an out-of-range statistic.
    """
    n = len(trades)
    wins = losses = 0
    multiples = []
    winning_r = losing_r = profit = loss = Fraction()
    for index, trade in enumerate(trades):
        r_multiple, net_pnl = trade.r_multiple, trade.net_pnl
        if not isfinite(r_multiple) or not isfinite(net_pnl):
            raise ValueError(
                f"Nonfinite trade at index {index}: {r_multiple=}, {net_pnl=}"
            )
        exact_r, pnl = Fraction(r_multiple), Fraction(net_pnl)
        multiples.append(exact_r)
        if pnl > 0:
            wins += 1
            winning_r += exact_r
            profit += pnl
        elif pnl < 0:
            losses += 1
            losing_r += exact_r
            loss -= pnl

    win_rate = Fraction(wins, n) if n else None
    expectancy_r = sum(multiples, start=Fraction()) / n if n else None
    avg_win_r = winning_r / wins if wins else None
    avg_loss_r = losing_r / losses if losses else None
    sd_r, t_stat, required_trades = _sample_statistics(multiples, expectancy_r)
    return TradeStats(
        n=n,
        wins=wins,
        losses=losses,
        win_rate=_round_float(win_rate, "win_rate"),
        avg_win_r=_round_float(avg_win_r, "avg_win_r"),
        avg_loss_r=_round_float(avg_loss_r, "avg_loss_r"),
        expectancy_r=_round_float(expectancy_r, "expectancy_r"),
        breakeven_win_rate=_breakeven_win_rate(avg_win_r, avg_loss_r),
        sd_r=sd_r,
        t_stat=t_stat,
        required_trades=required_trades,
        pooled_pf=_pooled_profit_factor(profit, loss),
        no_losing_trades=wins > 0 and losses == 0,
        adequate=n >= config.min_trades and t_stat >= config.min_t_stat,
    )


def excursion_r(trade: TradeRecord) -> tuple[float, float]:
    """Return favorable and adverse price excursions in units of initial risk.

    TradeRecord.r_multiple is the simulator's own float value and is not
    recomputed here. Raise ValueError for nonfinite prices, a zero distance
    between entry and initial stop, or an out-of-range ratio.
    """
    for field, price in (
        ("entry_price", trade.entry_price),
        ("initial_stop", trade.initial_stop),
        ("mfe_price", trade.mfe_price),
        ("mae_price", trade.mae_price),
    ):
        if not isfinite(price):
            raise ValueError(f"{field} must be finite, got {price}")
    distance = abs(Fraction(trade.entry_price) - Fraction(trade.initial_stop))
    if not distance:
        raise ValueError("initial stop distance must be positive")
    return (
        _round_float(Fraction(trade.mfe_price) / distance, "mfe_r"),
        _round_float(Fraction(trade.mae_price) / distance, "mae_r"),
    )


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
