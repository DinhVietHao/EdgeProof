"""Summarize realized balances and fully closed positions."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import inf, isfinite, isnan

from engine.sim import SimResult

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
    """Report closed trades, PF, percentage drawdown, balance and stop bar."""

    trades: int
    pf: float
    max_dd: float
    final_balance: float
    stopped_at_bar: int | None

    @classmethod
    def from_result(cls, result: SimResult, config: MetricsConfig) -> PassMetrics:
        """Summarize trades in close order and balances in simulated bar order."""
        return cls(
            trades=len(result.trades),
            pf=profit_factor(
                (trade.net_pnl for trade in result.trades), config.pf_band
            ),
            max_dd=max_drawdown_pct(result.balance, result.config.start_balance),
            final_balance=result.final_balance,
            stopped_at_bar=result.stopped_at_bar,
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
    """Return the largest realized peak-to-trough percentage, skipping NaN bars.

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
