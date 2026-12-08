"""Select @R12 fills by ET session date and evaluate their sample checks."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from engine.cards._verdict import (
    _STATUS_ORDER,
    CostStressReport,
    SampleRule,
    YearlyStability,
    _exact_sum,
    _qualifying_years,
    _recent_years,
    _sample_rule,
    _session_years,
    _year_result,
)
from engine.clock import session_dates_at
from engine.data import Candles
from engine.sim import CardIntent, TradeRecord

_WINDOW_START = date(2005, 1, 1)
_WINDOW_STOP = date(2026, 1, 1)
_WINDOW_START_DAY = np.datetime64(_WINDOW_START, "D")
_WINDOW_STOP_DAY = np.datetime64(_WINDOW_STOP, "D")
_RECENT_YEARS = range(2023, _WINDOW_STOP.year)

type _YearReturn = tuple[int, float]
type _SampleReason = Literal["insufficient_data"]


@dataclass(frozen=True, slots=True)
class Batch2SampleRule(SampleRule):
    """Report the @R12 ×1 sample in R with a reason when V2 is inconclusive."""

    reason: _SampleReason | None


def _validate_trade_returns(
    candles: Candles,
    hypothesis_id: str,
    cost: str,
    trades: Sequence[TradeRecord[CardIntent]],
) -> None:
    for trade in trades:
        if not isfinite(trade.r_multiple):
            bar = trade.fill_bar
            fill_time = candles.ts[bar] if 0 <= bar < len(candles.ts) else "unavailable"
            raise ValueError(
                f"{hypothesis_id}: {cost} trade with fill bar {bar}, "
                f"fill time {fill_time}, has non-finite net R {trade.r_multiple!r}"
            )


def _window_returns(
    trades: Sequence[TradeRecord[CardIntent]], session_dates: NDArray[np.datetime64]
) -> tuple[_YearReturn, ...]:
    indices = np.array([trade.fill_bar for trade in trades], dtype=np.intp)
    fill_dates = session_dates_at(session_dates, indices)
    fill_years = _session_years(fill_dates)
    return tuple(
        (int(year), trade.r_multiple)
        for trade, day, year in zip(trades, fill_dates, fill_years, strict=True)
        if _WINDOW_START_DAY <= day < _WINDOW_STOP_DAY
        and trade.exits
        and trade.exits[-1].reason in ("sl", "tp")
    )


def _window_sample_rule(returns: Sequence[_YearReturn]) -> Batch2SampleRule:
    rule = _sample_rule([net_r for _, net_r in returns])
    return Batch2SampleRule(
        rule.n,
        rule.m,
        rule.sd,
        rule.required_n,
        rule.status,
        "insufficient_data" if rule.status == "inconclusive" else None,
    )


def _window_yearly_stability(
    returns: Sequence[_YearReturn],
    bar_years: NDArray[np.int64],
    gap_years: frozenset[int],
) -> YearlyStability:
    by_year: dict[int, list[float]] = defaultdict(list)
    for year, net_r in returns:
        by_year[year].append(net_r)

    first, last = int(bar_years[0]), int(bar_years[-1])
    observed_years = range(
        max(first, _WINDOW_START.year), min(last + 1, _WINDOW_STOP.year)
    )
    years = tuple(
        _year_result(
            year,
            by_year.get(year, ()),
            complete=first < year < last,
            gap=year in gap_years,
        )
        for year in observed_years
    )
    qualifying = _qualifying_years(years)
    recent = _recent_years([net_r for year, net_r in returns if year in _RECENT_YEARS])
    status = min(qualifying.status, recent.status, key=_STATUS_ORDER.index)
    return YearlyStability(years, qualifying, recent, status)


def _window_cost_stress(returns: Sequence[_YearReturn]) -> CostStressReport:
    values = [net_r for _, net_r in returns]
    n = len(values)
    return CostStressReport(n, float(_exact_sum(values) / n) if n else None)
