"""Evaluate strategy expectancy with doubled execution costs."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import cast

import numpy as np

from engine.data import Candles
from engine.indicators import FloatArray
from engine.metrics import StatsConfig, TradeStats, trade_stats
from engine.sim import CostModel, Intent, SimConfig, TradeRecord, run

_COST_FACTOR = 2.0


@dataclass(frozen=True, slots=True)
class CostStressResult:
    """Report closed-trade stats in R, balance-stop bar indices and the decision."""

    base: TradeStats
    stressed: TradeStats
    base_stopped_at_bar: int | None
    stressed_stopped_at_bar: int | None
    passes: bool


def _stressed_swap(rate: float | FloatArray) -> float | FloatArray:
    if isinstance(rate, np.ndarray):
        return rate * np.where(rate < 0, _COST_FACTOR, 1)
    return rate * _COST_FACTOR if rate < 0 else rate


def stressed_costs(costs: CostModel) -> CostModel:
    """Double spread and slippage in price units, commission and swap debits per lot.

    Return a new cost model with rollover values and swap credits preserved.
    CostModel raises ValueError if a doubled cost is nonfinite.
    """
    # Let CostModel reject infinities even when NumPy is configured to raise.
    with np.errstate(over="ignore"):
        return replace(
            costs,
            spread=costs.spread * _COST_FACTOR,
            slippage=costs.slippage * _COST_FACTOR,
            commission_per_lot=costs.commission_per_lot * _COST_FACTOR,
            swap_long_per_lot=_stressed_swap(costs.swap_long_per_lot),
            swap_short_per_lot=_stressed_swap(costs.swap_short_per_lot),
        )


def _has_increasable_cost(costs: CostModel) -> bool:
    if costs.slippage > 0 or costs.commission_per_lot > 0:
        return True
    if np.any(np.asarray(costs.spread) > 0):
        return True
    rollover = costs.rollover
    if rollover is None:
        return False
    return any(
        np.any((np.asarray(rate) < 0) & rollover)
        for rate in (costs.swap_long_per_lot, costs.swap_short_per_lot)
    )


def cost_stress(
    candles: Candles, intents: Sequence[Intent], atr: FloatArray, config: SimConfig
) -> CostStressResult:
    """Run sorted intents at base and doubled costs.

    Supply one ATR value per candle in price units.
    Return closed-trade stats and balance-stop bars for both runs. The stressed
    run passes when its expectancy in R is positive and its balance never stops it.
    Raise ValueError if no cost can increase, or for invalid or out-of-range inputs.
    """
    if not _has_increasable_cost(config.costs):
        raise ValueError("cost stress requires a cost that x2 increases")

    stressed_config = replace(config, costs=stressed_costs(config.costs))
    base_run = run(candles, intents, atr, config)
    stressed_run = run(candles, intents, atr, stressed_config)
    stats_config = StatsConfig.default()
    # The metrics function only reads realized outcomes, regardless of intent type.
    summarize = cast(
        Callable[[Sequence[TradeRecord[Intent]], StatsConfig], TradeStats], trade_stats
    )
    base = summarize(base_run.trades, stats_config)
    stressed = summarize(stressed_run.trades, stats_config)
    return CostStressResult(
        base=base,
        stressed=stressed,
        base_stopped_at_bar=base_run.stopped_at_bar,
        stressed_stopped_at_bar=stressed_run.stopped_at_bar,
        passes=stressed.expectancy_r > 0 and stressed_run.stopped_at_bar is None,
    )
