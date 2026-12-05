"""Run independent raw and HTF-filtered simulations over reference slices."""

from dataclasses import dataclass, replace

import numpy as np

from engine.data import Candles
from engine.indicators import FloatArray, atr
from engine.sim import OrderIntent, SimConfig, SimResult, run
from engine.slicing import SliceBounds, candle_window, slice_bounds
from engine.strategy import ReferenceParams, htf_bias, reference_intents
from engine.strategy.reference import Bias


@dataclass(frozen=True, slots=True)
class ReferenceSliceResult:
    """Hold both simulations and the slice-local signal inputs that drive them."""

    bounds: SliceBounds
    raw: SimResult
    filtered: SimResult
    raw_intents: tuple[OrderIntent, ...]
    filtered_intents: tuple[OrderIntent, ...]
    htf: tuple[tuple[Bias, Bias], ...]


def _slice_config(config: SimConfig, bounds: SliceBounds) -> SimConfig:
    costs = config.costs
    if costs.rollover is None and not any(
        isinstance(rate, np.ndarray)
        for rate in (costs.spread, costs.swap_long_per_lot, costs.swap_short_per_lot)
    ):
        return config
    window = slice(bounds.start, bounds.end)

    def slice_rate(rate: float | FloatArray) -> float | FloatArray:
        return rate[window] if isinstance(rate, np.ndarray) else rate

    return replace(
        config,
        costs=replace(
            costs,
            spread=slice_rate(costs.spread),
            rollover=costs.rollover[window] if costs.rollover is not None else None,
            swap_long_per_lot=slice_rate(costs.swap_long_per_lot),
            swap_short_per_lot=slice_rate(costs.swap_short_per_lot),
        ),
    )


def _run_slice(
    candles: Candles,
    bounds: SliceBounds,
    params: ReferenceParams,
    config: SimConfig,
    full_htf: tuple[tuple[Bias, Bias], ...],
) -> ReferenceSliceResult:
    window = candle_window(candles, bounds)
    volatility = atr(
        window.high, window.low, window.close, params.atr_period, seed=params.atr_seed
    )
    htf = full_htf[bounds.start : bounds.end]
    raw = tuple(reference_intents(window, volatility, params))
    filtered = tuple(reference_intents(window, volatility, params, htf))
    return ReferenceSliceResult(
        bounds,
        run(window, raw, volatility, config),
        run(window, filtered, volatility, config),
        raw,
        filtered,
        htf,
    )


def run_reference_passes(
    candles: Candles,
    params: ReferenceParams,
    sim_config: SimConfig,
    slice_count: int,
    min_slice_rows: int,
) -> tuple[ReferenceSliceResult, ...]:
    """Run both passes per slice with global HTF alignment and slice-local ATR.

    Supply any per-bar cost arrays for the full dataset. Raise ValueError
    for invalid slice counts, undersized slices or mismatched cost lengths.
    """
    n_rows = len(candles.ts)
    bounds = slice_bounds(n_rows, slice_count)
    for window in bounds:
        rows = window.end - window.start
        if rows < min_slice_rows:
            raise ValueError(
                f"slice {window.number} has {rows} rows, needs {min_slice_rows}"
            )
    for name, array in (
        ("spread", sim_config.costs.spread),
        ("rollover", sim_config.costs.rollover),
        ("swap_long_per_lot", sim_config.costs.swap_long_per_lot),
        ("swap_short_per_lot", sim_config.costs.swap_short_per_lot),
    ):
        if isinstance(array, np.ndarray) and len(array) != n_rows:
            raise ValueError(f"{name} length {len(array)} must match {n_rows} candles")
    full_htf = htf_bias(candles, params)
    return tuple(
        _run_slice(candles, window, params, _slice_config(sim_config, window), full_htf)
        for window in bounds
    )
