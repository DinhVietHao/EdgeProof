"""Evaluate strategy expectancy against matched random market entries."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import inf, isfinite, isnan
from statistics import median

import numpy as np

from engine.data import Candles
from engine.indicators import FloatArray
from engine.metrics import StatsConfig, trade_stats
from engine.sim import Direction, OrderIntent, SimConfig, TradeRecord, run
from engine.strategy import ReferenceParams

_EDGE_P_VALUE_DENOMINATOR = 20  # D-076 uses the exact threshold 1/20.


@dataclass(frozen=True, slots=True)
class BaselineGeometry:
    """Set stop and target distances in ATR multiples.

    Raise ValueError if any multiple is nonfinite or nonpositive.
    """

    stop_atr_multiple: float
    tp1_atr_multiple: float
    tp2_atr_multiple: float

    def __post_init__(self) -> None:
        for name, value in (
            ("stop_atr_multiple", self.stop_atr_multiple),
            ("tp1_atr_multiple", self.tp1_atr_multiple),
            ("tp2_atr_multiple", self.tp2_atr_multiple),
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}")

    @classmethod
    def from_reference(cls, params: ReferenceParams) -> BaselineGeometry:
        """Copy the reference strategy's stop and target ATR multiples."""
        return cls(
            params.stop_atr_multiple, params.tp1_atr_multiple, params.tp2_atr_multiple
        )


@dataclass(frozen=True, slots=True)
class BaselineResult:
    """Report expectancy in R, matched intent count, and the edge decision.

    Per-run tuples follow child-seed order. Raw baseline expectancy includes
    NaN for runs without closed trades.
    """

    root_seed: int
    k: int
    n: int
    strategy_expectancy_r: float
    baseline_expectancy_r: tuple[float, ...]
    baseline_closed_trades: tuple[int, ...]
    expired_orders: tuple[int, ...]
    ignored_intents: tuple[int, ...]
    skipped_by_max_open: tuple[int, ...]
    rejected_at_fill: tuple[int, ...]
    median_expectancy_r: float
    count_ge: int
    p_value: float
    beats_median: bool
    edge: bool


def _market_intent(
    bar: int,
    pair: tuple[Direction, float],
    entry: float,
    atr: float,
    geometry: BaselineGeometry,
) -> OrderIntent:
    direction, risk_fraction = pair
    sign = 1 if direction == "long" else -1
    return OrderIntent(
        bar=bar,
        direction=direction,
        kind="market",
        limit_price=None,
        stop_loss=entry - sign * (atr * geometry.stop_atr_multiple),
        tp1=entry + sign * (atr * geometry.tp1_atr_multiple),
        tp2=entry + sign * (atr * geometry.tp2_atr_multiple),
        risk_fraction=risk_fraction,
    )


def _expectancy_r(trades: Sequence[TradeRecord]) -> float:
    return trade_stats(trades, StatsConfig.default()).expectancy_r


def random_baseline(  # noqa: PLR0913 - D-076 specifies the public signature.
    candles: Candles,
    atr: FloatArray,
    strategy_intents: Sequence[OrderIntent],
    geometry: BaselineGeometry,
    config: SimConfig,
    root_seed: int,
    k: int = 100,
) -> BaselineResult:
    """Compare the strategy with k serial random-entry runs using the same exits.

    Supply sorted intents, candle-aligned ATR in price units, ATR exit multiples,
    and the shared simulation config. Each spawned seed samples unique bars and
    permutes the post-start strategy direction and risk pairs.
    Return expectancy in R, run diagnostics and the edge decision.
    Raise ValueError for invalid seeds or run counts, undefined strategy
    expectancy, insufficient eligible bars, or invalid simulation inputs.
    """
    if isinstance(root_seed, bool) or not isinstance(root_seed, int) or root_seed < 0:
        raise ValueError(f"root_seed must be a nonnegative integer, got {root_seed!r}")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")

    strategy = run(candles, strategy_intents, atr, config)
    strategy_expectancy_r = _expectancy_r(strategy.trades)
    if isnan(strategy_expectancy_r):
        raise ValueError("strategy expectancy_r is NaN because no trades closed")

    pairs = [
        (intent.direction, intent.risk_fraction)
        for intent in strategy_intents
        if intent.bar >= config.start_bar
    ]
    n = len(pairs)
    candidate_atr = atr[config.start_bar : -1]
    eligible = np.flatnonzero(np.isfinite(candidate_atr) & (candidate_atr > 0))
    eligible += config.start_bar
    if len(eligible) < n:
        raise ValueError(f"{len(eligible)} eligible bars for {n} strategy intents")

    baseline_expectancy_r = []
    baseline_closed_trades = []
    expired_orders = []
    ignored_intents = []
    skipped_by_max_open = []
    rejected_at_fill = []
    for seed in np.random.SeedSequence(root_seed).spawn(k):
        rng = np.random.default_rng(seed)
        bars = sorted(map(int, rng.choice(eligible, size=n, replace=False)))
        order = rng.permutation(n)
        intents = [
            _market_intent(
                bar, pairs[index], float(candles.close[bar]), float(atr[bar]), geometry
            )
            for bar, index in zip(bars, order, strict=True)
        ]
        baseline = run(candles, intents, atr, config)
        baseline_expectancy_r.append(_expectancy_r(baseline.trades))
        baseline_closed_trades.append(len(baseline.trades))
        expired_orders.append(baseline.expired_orders)
        ignored_intents.append(baseline.ignored_intents)
        skipped_by_max_open.append(baseline.skipped_by_max_open)
        rejected_at_fill.append(baseline.rejected_at_fill)

    comparison = [inf if isnan(value) else value for value in baseline_expectancy_r]
    median_expectancy_r = median(comparison)
    count_ge = sum(value >= strategy_expectancy_r for value in comparison)
    p_value = (1 + count_ge) / (k + 1)
    beats_median = strategy_expectancy_r > median_expectancy_r
    edge = beats_median and (1 + count_ge) * _EDGE_P_VALUE_DENOMINATOR <= k + 1
    return BaselineResult(
        root_seed=root_seed,
        k=k,
        n=n,
        strategy_expectancy_r=strategy_expectancy_r,
        baseline_expectancy_r=tuple(baseline_expectancy_r),
        baseline_closed_trades=tuple(baseline_closed_trades),
        expired_orders=tuple(expired_orders),
        ignored_intents=tuple(ignored_intents),
        skipped_by_max_open=tuple(skipped_by_max_open),
        rejected_at_fill=tuple(rejected_at_fill),
        median_expectancy_r=median_expectancy_r,
        count_ge=count_ge,
        p_value=p_value,
        beats_median=beats_median,
        edge=edge,
    )
