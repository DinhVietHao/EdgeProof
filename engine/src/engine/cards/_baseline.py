"""Seeded, side-matched random baselines for batch-1 card runs."""

from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from math import inf
from statistics import fmean, median

import numpy as np
from numpy.random import Generator, SeedSequence, default_rng
from numpy.typing import NDArray

from engine import cards
from engine.cards._controls import _anchor_lag, _ControlBars, _ControlPools
from engine.cards._run import (
    CardRun,
    _CardPolicy,
    _run_card_policy,
    card_costs,
    card_sim_config,
)
from engine.cards._types import Card, CardSignal, FloatArray
from engine.clock import build_h4
from engine.data import Candles
from engine.indicators import atr
from engine.sim import SimConfig, StopIntent, TradeRecord

_DEFAULT_REPLICATES = 2_000


@dataclass(frozen=True, slots=True)
class CardBaselineReplicate:
    """Record one replay's net mean R and closed, placed and busy counts."""

    score: float
    closed: int
    placed: int
    skipped_busy: int


@dataclass(frozen=True, slots=True)
class CardBaselineResult:
    """Summarize the ×1 card and its control replays in seed order.

    Scores and median are in R. The card score is absent without an SL or TP
    close. Lags are in H1 bars and apply to H-042 and H-043 sides with placements.
    Overlap counts are numbers of tagged pool signals per side. With no
    replays, the median is absent, the exceedance count is zero and p is 1.
    """

    card: Card
    s: float | None
    closed: int
    n_long: int
    n_short: int
    lag_long: int | None
    lag_short: int | None
    pool_long: int
    pool_short: int
    overlap_long: int
    overlap_short: int
    blocked: bool
    inconclusive: bool
    replicates: tuple[CardBaselineReplicate, ...]
    count: int
    p: float
    median: float | None
    root_seed: int
    k: int


@dataclass(frozen=True)
class _Replay:
    candles: Candles
    atr: FloatArray
    config: SimConfig
    dates: NDArray[np.datetime64]

    def run(self, policy: _CardPolicy) -> CardRun:
        return _run_card_policy(self.candles, policy, self.atr, self.config, self.dates)


@dataclass(frozen=True)
class _Experiment:
    card: Card
    replay: _Replay
    pools: _ControlPools
    n_long: int
    n_short: int


@dataclass(frozen=True)
class _Sampling:
    root_seed: int
    k: int
    workers: int

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("root_seed", self.root_seed, 0),
            ("k", self.k, 1),
            ("workers", self.workers, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(
                    f"{name} must be an integer >= {minimum}, got {value!r}"
                )


def _scored_trades(run: CardRun) -> Iterator[TradeRecord[StopIntent]]:
    return (trade for trade in run.sim.trades if trade.exits[-1].reason in ("sl", "tp"))


def _score_returns(returns: Sequence[float]) -> tuple[float | None, int]:
    return (fmean(returns) if returns else None), len(returns)


def _score(run: CardRun) -> tuple[float | None, int]:
    return _score_returns([trade.r_multiple for trade in _scored_trades(run)])


def _draw(
    rng: Generator, pool: tuple[CardSignal, ...], size: int
) -> tuple[CardSignal, ...]:
    indices = sorted(rng.choice(len(pool), size, replace=False))
    return tuple(pool[index] for index in indices)


def _replicate(experiment: _Experiment, seed: SeedSequence) -> CardBaselineReplicate:
    rng = default_rng(seed)
    long = _draw(rng, experiment.pools.long, experiment.n_long)
    short = _draw(rng, experiment.pools.short, experiment.n_short)
    policy = _CardPolicy(
        experiment.card, long + short, None, len(experiment.replay.candles.ts)
    )
    run = experiment.replay.run(policy)
    score, closed = _score(run)
    return CardBaselineReplicate(
        inf if score is None else score,
        closed,
        run.counters.placed,
        run.counters.skipped_busy,
    )


def _replicates(
    experiment: _Experiment, sampling: _Sampling
) -> tuple[CardBaselineReplicate, ...]:
    seeds = SeedSequence(sampling.root_seed).spawn(sampling.k)
    workers = min(sampling.workers, len(seeds))
    replay = partial(_replicate, experiment)
    if workers == 1:
        return tuple(map(replay, seeds))
    # Workers share candle inputs, but each replay owns its policy and child RNG.
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return tuple(executor.map(replay, seeds))


def _result(
    experiment: _Experiment,
    primary: CardRun,
    lags: tuple[int | None, int | None],
    sampling: _Sampling,
) -> CardBaselineResult:
    s, closed = _score(primary)
    long, short = experiment.pools.long, experiment.pools.short
    blocked = s is not None and (
        len(long) < experiment.n_long or len(short) < experiment.n_short
    )
    replicates: tuple[CardBaselineReplicate, ...] = ()
    count = 0
    if s is not None and not blocked:
        replicates = _replicates(experiment, sampling)
        count = sum(replicate.score >= s for replicate in replicates)
    return CardBaselineResult(
        card=experiment.card,
        s=s,
        closed=closed,
        n_long=experiment.n_long,
        n_short=experiment.n_short,
        lag_long=lags[0],
        lag_short=lags[1],
        pool_long=len(long),
        pool_short=len(short),
        overlap_long=sum(
            "growing" in signal.tags or "shrinking" in signal.tags for signal in long
        ),
        overlap_short=sum(
            "growing" in signal.tags or "shrinking" in signal.tags for signal in short
        ),
        blocked=blocked,
        inconclusive=blocked or s is None,
        replicates=replicates,
        count=count,
        p=(1 + count) / (1 + len(replicates)),
        median=median(replicate.score for replicate in replicates)
        if replicates
        else None,
        root_seed=sampling.root_seed,
        k=sampling.k,
    )


def card_baseline(
    card: Card,
    candles: Candles,
    *,
    root_seed: int,
    k: int = _DEFAULT_REPLICATES,
    workers: int = 1,
) -> CardBaselineResult:
    """Compare a batch-1 card with side-matched control draws on raw H1 bid candles.

    Supply a nonnegative integer root seed, a positive replicate count and a
    positive worker count. Return the ×1 card score, control pool diagnostics
    and ordered replicate statistics. Raise ValueError for invalid parameters
    or invalid price or clock inputs.
    """
    sampling = _Sampling(root_seed, k, workers)
    batch = cards.batch1_signals(candles)
    volatility = atr(candles.high, candles.low, candles.close)
    h4 = build_h4(candles)
    dates = h4.session_dates
    replay = _Replay(
        candles, volatility, card_sim_config(card_costs(candles, dates)), dates
    )
    zones = batch.zones if card == "H-042" else None
    policy = _CardPolicy(card, batch.signals[card], zones, len(candles.ts))
    primary = replay.run(policy)
    placed = policy.placed_signals(primary.sim.events)
    n_long = sum(signal.side == "long" for signal in placed)
    lags = (
        (_anchor_lag(placed, "long"), _anchor_lag(placed, "short"))
        if card in ("H-042", "H-043")
        else (None, None)
    )
    pools = _ControlBars.from_candles(candles, batch.h1_swing, volatility, h4).pools(
        card, lags
    )
    experiment = _Experiment(card, replay, pools, n_long, len(placed) - n_long)
    return _result(experiment, primary, lags, sampling)
