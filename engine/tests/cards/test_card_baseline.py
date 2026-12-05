"""Random draws and inference exercised with the card execution layer."""

from dataclasses import replace
from math import inf
from statistics import fmean, median
from typing import cast

import numpy as np
import pytest
from engine.cards import Card, CardBaselineReplicate, CardSignal, card_baseline
from engine.cards._baseline import (
    _draw,
    _Experiment,
    _Replay,
    _replicate,
    _replicates,
    _result,
    _Sampling,
    _score,
)
from engine.cards._controls import _ControlPools
from engine.cards._run import _CardPolicy
from engine.clock import build_h4
from engine.sim import Direction
from numpy.random import SeedSequence, default_rng

from ._fixtures import BASE, SIDES, UP_BAR, Bar, candles
from .test_failures import _BREAKOUT, _CONGESTION, _RUN
from .test_run import _HOLD, _QUIET, _SHORT_TP, _SL, _TP, _config, _signal


def _replay(rows: tuple[Bar, ...]) -> _Replay:
    data = candles(rows)
    return _Replay(
        data, np.ones(len(rows)), _config(data), build_h4(data).session_dates
    )


def _policy(replay: _Replay, card: Card, *signals: CardSignal) -> _CardPolicy:
    return _CardPolicy(card, signals, None, len(replay.candles.ts))


def test_baseline_replays_long_and_short_draws_from_their_own_pools() -> None:
    card: Card = "H-041"
    replay = _replay((_QUIET, _TP, _QUIET, _SHORT_TP))
    long = _signal(card, 0)
    short = _signal(card, 2, side="short")
    experiment = _Experiment(card, replay, _ControlPools((long,), (short,)), 1, 1)
    expected, closed = _score(replay.run(_policy(replay, card, long, short)))
    assert expected is not None and closed == 2
    assert _replicate(experiment, SeedSequence(0)) == CardBaselineReplicate(
        expected, 2, 2, 0
    )


def test_baseline_does_not_redraw_a_busy_selection() -> None:
    card: Card = "H-042"
    replay = _replay((_QUIET, _HOLD, _TP, _QUIET, _TP))
    long = tuple(_signal(card, i) for i in (0, 1, 3))
    experiment = _Experiment(card, replay, _ControlPools(long, ()), 2, 0)
    seed = SeedSequence(1)
    assert _draw(default_rng(seed), long, 2) == long[:2]
    result = _replicate(experiment, seed)
    assert (result.placed, result.skipped_busy, result.closed) == (1, 1, 1)


@pytest.mark.parametrize(
    ("card", "rows", "closed"),
    [
        ("H-044A", (_QUIET, _QUIET, _SL, _TP), 1),
        ("H-044B", (_QUIET, _SL, _TP, _TP), 2),
        ("H-042", (_QUIET, _TP, _TP, _TP, _TP, _TP), 5),
    ],
)
def test_baseline_control_replay_uses_only_the_applicable_setup_lifecycle(
    card: Card, rows: tuple[Bar, ...], closed: int
) -> None:
    replay = _replay(rows)
    setups = () if card == "H-042" else (42,)
    long = tuple(_signal(card, i, *setups) for i in range(len(rows) - 1))
    experiment = _Experiment(card, replay, _ControlPools(long, ()), len(long), 0)
    assert _replicate(experiment, SeedSequence(0)).closed == closed


def test_baseline_retains_both_side_conflicts_without_replacement() -> None:
    card: Card = "H-043"
    replay = _replay((_QUIET, _TP, _TP))
    long = (_signal(card, 0),)
    short = (_signal(card, 0, side="short"),)
    experiment = _Experiment(card, replay, _ControlPools(long, short), 1, 1)
    assert _replicate(experiment, SeedSequence(0)) == CardBaselineReplicate(
        inf, 0, 0, 0
    )


def test_baseline_places_unfilled_orders_and_attributes_skips_by_event() -> None:
    card: Card = "H-042"
    replay = _replay((_QUIET, _QUIET, _HOLD, _HOLD, _TP))
    expired = _signal(card, 0, 0, side="short")
    filled = _signal(card, 1, 1)
    busy = _signal(card, 2, 2, side="short")
    final = _signal(card, 4, 3)
    policy = _policy(replay, card, expired, filled, busy, final)
    run = replay.run(policy)
    assert (
        run.counters.expired
        == run.counters.skipped_busy
        == run.counters.no_next_bar
        == 1
    )
    assert policy.placed_signals(run.sim.events) == (expired, filled)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("next_bar", "closed", "pool_size"),
    [((10, 20, 9, 12), 1, 7), ((7, 9, 7, 8), 0, 6)],
    ids=["filled", "expired"],
)
def test_h043_baseline_uses_the_placed_anchor_and_omits_the_unplaced_side(
    side: Direction, next_bar: Bar, closed: int, pool_size: int
) -> None:
    rows = (*BASE, UP_BAR, *_RUN, (9, 10, 6, 7), next_bar, *((12, 14, 11, 12),) * 8)
    result = card_baseline("H-043", candles(rows, side), root_seed=0, k=1)
    long = (result.n_long, result.lag_long, result.pool_long)
    short = (result.n_short, result.lag_short, result.pool_short)
    placed, unplaced = (long, short) if side == "long" else (short, long)
    assert placed == (1, 3, pool_size)
    assert unplaced == (0, None, 0)
    assert result.closed == len(result.replicates) == closed


def test_baseline_seed_order_side_draw_order_and_worker_counts_agree() -> None:
    card: Card = "H-041"
    replay = _replay((_QUIET, _TP, _QUIET, _SL, _QUIET, _SHORT_TP, _QUIET, _QUIET))
    long = tuple(_signal(card, i) for i in (0, 2))
    short = tuple(_signal(card, i, side="short") for i in (4, 6))
    experiment = _Experiment(card, replay, _ControlPools(long, short), 1, 1)
    sampling = _Sampling(2026, 8, 1)
    serial = _replicates(experiment, sampling)
    assert serial == _replicates(experiment, replace(sampling, workers=4))
    assert len(set(serial)) > 1
    expected = []
    for seed in SeedSequence(2026).spawn(8):
        rng = default_rng(seed)
        selected = (
            long[rng.choice(2, 1, replace=False)[0]],
            short[rng.choice(2, 1, replace=False)[0]],
        )
        score, closed = _score(replay.run(_policy(replay, card, *selected)))
        assert score is not None
        expected.append(CardBaselineReplicate(score, closed, 2, 0))
    assert serial == tuple(expected)


def test_baseline_tail_includes_ties_and_infinite_replays_and_reports_median() -> None:
    card: Card = "H-041"
    replay = _replay((_QUIET, _TP, _QUIET, _QUIET))
    long = (_signal(card, 0), _signal(card, 2))
    primary = replay.run(_policy(replay, card, long[0]))
    score = fmean(trade.r_multiple for trade in primary.sim.trades)
    experiment = _Experiment(card, replay, _ControlPools(long, ()), 1, 0)
    result = _result(experiment, primary, (None, None), _Sampling(2026, 8, 1))
    scores = [replicate.score for replicate in result.replicates]
    assert set(scores) == {score, inf}
    assert result.s == score
    assert result.count == 8 and result.p == 1
    assert result.median == median(scores)


def test_baseline_applies_plus_one_correction_when_the_card_beats_every_draw() -> None:
    card: Card = "H-041"
    replay = _replay((_QUIET, _TP, _QUIET, _SL))
    primary = replay.run(_policy(replay, card, _signal(card, 0)))
    experiment = _Experiment(card, replay, _ControlPools((_signal(card, 2),), ()), 1, 0)
    result = _result(experiment, primary, (None, None), _Sampling(0, 2, 1))
    assert result.count == 0 and result.p == 1 / 3
    assert result.median == result.replicates[0].score < (result.s or 0)


def test_baseline_blocks_when_one_side_is_short_of_controls() -> None:
    # The failure bar is the first with ATR and the final bar has no next bar.
    data = candles(
        (*BASE[:9], UP_BAR, *_CONGESTION, _BREAKOUT, (8, 11, 7, 10), (11, 23, 11, 22))
    )
    result = card_baseline("H-041", data, root_seed=0)
    assert (result.closed, result.n_long, result.pool_long) == (1, 1, 0)
    assert result.blocked and result.inconclusive
    assert result.p == 1 and result.k == 2_000
    assert result.count == 0 and not result.replicates and result.median is None


def test_baseline_scores_no_closed_trade_as_inconclusive_even_with_a_fill() -> None:
    card: Card = "H-041"
    replay = _replay((_QUIET, _HOLD, _QUIET))
    long = (_signal(card, 0),)
    primary = replay.run(_policy(replay, card, *long))
    assert primary.counters.open_discarded == 1
    experiment = _Experiment(card, replay, _ControlPools(long, ()), 1, 0)
    result = _result(experiment, primary, (None, None), _Sampling(0, 2, 1))
    assert result.inconclusive and not result.blocked
    assert result.s is None and result.closed == result.count == 0 and result.p == 1
    assert not result.replicates and result.median is None
    assert _replicate(experiment, SeedSequence(0)) == CardBaselineReplicate(
        inf, 0, 1, 0
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [("root_seed", -1), ("k", 0), ("k", 1.5), ("workers", 0), ("workers", True)],
)
def test_baseline_rejects_invalid_sampling_arguments(
    name: str, value: int | float
) -> None:
    options = {"root_seed": 0, "k": 1, "workers": 1, name: cast(int, value)}
    with pytest.raises(ValueError, match=name):
        card_baseline("H-041", candles((_QUIET,)), **options)
