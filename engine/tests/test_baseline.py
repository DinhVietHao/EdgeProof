"""Verify matched random entries and the expectancy comparison."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from math import inf, isnan, nan

import numpy as np
import pytest
from engine.baseline import BaselineGeometry, random_baseline
from engine.data import Candles
from engine.indicators import FloatArray
from engine.sim import OrderIntent, SimConfig, SimResult, run
from engine.strategy import ReferenceParams

from engine import baseline

_CONFIG = replace(SimConfig.parity(), start_bar=2, max_hold_bars=1)
_GEOMETRY = BaselineGeometry(2.5, 3.5, 5.5)
_INTENTS = (
    OrderIntent(0, "long", "market", None, 90, 110, 120, 0.03),
    OrderIntent(2, "long", "market", None, 90, 110, 120, 0.02),
    OrderIntent(2, "short", "market", None, 110, 90, 80, 0.01),
    OrderIntent(4, "short", "market", None, 110, 90, 80, 0.01),
)


@pytest.fixture
def candles() -> Candles:
    """Create twenty candles with distinct signal closes."""
    indices = np.arange(20)
    close = 100 + indices / 4
    return Candles(
        indices.astype("datetime64[m]"),
        close,
        close + 1,
        close - 1,
        close,
        np.ones(len(indices)),
        "unknown",
        None,
        "synthetic",
    )


@pytest.fixture
def volatility(candles: Candles) -> FloatArray:
    """Create distinct ATR values with every kind of excluded ATR."""
    atr = np.linspace(1.0, 2.0, len(candles.ts))
    atr[[3, 5, 6, 7]] = [nan, inf, 0.0, -1.0]
    return atr


def test_same_seed_repeats_result_and_different_seeds_change_bars(
    candles: Candles, volatility: FloatArray, monkeypatch: pytest.MonkeyPatch
) -> None:
    batches: list[tuple[OrderIntent, ...]] = []

    def record_run(
        series: Candles,
        intents: Sequence[OrderIntent],
        atr: FloatArray,
        config: SimConfig,
    ) -> SimResult:
        assert series is candles
        assert atr is volatility
        assert config is _CONFIG
        batches.append(tuple(intents))
        return run(series, intents, atr, config)

    monkeypatch.setattr(baseline, "run", record_run)
    first = random_baseline(
        candles, volatility, _INTENTS, _GEOMETRY, _CONFIG, 2026, k=2
    )
    repeat = random_baseline(
        candles, volatility, _INTENTS, _GEOMETRY, _CONFIG, 2026, k=2
    )
    random_baseline(candles, volatility, _INTENTS, _GEOMETRY, _CONFIG, 2027, k=2)

    assert first == repeat
    assert (first.root_seed, first.k, first.n) == (2026, 2, 3)
    assert len(batches) == 9
    assert batches[0] == batches[3] == batches[6] == _INTENTS
    assert batches[1:3] == batches[4:6]
    assert [[intent.bar for intent in batch] for batch in batches[1:3]] != [
        [intent.bar for intent in batch] for batch in batches[7:9]
    ]


def test_sampling_preserves_joint_pairs_and_sets_signal_bar_levels(
    candles: Candles, volatility: FloatArray, monkeypatch: pytest.MonkeyPatch
) -> None:
    batches: list[tuple[OrderIntent, ...]] = []

    def record_run(
        series: Candles,
        intents: Sequence[OrderIntent],
        atr: FloatArray,
        config: SimConfig,
    ) -> SimResult:
        batches.append(tuple(intents))
        return run(series, intents, atr, config)

    monkeypatch.setattr(baseline, "run", record_run)
    result = random_baseline(candles, volatility, _INTENTS, _GEOMETRY, _CONFIG, 0, k=5)

    pairs = [(intent.direction, intent.risk_fraction) for intent in _INTENTS[1:]]
    eligible = [2, 4, *range(8, len(candles.ts) - 1)]
    seeds = np.random.SeedSequence(0).spawn(result.k)
    assert result.n == len(pairs)
    for batch, seed in zip(batches[1:], seeds, strict=True):
        rng = np.random.default_rng(seed)
        expected_bars = sorted(rng.choice(eligible, size=len(pairs), replace=False))
        expected_pairs = [pairs[index] for index in rng.permutation(len(pairs))]
        bars = [intent.bar for intent in batch]
        actual_pairs = [(intent.direction, intent.risk_fraction) for intent in batch]
        assert bars == expected_bars
        assert len(set(bars)) == len(bars) == result.n
        assert set(bars) <= set(eligible)
        assert actual_pairs == expected_pairs
        assert Counter(actual_pairs) == Counter(pairs)
        for intent in batch:
            bar = intent.bar
            entry, atr = float(candles.close[bar]), float(volatility[bar])
            sign = 1 if intent.direction == "long" else -1
            assert (intent.kind, intent.limit_price) == ("market", None)
            assert intent.stop_loss == entry - sign * (
                atr * _GEOMETRY.stop_atr_multiple
            )
            assert intent.tp1 == entry + sign * (atr * _GEOMETRY.tp1_atr_multiple)
            assert intent.tp2 == entry + sign * (atr * _GEOMETRY.tp2_atr_multiple)


@pytest.mark.parametrize(
    ("baseline_scores", "expected"),
    [
        ((0.0,) * 37 + (1.0, nan), (2, 0.0, True, False)),
        ((0.0,) * 38 + (1.0,), (1, 0.0, True, True)),
        ((0.0,) * 18, (0, 0.0, True, False)),
        ((0.0,) * 19, (0, 0.0, True, True)),
        ((0.0, 1.0, nan), (2, 1.0, False, False)),
        ((0.0, nan), (1, inf, False, False)),
    ],
    ids=[
        "tie-and-nan",
        "tie-at-threshold",
        "above-threshold",
        "at-threshold",
        "median-tie",
        "infinite-median",
    ],
)
def test_expectancy_counts_ties_and_treats_missing_baselines_as_infinite(
    candles: Candles,
    volatility: FloatArray,
    monkeypatch: pytest.MonkeyPatch,
    baseline_scores: tuple[float, ...],
    expected: tuple[int, float, bool, bool],
) -> None:
    prototype = run(candles, _INTENTS, volatility, _CONFIG)
    trade = prototype.trades[0]
    scores = iter((1.0, *baseline_scores))

    def run_with_score(
        series: Candles,
        intents: Sequence[OrderIntent],
        atr: FloatArray,
        config: SimConfig,
    ) -> SimResult:
        score = next(scores)
        trades = () if isnan(score) else (replace(trade, r_multiple=score),)
        return replace(prototype, trades=trades)

    monkeypatch.setattr(baseline, "run", run_with_score)
    result = random_baseline(
        candles, volatility, _INTENTS, _GEOMETRY, _CONFIG, 1, k=len(baseline_scores)
    )

    assert result.strategy_expectancy_r == 1.0
    assert (
        result.count_ge,
        result.median_expectancy_r,
        result.beats_median,
        result.edge,
    ) == expected
    assert result.p_value == (1 + expected[0]) / (1 + len(baseline_scores))
    np.testing.assert_array_equal(result.baseline_expectancy_r, baseline_scores)
    assert result.baseline_closed_trades == tuple(
        int(not isnan(s)) for s in baseline_scores
    )


def test_diagnostics_are_collected_in_baseline_run_order(
    candles: Candles, volatility: FloatArray, monkeypatch: pytest.MonkeyPatch
) -> None:
    strategy = run(candles, _INTENTS, volatility, _CONFIG)
    simulations = iter(
        (
            strategy,
            replace(
                strategy,
                expired_orders=1,
                ignored_intents=2,
                skipped_by_max_open=3,
                rejected_at_fill=4,
            ),
            replace(
                strategy,
                expired_orders=5,
                ignored_intents=6,
                skipped_by_max_open=7,
                rejected_at_fill=8,
            ),
        )
    )

    def run_with_counters(
        series: Candles,
        intents: Sequence[OrderIntent],
        atr: FloatArray,
        config: SimConfig,
    ) -> SimResult:
        return next(simulations)

    monkeypatch.setattr(baseline, "run", run_with_counters)
    result = random_baseline(candles, volatility, _INTENTS, _GEOMETRY, _CONFIG, 2, k=2)
    assert result.expired_orders == (1, 5)
    assert result.ignored_intents == (2, 6)
    assert result.skipped_by_max_open == (3, 7)
    assert result.rejected_at_fill == (4, 8)


def test_rejects_insufficient_eligible_bars(candles: Candles) -> None:
    atr = np.zeros(len(candles.ts))
    atr[2] = 1.0
    with pytest.raises(ValueError, match="1 eligible bars for 3 strategy intents"):
        random_baseline(candles, atr, _INTENTS, _GEOMETRY, _CONFIG, 0)


def test_rejects_nan_strategy_expectancy(
    candles: Candles, volatility: FloatArray
) -> None:
    with pytest.raises(ValueError, match="strategy expectancy_r is NaN"):
        random_baseline(candles, volatility, _INTENTS[:1], _GEOMETRY, _CONFIG, 0)


@pytest.mark.parametrize("bad", [-1, True, False, 1.0, np.int64(1), "1", None])
def test_rejects_bad_root_seed(
    candles: Candles, volatility: FloatArray, bad: int
) -> None:
    with pytest.raises(ValueError, match="root_seed"):
        random_baseline(candles, volatility, _INTENTS, _GEOMETRY, _CONFIG, bad)


@pytest.mark.parametrize("bad", [0, -1, True, False, 1.0, np.int64(1), "1", None])
def test_rejects_bad_run_count(
    candles: Candles, volatility: FloatArray, bad: int
) -> None:
    with pytest.raises(ValueError, match="k must be a positive integer"):
        random_baseline(candles, volatility, _INTENTS, _GEOMETRY, _CONFIG, 0, k=bad)


def test_reference_geometry_copies_each_multiple() -> None:
    params = replace(
        ReferenceParams.parity(),
        stop_atr_multiple=1.5,
        tp1_atr_multiple=2.5,
        tp2_atr_multiple=3.5,
    )
    assert BaselineGeometry.from_reference(params) == BaselineGeometry(1.5, 2.5, 3.5)


@pytest.mark.parametrize(
    "field", ["stop_atr_multiple", "tp1_atr_multiple", "tp2_atr_multiple"]
)
@pytest.mark.parametrize("bad", [-1.0, 0.0, nan, inf, -inf])
def test_geometry_rejects_nonpositive_or_nonfinite_multiples(
    field: str, bad: float
) -> None:
    with pytest.raises(ValueError, match=field):
        replace(_GEOMETRY, **{field: bad})
