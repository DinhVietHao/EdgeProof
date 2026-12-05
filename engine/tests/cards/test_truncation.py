from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from engine.cards import batch1_signals

from ._fixtures import candles


def test_batch1_truncations_match_signals_and_confirmed_swings_across_dst() -> None:
    rng = np.random.default_rng(20261205)
    count = 3200
    close = 500 + rng.normal(size=count).cumsum()
    openings = close + rng.normal(size=count)
    highs = np.maximum(openings, close) + rng.exponential(size=count)
    lows = np.minimum(openings, close) - rng.exponential(size=count)
    bars = np.column_stack((openings, highs, lows, close))
    start = datetime(2024, 8, 19, tzinfo=ZoneInfo("America/New_York"))
    data = candles(bars, start=start)
    full = batch1_signals(data)
    assert data.ts[0] < np.datetime64("2024-11-03") < data.ts[-1]
    assert all(full.signals.values())
    assert full.h1_swing.pivot_lows and full.h1_swing.pivot_highs
    cuts = {0, 2, 13, 14, *map(int, rng.choice(count - 1, 45, replace=False))}
    for k in sorted(cuts):
        partial = batch1_signals(candles(bars[: k + 1], start=start))
        for card, signals in full.signals.items():
            assert partial.signals[card] == tuple(
                s for s in signals if s.signal_index <= k
            )
        partial_swing, full_swing = partial.h1_swing, full.h1_swing
        np.testing.assert_array_equal(partial_swing.state, full_swing.state[: k + 1])
        np.testing.assert_array_equal(
            partial_swing.outside_unchanged, full_swing.outside_unchanged[: k + 1]
        )
        assert partial_swing.pivot_lows == tuple(
            p for p in full_swing.pivot_lows if p.confirm_index <= k
        )
        assert partial_swing.pivot_highs == tuple(
            p for p in full_swing.pivot_highs if p.confirm_index <= k
        )
