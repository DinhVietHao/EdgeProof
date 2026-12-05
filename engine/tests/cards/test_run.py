"""Card runs with the real simulator, clock and batch signal representation."""

from dataclasses import replace
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from engine.cards import (
    Batch1Signals,
    Card,
    CardSignal,
    CardTrade,
    Zone,
    batch1_signals,
    card_costs,
    card_sim_config,
    run_card,
    swing_series,
)
from engine.clock import build_h4
from engine.cost_stress import stressed_costs
from engine.data import Candles
from engine.indicators import atr
from engine.sim import Direction, SimConfig, StopIntent, run

from ._fixtures import BASE, UP_BAR, Bar, candles

_QUIET: Bar = (100, 100.5, 99.5, 100)
_HOLD: Bar = (100, 102, 100, 101)
_TP: Bar = (100, 107, 100, 101)
_SHORT_TP: Bar = (100, 100.5, 93, 98)
_SL: Bar = (100, 102, 98, 100)
_ET = ZoneInfo("America/New_York")


def _signal(
    card: Card,
    bar: int,
    *setups: int,
    side: Direction = "long",
    tags: tuple[str, ...] = (),
) -> CardSignal:
    entry, stop = (101, 99) if side == "long" else (99, 101)
    return CardSignal(card, side, bar, bar - 1, entry, stop, setups, tags)


def _batch(
    card: Card,
    data: Candles,
    signals: tuple[CardSignal, ...],
    zones: tuple[Zone, ...] = (),
) -> Batch1Signals:
    swing = swing_series(data.high, data.low, data.close)
    return Batch1Signals({card: signals}, zones, swing, {})


def _config(data: Candles) -> SimConfig:
    return card_sim_config(card_costs(data, build_h4(data).session_dates))


def test_l1_merged_zone_inherits_parent_sum_then_counts_own_fills() -> None:
    data = candles((_QUIET,) * 4 + (_TP, _TP, _QUIET, _QUIET, _TP, _TP))
    zones = (
        Zone(0, 98, 99, 0, (), 1, "long", False),
        Zone(1, 100, 101, 1, (), 2, "long", False),
        Zone(2, 99, 100, 5, (), None, None, False),
        Zone(3, 98, 101, 5, (0, 1, 2), 6, "long", False),
    )
    signals = (
        _signal("H-042", 3, 0),
        _signal("H-042", 4, 1),
        _signal("H-042", 7, 3, tags=("merged",)),
        _signal("H-042", 8, 3, tags=("merged",)),
    )
    result = run_card(
        "H-042",
        data,
        _batch("H-042", data, signals, zones),
        np.ones(len(data.ts)),
        _config(data),
    )

    assert [trade.setup_id for trade in result.trades] == [0, 1, 3]
    assert result.counters.filled == 3
    assert result.counters.dropped_l1 == 1


def test_l1_exhausted_selected_zone_does_not_fall_back_to_older_zone() -> None:
    touch_both: Bar = (100, 100.5, 99.25, 100)
    data = candles((_QUIET,) * 4 + (_TP, _TP, _TP, touch_both, _TP))
    zones = (
        Zone(0, 99.2, 99.4, 0, (), 1, "long", False),
        Zone(1, 99.5, 99.7, 1, (), 2, "long", False),
    )
    # The detector emits only the newest touched zone, including at bar 7.
    signals = tuple(_signal("H-042", bar, 1, tags=("pin_bar",)) for bar in (3, 4, 5, 7))
    result = run_card(
        "H-042",
        data,
        _batch("H-042", data, signals, zones),
        np.ones(len(data.ts)),
        _config(data),
    )

    assert result.counters.dropped_l1 == 1
    assert [trade.setup_id for trade in result.trades] == [1, 1, 1]
    assert result.counters.placed == 3


def test_l2_expiry_allows_retry_and_fill_blocks_later_signal() -> None:
    data = candles((_QUIET, _QUIET, _TP, _TP))
    signals = tuple(_signal("H-044A", bar, 8) for bar in range(3))
    result = run_card(
        "H-044A", data, _batch("H-044A", data, signals), np.ones(4), _config(data)
    )

    assert [(trade.trade_id, trade.setup_id) for trade in result.trades] == [(1, 8)]
    assert result.counters.expired == result.counters.dropped_l2 == 1
    assert result.counters.placed == 2


def test_l2_rejection_at_fill_leaves_pattern_available() -> None:
    huge = 9e307
    data = candles((_QUIET, (100, huge, 99, 100), _TP))
    retry = _signal("H-044A", 1, 8)
    first = replace(retry, signal_index=0, entry_bid=huge, sl_bid=-huge)
    result = run_card(
        "H-044A",
        data,
        _batch("H-044A", data, (first, retry)),
        np.ones(3),
        _config(data),
    )

    assert result.counters.rejected == 1
    assert result.counters.dropped_l2 == 0
    assert [(trade.trade_id, trade.setup_id) for trade in result.trades] == [(1, 8)]


def test_l3_sl_allows_reentry_and_tp_consumes_pattern() -> None:
    data = candles((_QUIET, _SL, _TP, _TP))
    signals = tuple(_signal("H-044B", bar, 8) for bar in range(3))
    result = run_card(
        "H-044B", data, _batch("H-044B", data, signals), np.ones(4), _config(data)
    )

    assert [trade.setup_id for trade in result.trades] == [8, 8]
    assert result.counters.closed_sl == result.counters.closed_tp == 1
    assert result.counters.dropped_l3 == 1


@pytest.mark.parametrize("card", ["H-044A", "H-044B"])
def test_l4_uses_first_available_pattern_in_detector_order(card: Card) -> None:
    data = candles((_QUIET, _TP, _TP, _TP, _TP))
    signals = tuple(_signal(card, bar, 8, 6, 4) for bar in range(4))
    result = run_card(
        card, data, _batch(card, data, signals), np.ones(5), _config(data)
    )

    assert [trade.setup_id for trade in result.trades] == [8, 6, 4]
    assert result.counters.dropped_l2 + result.counters.dropped_l3 == 1


def test_l5_drops_both_sides_when_both_are_still_allowed() -> None:
    data = candles((_QUIET, _TP))
    signals = (_signal("H-044A", 0, 8), _signal("H-044A", 0, 9, side="short"))
    result = run_card(
        "H-044A", data, _batch("H-044A", data, signals), np.ones(2), _config(data)
    )

    assert result.counters.both_sides == 1
    assert result.counters.placed == 0
    assert result.sim.events == ()


def test_l5_keeps_one_side_after_lifecycle_drops_opposite_side() -> None:
    data = candles((_QUIET, _TP, _SHORT_TP))
    signals = (
        _signal("H-044A", 0, 8),
        _signal("H-044A", 1, 8),
        _signal("H-044A", 1, 9, side="short"),
    )
    result = run_card(
        "H-044A", data, _batch("H-044A", data, signals), np.ones(3), _config(data)
    )

    assert result.counters.dropped_l2 == 1
    assert result.counters.both_sides == 0
    assert [(trade.side, trade.setup_id) for trade in result.trades] == [
        ("long", 8),
        ("short", 9),
    ]


def test_l6_busy_skip_preserves_pattern_and_leaves_gap_in_trade_ids() -> None:
    data = candles((_QUIET, _HOLD, _TP, _TP))
    signals = (
        _signal("H-044A", 0, 4),
        _signal("H-044A", 1, 8),
        _signal("H-044A", 2, 8),
    )
    result = run_card(
        "H-044A", data, _batch("H-044A", data, signals), np.ones(4), _config(data)
    )

    assert result.counters.skipped_busy == 1
    assert result.counters.placed == result.counters.filled == 2
    assert result.counters.dropped_l2 == result.counters.expired == 0
    assert [(trade.trade_id, trade.setup_id) for trade in result.trades] == [
        (0, 4),
        (2, 8),
    ]


def test_flipped_merged_zone_starts_new_generation_with_zero_fills() -> None:
    data = candles((_QUIET, _QUIET, _QUIET, _TP, _TP, _QUIET, _TP, _QUIET, _SHORT_TP))
    zones = (
        Zone(0, 100, 101, 0, (), 1, "long", False),
        Zone(1, 101, 102, 4, (), None, None, False),
        Zone(2, 100, 102, 4, (0, 1), 6, "short", True),
    )
    signals = (
        _signal("H-042", 2, 0),
        _signal("H-042", 3, 0),
        _signal("H-042", 5, 2, tags=("merged",)),
        _signal("H-042", 7, 2, side="short", tags=("merged", "flipped")),
    )
    result = run_card(
        "H-042",
        data,
        _batch("H-042", data, signals, zones),
        np.ones(len(data.ts)),
        _config(data),
    )

    assert [(trade.side, trade.setup_id) for trade in result.trades] == [
        ("long", 0),
        ("long", 0),
        ("long", 2),
        ("short", 2),
    ]
    assert result.counters.dropped_l1 == 0


def test_merge_inherits_parent_generation_after_flip_on_formation_bar() -> None:
    data = candles((_QUIET,) * 3 + (_TP,) * 3 + (_QUIET, _QUIET, _TP))
    zones = (
        Zone(0, 100, 101, 0, (), 5, "short", True),
        Zone(1, 101, 102, 5, (), None, None, False),
        Zone(2, 100, 102, 5, (0, 1), 6, "long", False),
    )
    signals = (
        *(_signal("H-042", bar, 0) for bar in (2, 3, 4)),
        _signal("H-042", 7, 2, tags=("merged",)),
    )
    result = run_card(
        "H-042",
        data,
        _batch("H-042", data, signals, zones),
        np.ones(len(data.ts)),
        _config(data),
    )

    assert [trade.setup_id for trade in result.trades] == [0, 0, 0, 2]
    assert result.counters.dropped_l1 == 0


def test_last_bar_signals_count_without_submission() -> None:
    data = candles((_QUIET, _QUIET))
    signals = (_signal("H-044A", 1, 8), _signal("H-044A", 1, 9, side="short"))
    result = run_card(
        "H-044A", data, _batch("H-044A", data, signals), np.ones(2), _config(data)
    )

    assert result.counters.signals == result.counters.no_next_bar == 2
    assert result.counters.both_sides == 0
    assert result.sim.events == ()


def test_discarded_position_is_tagged_and_counted() -> None:
    data = candles((_QUIET, _HOLD))
    signals = (_signal("H-041", 0),)
    result = run_card(
        "H-041", data, _batch("H-041", data, signals), np.ones(2), _config(data)
    )

    assert result.sim.trades == ()
    assert result.counters.open_discarded == result.counters.filled == 1
    (trade,) = result.trades
    assert (trade.trade_id, trade.setup_id, trade.fill_bar) == (0, None, 1)


@pytest.mark.parametrize(
    ("start", "before", "after"),
    [
        (datetime(2024, 12, 31, 15, tzinfo=_ET), date(2024, 12, 31), date(2025, 1, 1)),
        (datetime(2024, 11, 1, 15, tzinfo=_ET), date(2024, 11, 1), date(2024, 11, 4)),
    ],
    ids=["17_et_year_boundary", "us_dst_weekend"],
)
def test_trade_tags_use_fill_session_date_and_year(
    start: datetime, before: date, after: date
) -> None:
    data = candles((_QUIET, _TP, _SHORT_TP), start=start)
    signals = (_signal("H-044A", 0, 8), _signal("H-044A", 1, 9, side="short"))
    result = run_card(
        "H-044A", data, _batch("H-044A", data, signals), np.ones(3), _config(data)
    )

    assert result.trades == (
        CardTrade(0, "H-044A", "@R11", "long", 8, 0, 1, before, before.year),
        CardTrade(1, "H-044A", "@R11", "short", 9, 1, 2, after, after.year),
    )


def test_rollover_marks_last_observed_bar_and_triples_wednesday_close_rate() -> None:
    data = candles(
        [(100, 101, 99, 100 + i / 100) for i in range(50)],
        start=datetime(2024, 10, 29, 15, tzinfo=_ET),
    )
    dates = build_h4(data).session_dates
    costs = card_costs(data, dates)
    assert costs.rollover is not None
    assert np.flatnonzero(costs.rollover).tolist() == [1, 25]
    assert list(dates[costs.rollover].astype(str)) == ["2024-10-29", "2024-10-30"]
    assert not costs.rollover[-1]
    assert costs.swap_short_per_lot == 0
    swap = np.asarray(costs.swap_long_per_lot)
    assert swap.dtype == np.float64
    assert np.flatnonzero(swap).tolist() == [1, 25]
    assert swap[[1, 25]] == pytest.approx(
        [-0.075 * 100.01 * 100 / 365, -0.075 * 100.25 * 100 / 365 * 3]
    )
    assert costs.spread == 0.30
    assert costs.slippage == 0.15
    assert costs.commission_per_lot == 0


def test_card_preset_uses_one_position_and_at_open_stop_fills() -> None:
    data = candles((_QUIET, _HOLD, (97, 98, 95, 96)))
    config = _config(data)
    signals = (_signal("H-041", 0),)
    result = run_card("H-041", data, _batch("H-041", data, signals), np.ones(3), config)

    assert config.start_balance == 10_000
    assert config.sizing_balance == 10_000
    assert config.stop_on_ruin is False
    assert config.contract_size == 100
    assert config.start_bar == 0
    assert config.max_hold_bars is None
    assert config.breakeven_atr_multiple == 0
    assert config.lots.min_lot == config.lots.lot_step == 0.01
    assert config.max_open == 1
    assert config.end_of_data == "discard"
    (trade,) = result.sim.trades
    assert trade.intent.target_multiple == 2
    assert trade.intent.risk_fraction == 0.01
    assert trade.initial_lot == 0.43
    (exit_fill,) = trade.exits
    assert (exit_fill.reason, exit_fill.price) == ("sl", 97)


def test_card_preset_processes_later_signals_after_ruin() -> None:
    data = candles((_QUIET, (1001, 1001.5, 1001, 1001), (97, 98, 95, 96), _TP, _QUIET))
    first = replace(_signal("H-041", 0), entry_bid=1001, sl_bid=1000.99)
    batch = _batch("H-041", data, (first, _signal("H-041", 2)))
    config = _config(data)
    old_config = replace(config, sizing_balance=None, stop_on_ruin=True)
    volatility = np.ones(len(data.ts))

    old = run_card("H-041", data, batch, volatility, old_config)
    assert old.sim.stopped_at_bar == 3
    assert old.counters.filled == 1
    assert old.sim.balance[2] < 0

    current = run_card("H-041", data, batch, volatility, config)
    assert current.sim.stopped_at_bar is None
    assert current.counters.closed_sl == current.counters.closed_tp == 1
    assert [trade.initial_lot for trade in current.sim.trades] == [3.22, 0.43]
    assert current.sim.balance[-1] == current.sim.final_balance


def test_stress_replays_lifecycle_when_tp_becomes_sl() -> None:
    data = candles(
        (_QUIET, (100, 106, 100, 102), _SL, _TP),
        start=datetime(2024, 10, 30, 15, tzinfo=_ET),
    )
    signals = (_signal("H-044B", 0, 8), _signal("H-044B", 2, 8))
    batch = _batch("H-044B", data, signals)
    costs = _config(data).costs
    stressed = stressed_costs(costs)
    base = run_card("H-044B", data, batch, np.ones(4), card_sim_config(costs))
    double = run_card("H-044B", data, batch, np.ones(4), card_sim_config(stressed))

    assert stressed.spread == 0.60
    assert stressed.slippage == 0.30
    np.testing.assert_array_equal(stressed.rollover, costs.rollover)
    np.testing.assert_array_equal(
        stressed.swap_long_per_lot, np.asarray(costs.swap_long_per_lot) * 2
    )
    assert base.counters.closed_tp == base.counters.dropped_l3 == 1
    assert double.counters.placed == double.counters.filled == 2
    assert double.counters.closed_sl == double.counters.closed_tp == 1
    assert double.counters.dropped_l3 == 0
    assert double.sim.trades[0].swap_total < 0


_P9_CASES = pytest.mark.parametrize(
    ("card", "suffix"),
    [
        (
            "H-041",
            ((10, 14, 9, 9),) * 3 + ((10, 11, 7, 8), (8, 11, 7, 10), (9, 23, 8, 9)),
        ),
        (
            "H-043",
            ((12, 13, 9, 9.5), (10, 11, 7, 7.5), (7, 10, 6, 10), (10, 23, 7, 10)),
        ),
    ],
)


def _precompute_stop_intents(
    signals: tuple[CardSignal, ...], candle_count: int
) -> list[StopIntent]:
    return [
        StopIntent(
            signal.signal_index, signal.side, signal.entry_bid, signal.sl_bid, 2, 0.01
        )
        for signal in signals
        if signal.signal_index < candle_count - 1
    ]


@_P9_CASES
def test_fixture_oracle_matches_precomputed_stop_intents(
    card: Card, suffix: tuple[Bar, ...]
) -> None:
    """P9 compares stop intents, in signal order, for signals with a following bar."""
    data = candles((*BASE, UP_BAR, *suffix))
    batch = batch1_signals(data)
    signals = batch.signals[card]
    assert len(signals) == 1
    intents = _precompute_stop_intents(signals, len(data.ts))
    volatility = atr(data.high, data.low, data.close)
    config = _config(data)
    result = run_card(card, data, batch, volatility, config)

    assert result.counters.filled == 1
    assert result.sim == run(data, intents, volatility, config)


@_P9_CASES
def test_fixture_oracle_excludes_final_bar_signal(
    card: Card, suffix: tuple[Bar, ...]
) -> None:
    """P4 counts the final-bar signal and excludes it from the P9 comparison."""
    data = candles((*BASE, UP_BAR, *suffix[:-1]))
    batch = batch1_signals(data)
    (signal,) = batch.signals[card]
    assert signal.signal_index == len(data.ts) - 1
    intents = _precompute_stop_intents(batch.signals[card], len(data.ts))
    volatility = atr(data.high, data.low, data.close)
    config = _config(data)
    result = run_card(card, data, batch, volatility, config)

    assert result.counters.no_next_bar == 1
    assert result.sim == run(data, intents, volatility, config)
