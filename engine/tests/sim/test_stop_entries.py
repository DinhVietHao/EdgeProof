"""Check card stop execution against hand-computed bid and ask prices."""

from collections.abc import Sequence
from dataclasses import replace
from math import inf, nan
from typing import Literal

import numpy as np
import pytest
from engine.cost_stress import cost_stress, stressed_costs
from engine.data import Candles
from engine.sim import (
    CostModel,
    EntryKind,
    Intent,
    LotRules,
    OrderEvent,
    OrderIntent,
    SimConfig,
    SimResult,
    StopIntent,
    run,
)

type OHLC = tuple[float, float, float, float]

_SIGNAL: OHLC = (100, 104, 96, 100)
_LONG = StopIntent(0, "long", 105, 95, 2, 0.1)
_SHORT = StopIntent(0, "short", 95, 105, 2, 0.1)
_CONFIG = replace(
    SimConfig.parity(),
    start_bar=0,
    start_balance=1200,
    contract_size=10,
    max_hold_bars=None,
    market_fill="next_open",
    gap_fill="at_open",
)


def _candles(bars: list[OHLC]) -> Candles:
    open_, high, low, close = np.asarray(bars, dtype=np.float64).T
    return Candles(
        np.arange(len(bars)).astype("datetime64[m]"),
        open_,
        high,
        low,
        close,
        np.ones(len(bars)),
        "unknown",
        None,
        "synthetic",
    )


def _config(spreads: Sequence[float]) -> SimConfig:
    return replace(
        _CONFIG,
        costs=CostModel(np.asarray(spreads, dtype=np.float64), 0, 0, 0, 0, None),
    )


def _assert_order_lifecycles(events: Sequence[OrderEvent], intent_count: int) -> None:
    for intent_index in range(intent_count):
        intent_events = [
            event for event in events if event.intent_index == intent_index
        ]
        placements = [event for event in intent_events if event.kind == "placed"]
        terminals = [
            event
            for event in intent_events
            if event.kind in {"filled", "expired", "rejected"}
        ]
        if any(event.kind == "skipped_busy" for event in intent_events):
            assert not placements and not terminals
        if placements:
            assert len(terminals) == 1, intent_events
            (placement,) = placements
            (terminal,) = terminals
            assert intent_events.index(placement) < intent_events.index(terminal)
            assert placement.bar <= terminal.bar


def _run(
    bars: list[OHLC],
    config: SimConfig,
    intents: Sequence[Intent],
    atr: float = nan,
) -> SimResult[Intent]:
    result = run(_candles(bars), intents, np.full(len(bars), atr), config)
    _assert_order_lifecycles(result.events, len(intents))
    return result


def test_long_uses_signal_spread_for_trigger_and_current_spread_for_touch() -> None:
    # Ask trigger is 105 + 2 = 107. Bid high 106 + 1 touches it.
    # Long SL stays at bid 95 and is touched there on bar 2 despite spread 4.
    result = _run(
        [_SIGNAL, (100, 106, 96, 100), (99, 102, 95, 96)],
        _config([2, 1, 4]),
        [_LONG],
    )
    (trade,) = result.trades
    (exit_,) = trade.exits
    assert (trade.fill_bar, trade.entry_price, trade.initial_stop) == (1, 107, 95)
    assert (exit_.bar, exit_.price, exit_.reason) == (2, 95, "sl")


def test_short_uses_bid_trigger_and_signal_spread_for_ask_stop() -> None:
    # Bid low 95 touches the trigger. Ask SL is 105 + 2 = 107.
    # Bar 1 ask high is 105.5 + 1 = 106.5. Bar 2 reaches 104.5 + 2.5 = 107.
    result = _run(
        [_SIGNAL, (100, 105.5, 95, 96), (102, 104.5, 98, 100)],
        _config([2, 1, 2.5]),
        [_SHORT],
    )
    (trade,) = result.trades
    (exit_,) = trade.exits
    assert (trade.fill_bar, trade.entry_price, trade.initial_stop) == (1, 95, 107)
    assert (exit_.bar, exit_.price, exit_.reason) == (2, 107, "sl")


@pytest.mark.parametrize(
    ("intent", "fill_bar", "fill"),
    [
        (_LONG, (109, 111, 105, 109), 110),
        (_SHORT, (92, 96, 91, 93), 92),
    ],
    ids=["long", "short"],
)
def test_entry_gap_fills_at_worse_open(
    intent: StopIntent, fill_bar: OHLC, fill: float
) -> None:
    # Long: ask open 109 + 1 = 110 versus trigger 105 + 2 = 107.
    # Short: bid open 92 versus trigger 95.
    result = _run([_SIGNAL, fill_bar], _config([2, 1]), [intent])
    assert result.events[-1] == OrderEvent("filled", 0, 1, fill)
    assert result.open_at_end[0].entry_price == fill


def test_stop_expires_on_next_bar_and_cannot_fill_later() -> None:
    # Trigger is 107. Bar 1 reaches only 105 + 1 = 106, bar 2 reaches 120 + 1.
    result = _run(
        [_SIGNAL, (100, 105, 96, 100), (103, 120, 98, 108)],
        _config([2, 1, 1]),
        [_LONG],
    )
    assert result.events == (OrderEvent("placed", 0, 0), OrderEvent("expired", 0, 1))
    assert result.expired_orders == 1
    assert not result.trades and not result.open_at_end


def test_stop_expires_normally_on_final_bar() -> None:
    result = _run(
        [_SIGNAL, _SIGNAL, _SIGNAL], _config([0, 0, 0]), [replace(_LONG, bar=1)]
    )
    assert result.events == (OrderEvent("placed", 0, 1), OrderEvent("expired", 0, 2))
    assert result.expired_orders == 1


def test_balance_stop_expires_pending_stop_on_last_processed_bar() -> None:
    # One lot fills at 105. The gap to 80 loses 250 against the initial 100.
    result = _run(
        [_SIGNAL, (105, 106, 104.5, 105), (80, 81, 79, 80), _SIGNAL],
        replace(_config([0, 0, 0, 0]), start_balance=100),
        [replace(_LONG, stop_level=104), replace(_LONG, bar=2)],
    )
    assert result.stopped_at_bar == 3
    assert result.final_balance == -150
    assert result.expired_orders == 0
    assert result.events == (
        OrderEvent("placed", 0, 0),
        OrderEvent("filled", 0, 1, 105),
        OrderEvent("closed", 0, 2, 80, "sl"),
        OrderEvent("placed", 1, 2),
        OrderEvent("expired", 1, 2, reason="balance_stop"),
    )


def test_end_of_data_expires_pending_limits_in_input_order() -> None:
    limit = OrderIntent(0, "long", "limit", 95, 90, 110, 120, 0.1)
    result = _run(
        [_SIGNAL, _SIGNAL],
        _config([0, 0]),
        [limit, replace(limit, bar=1), replace(limit, bar=1, limit_price=94)],
    )
    assert result.events == (
        OrderEvent("placed", 0, 0),
        OrderEvent("placed", 1, 1),
        OrderEvent("placed", 2, 1),
        OrderEvent("expired", 0, 1, reason="end_of_data"),
        OrderEvent("expired", 1, 1, reason="end_of_data"),
        OrderEvent("expired", 2, 1, reason="end_of_data"),
    )
    assert result.expired_orders == 0
    assert result.final_balance == 1200
    assert not result.trades and not result.open_at_end


def test_stop_is_never_live_on_its_signal_bar() -> None:
    # Signal high 108 + 2 exceeds 107. Bar 1 high 104 + 1 is below 107.
    result = _run(
        [(100, 108, 96, 107), _SIGNAL],
        replace(_config([2, 1]), market_fill="signal_close"),
        [_LONG],
    )
    assert result.events == (OrderEvent("placed", 0, 0), OrderEvent("expired", 0, 1))


@pytest.mark.parametrize(
    ("intent", "fill_bar", "stop"),
    [
        (_LONG, (100, 131, 95, 103), 95),
        (_SHORT, (100, 106, 70, 98), 107),
    ],
    ids=["long", "short"],
)
def test_fill_bar_stop_wins_when_target_is_also_touched(
    intent: StopIntent, fill_bar: OHLC, stop: float
) -> None:
    # Long: fill 107, R=12, TP 131 and bid SL 95 are both touched.
    # Short: fill 95, R=12, ask TP 71 and ask SL 107 are both touched.
    result = _run([_SIGNAL, fill_bar], _config([2, 1]), [intent])
    (trade,) = result.trades
    (exit_,) = trade.exits
    assert (exit_.bar, exit_.price, exit_.reason, exit_.lot) == (1, stop, "sl", 1)
    assert trade.r_multiple == -1


@pytest.mark.parametrize(
    ("intent", "fill_bar", "target"),
    [
        (_LONG, (100, 131, 96, 103), 131),
        (_SHORT, (100, 105, 70, 98), 71),
    ],
    ids=["long", "short"],
)
def test_fill_bar_target_closes_entire_position_at_its_level(
    intent: StopIntent, fill_bar: OHLC, target: float
) -> None:
    # Fill-to-SL distance is 12. Long TP = 107 + 24, short ask TP = 95 - 24.
    result = _run([_SIGNAL, fill_bar], _config([2, 1]), [intent])
    (trade,) = result.trades
    (exit_,) = trade.exits
    assert (exit_.bar, exit_.price, exit_.reason, exit_.lot) == (1, target, "tp", 1)
    assert trade.r_multiple == 2


def test_short_target_waits_for_ask_low_to_touch() -> None:
    # Short fills at 95 with SL 107, so TP is 71. Bid low 70.5
    # on bar 1 puts ask low at 71.5. Bar 2 ask low is 68 + 3 = 71.
    result = _run(
        [_SIGNAL, (100, 103, 70.5, 96), (90, 95, 68, 91)],
        _config([2, 1, 3]),
        [_SHORT],
    )
    assert result.events[-1] == OrderEvent("closed", 0, 2, 71, "tp")


@pytest.mark.parametrize(
    ("intent", "fill_bar", "target_bar", "target", "swap"),
    [
        (_LONG, (100, 106, 96, 104), (134, 135, 132, 133), 131, -3),
        (_SHORT, (100, 103, 95, 96), (64, 66, 61, 64), 71, 4),
    ],
    ids=["long", "short"],
)
def test_spread_adjusted_r_sizes_trade_and_cost_excludes_exit_spread(
    intent: StopIntent, fill_bar: OHLC, target_bar: OHLC, target: float, swap: float
) -> None:
    # R=12 includes signal spread. Risk budget 120 buys 10 units (1 lot).
    # TP fills at its level even on a favorable gap. Gross = 24 * 10 = 240.
    # Cost = 0.5 * 10 + 2 = 7. R-multiple = (240 - 7 + swap) / 120.
    costs = CostModel(
        np.array([2.0, 1.0, 3.0]), 0.5, 2, -3, 4, np.array([0, 1, 0], dtype=bool)
    )
    result = _run(
        [_SIGNAL, fill_bar, target_bar], replace(_CONFIG, costs=costs), [intent]
    )
    (trade,) = result.trades
    (exit_,) = trade.exits
    assert (trade.initial_lot, trade.risk_money, trade.swap_total) == (1, 120, swap)
    assert (exit_.price, exit_.gross_pnl, exit_.cost) == (target, 240, 7)
    assert trade.net_pnl == 233 + swap
    assert trade.r_multiple == (233 + swap) / 120


@pytest.mark.parametrize(("kind", "limit"), [("market", None), ("limit", 99)])
def test_legacy_exit_still_charges_spread(kind: EntryKind, limit: float | None) -> None:
    # Both legacy positions fill one fixed lot and hit SL 90 on bar 1.
    # Cost = (exit spread 1 + slippage 0.5) * 10 + commission 2 = 17.
    intent = OrderIntent(0, "long", kind, limit, 90, 110, 120, 0.1)
    config = replace(
        _CONFIG,
        costs=CostModel(np.array([2.0, 1.0]), 0.5, 2, 0, 0, None),
        lots=LotRules(1, None, 1, "allow"),
    )
    result = _run([_SIGNAL, (100, 101, 90, 95)], config, [intent])
    (trade,) = result.trades
    (exit_,) = trade.exits
    assert trade.entry_price == (100 if limit is None else limit)
    assert (exit_.price, exit_.reason, exit_.cost) == (90, "sl", 17)


def test_stop_ignores_breakeven_threshold() -> None:
    # Entry 107. Close 110 would arm breakeven with ATR=1 and threshold 0.
    # Bar 2 low 102 is below entry but above SL 95. High 131 reaches TP.
    config = replace(_config([2, 1, 1]), breakeven_atr_multiple=0)
    result = _run(
        [_SIGNAL, (100, 111, 96, 110), (110, 131, 102, 105)], config, [_LONG], atr=1.0
    )
    assert result.events[-1] == OrderEvent("closed", 0, 2, 131, "tp")


def test_max_hold_counts_fill_bar_and_closes_short_at_ask_close() -> None:
    # Short fills at 95 on bar 1. Ask stays between 71 and 107.
    # Age 10 is bar 10. Bid close 93 + 1 = 94, gross (95 - 94) * 10 = 10.
    result = _run(
        [_SIGNAL] + [(96, 97, 92, 93)] * 10,
        replace(_config([2] + [1] * 10), max_hold_bars=10),
        [_SHORT],
    )
    assert result.events[-1] == OrderEvent("closed", 0, 10, 94, "max_hold")
    assert result.trades[0].net_pnl == 10


def test_discard_keeps_open_snapshot_and_marks_short_at_ask_close() -> None:
    # Entry 95, ask SL 107. Bid close 96 + 1 = 97, so equity is 1200 - 20.
    # With no holding cap the position still survives beyond the parity cap of 120 bars.
    result = _run(
        [_SIGNAL] + [(100, 102, 95, 96)] * 121, _config([2] + [1] * 121), [_SHORT]
    )
    (position,) = result.open_at_end
    assert (position.entry_price, position.stop_loss, position.remaining_lot) == (
        95,
        107,
        1,
    )
    assert not position.exits and not result.trades
    assert result.final_balance == 1200
    assert result.equity[-1] == 1180
    assert result.events[-1] == OrderEvent("filled", 0, 1, 95)


def test_end_of_data_can_close_short_at_ask_close() -> None:
    # Short entry 95 and final ask close 96 + 1 = 97 leave a 20-unit loss.
    config = replace(_config([2, 1]), end_of_data="close_at_last_close")
    result = _run([_SIGNAL, (100, 102, 95, 96)], config, [_SHORT])
    assert result.open_at_end == ()
    assert result.final_balance == 1180
    assert result.events[-1] == OrderEvent("closed", 0, 1, 97, "end_of_data")


def test_max_open_skips_intents_while_order_or_position_is_live() -> None:
    # Index 1 arrives while index 0 is pending. Index 2 arrives after fill
    # at 107 with SL 95 and target 131 both untouched.
    result = _run(
        [_SIGNAL, (100, 106, 96, 100), _SIGNAL],
        replace(_config([2, 1, 1]), max_open=1),
        [_LONG, _SHORT, replace(_SHORT, bar=1)],
    )
    assert result.skipped_by_max_open == 2
    assert result.events == (
        OrderEvent("placed", 0, 0),
        OrderEvent("skipped_busy", 1, 0),
        OrderEvent("filled", 0, 1, 107),
        OrderEvent("skipped_busy", 2, 1),
    )


def test_full_lifecycle_keeps_input_index_after_ignored_intent() -> None:
    # Index 0 is pre-start. Index 1 places at bar 1 and opens at ask 107
    # on bar 2, then reaches its bid target 131 on that same bar.
    result = _run(
        [_SIGNAL, _SIGNAL, (100, 131, 96, 105)],
        replace(_config([0, 2, 1]), start_bar=1),
        [_SHORT, replace(_LONG, bar=1)],
    )
    assert result.ignored_intents == 1
    assert result.events == (
        OrderEvent("placed", 1, 1),
        OrderEvent("filled", 1, 2, 107),
        OrderEvent("closed", 1, 2, 131, "tp"),
    )


def test_legacy_nonpositive_risk_rejection_emits_reason() -> None:
    # A market fill at 100 equals its SL of 100, so R is zero.
    intent = OrderIntent(0, "long", "market", None, 100, 110, 120, 0.1)
    result = _run([_SIGNAL, _SIGNAL], _config([2, 1]), [intent])
    assert result.rejected_at_fill == 1
    assert result.events == (
        OrderEvent("placed", 0, 0),
        OrderEvent("rejected", 0, 1, reason="nonpositive_risk"),
    )
    assert not result.trades and not result.open_at_end


def test_stop_rejects_a_target_that_overflows() -> None:
    # R is 107 - 95 = 12. Finite k=1e308 makes the target nonfinite.
    result = _run(
        [_SIGNAL, (100, 106, 96, 100)],
        _config([2, 1]),
        [replace(_LONG, target_multiple=1e308)],
    )
    assert result.rejected_at_fill == 1
    assert result.events == (
        OrderEvent("placed", 0, 0),
        OrderEvent("rejected", 0, 1, reason="nonfinite_geometry"),
    )
    assert not result.trades and not result.open_at_end


def test_cost_stress_rebuilds_signal_spread_levels_from_same_intent() -> None:
    # Base trigger 105 + 2 = 107 touches at 106 + 1. Doubled trigger
    # is 105 + 4 = 109, beyond ask high 106 + 2 = 108. Bid high 107
    # would touch 109 under double spread. Base TP at 131 closes the trade.
    bars = [_SIGNAL, (100, 106, 96, 100), (100, 131, 96, 105)]
    config = _config([2, 1, 1])
    result = cost_stress(_candles(bars), [_LONG], np.full(3, nan), config)
    assert (result.base.n, result.stressed.n) == (1, 0)
    assert result.base.expectancy_r == 2
    stressed = replace(config, costs=stressed_costs(config.costs))
    assert _run(bars, stressed, [_LONG]).events[-1] == OrderEvent("expired", 0, 1)
    bars[1] = (100, 107, 96, 100)
    assert _run(bars, stressed, [_LONG]).events[-1] == OrderEvent("filled", 0, 1, 109)


@pytest.mark.parametrize(
    ("intent", "entry", "stop", "multiple", "message"),
    [
        (_LONG, inf, 95, 2, "non-finite"),
        (_SHORT, 95, nan, 2, "non-finite"),
        (_LONG, 95, 95, 2, "invalid long"),
        (_LONG, 94, 95, 2, "invalid long"),
        (_SHORT, 106, 105, 2, "invalid short"),
        (_LONG, 105, 95, 0, "target_multiple"),
        (_SHORT, 95, 105, -1, "target_multiple"),
        (_LONG, 105, 95, inf, "target_multiple"),
    ],
)
def test_invalid_stop_geometry_raises_value_error(
    intent: StopIntent, entry: float, stop: float, multiple: float, message: str
) -> None:
    # Valid long levels obey 105 > 95. Valid short levels obey 95 < 105.
    # Every case violates finite levels, strict direction, or finite k > 0.
    with pytest.raises(ValueError, match=message):
        replace(intent, entry_level=entry, stop_level=stop, target_multiple=multiple)


@pytest.mark.parametrize("bar", [-1, 1, 2, 0.5])
def test_invalid_stop_signal_index_raises_value_error(bar: int) -> None:
    # Two bars permit only signal index 0, with one following bar to fill.
    with pytest.raises(ValueError, match="intent bar"):
        _run([_SIGNAL, _SIGNAL], _config([2, 1]), [replace(_LONG, bar=bar)])


@pytest.mark.parametrize(("gap_fill", "price"), [("at_open", 108), ("at_level", 107)])
def test_short_stop_gap_compares_ask_open_to_ask_sl(
    gap_fill: Literal["at_open", "at_level"], price: float
) -> None:
    # SL = 105 + 2 = 107. Bar 2 opens at bid 105, but ask 105 + 3
    # = 108 gaps through 107. at_level still exits at 107.
    config = replace(_config([2, 1, 3]), gap_fill=gap_fill)
    result = _run([_SIGNAL, (100, 102, 95, 98), (105, 106, 100, 103)], config, [_SHORT])
    assert result.events[-1] == OrderEvent("closed", 0, 2, price, "sl")
