"""Verify R12 order lifecycle and quote-level execution on hand-worked bars."""

from collections.abc import Sequence
from dataclasses import FrozenInstanceError, dataclass, replace
from math import inf, nan, nextafter
from typing import Literal, TypedDict

import numpy as np
import pytest
from engine.cards import card_costs, card_sim_config
from engine.data import Candles
from engine.sim import (
    CardEntryKind,
    CardIntent,
    CostModel,
    Direction,
    OrderEvent,
    SimConfig,
    SimResult,
    StopIntent,
    TradeRecord,
    run,
    run_policy,
)

type OHLC = tuple[float, float, float, float]
type CloseReason = Literal["sl", "tp", "max_hold", "end_of_data"]

_SIGNAL: OHLC = (100, 101, 99, 100.5)
_LONG_TP: OHLC = (104.4, 105, 104, 104.4)
_SHORT_TP: OHLC = (95, 95.5, 94.5, 95)
_PRESET = card_sim_config(CostModel(0.30, 0.15, 0, 0, 0, None))
_REVIEW_SIGNAL: OHLC = (1980, 1980, 1980, 1980)
_REVIEW_LIMIT_BAR: OHLC = (1980.50, 1980.80, 1980.13, 1980.50)
_REVIEW_STOP_BAR: OHLC = (1980, 1980.08, 1979.90, 1980)
_REVIEW_CONFIG = replace(
    _PRESET,
    sizing_balance=None,
    lots=replace(_PRESET.lots, min_lot=0.5, lot_step=None, max_lot=0.5),
    market_fill="signal_close",
    max_hold_bars=1,
    end_of_data="close_at_last_close",
)
_TARGET_REVIEW_SIGNAL: OHLC = (100, 100, 100, 100)
_TARGET_REVIEW_CONFIG = replace(_REVIEW_CONFIG, max_hold_bars=2)


@dataclass(frozen=True)
class _Expected:
    fill: tuple[int, float]
    exit: tuple[int, float, CloseReason]
    price_r: float
    net_r: float


class _IntentOverrides(TypedDict, total=False):
    direction: Direction
    kind: CardEntryKind
    entry_level: float | None
    stop_level: float
    risk_fraction: float
    target_price: float | None
    target_multiple: float | None


def _candles(bars: list[OHLC], minutes: list[int] | None = None) -> Candles:
    timestamps = np.arange(len(bars)) if minutes is None else np.asarray(minutes)
    open_, high, low, close = np.asarray(bars, dtype=np.float64).T
    return Candles(
        timestamps.astype("datetime64[m]"),
        open_,
        high,
        low,
        close,
        np.ones(len(bars)),
        "unknown",
        None,
        "synthetic",
    )


def _intent(side: Direction, kind: CardEntryKind = "limit") -> CardIntent:
    stop, target = (98, 104) if side == "long" else (102, 96)
    entry = None if kind == "market" else 100
    return CardIntent(0, side, kind, entry, stop, 0.01, target_price=target)


def _run(
    intent: CardIntent, bars: list[OHLC], config: SimConfig = _PRESET
) -> SimResult[CardIntent]:
    candles = _candles([_SIGNAL, *bars])
    return run(candles, [intent], np.ones(len(candles.ts)), config)


def _assert_execution(
    result: SimResult[CardIntent], expected: _Expected
) -> TradeRecord[CardIntent]:
    (trade,) = result.trades
    (exit_,) = trade.exits
    price_r = abs(trade.entry_price - trade.initial_stop)
    assert trade.fill_bar == expected.fill[0]
    assert trade.entry_price == pytest.approx(expected.fill[1], rel=0, abs=1e-12)
    assert (exit_.bar, exit_.reason) == (expected.exit[0], expected.exit[2])
    assert exit_.price == pytest.approx(expected.exit[1], rel=0, abs=1e-12)
    assert price_r == pytest.approx(expected.price_r, rel=0, abs=1e-12)
    assert trade.r_multiple == pytest.approx(expected.net_r, rel=0, abs=1e-12)
    assert exit_.lot == trade.initial_lot
    assert result.events == (
        OrderEvent("placed", 0, trade.intent.bar, setup_id=0),
        OrderEvent("filled", 0, trade.fill_bar, trade.entry_price, setup_id=0),
        OrderEvent("closed", 0, exit_.bar, exit_.price, exit_.reason, setup_id=0),
    )
    print(
        f"VALUES | {trade.intent.direction} | expected {expected.fill}, "
        f"{expected.exit}, R={expected.price_r}, net R={expected.net_r:.16g} | "
        f"engine {(trade.fill_bar, trade.entry_price)}, "
        f"{(exit_.bar, exit_.price, exit_.reason)}, R={price_r:.16g}, "
        f"net R={trade.r_multiple:.16g} | pass"
    )
    return trade


def _assert_expired(result: SimResult[CardIntent], side: Direction, row: int) -> None:
    assert result.events == (
        OrderEvent("placed", 0, 0, setup_id=0),
        OrderEvent("expired", 0, row, setup_id=0),
    )
    assert result.expired_orders == 1
    assert result.trades == ()
    assert result.open_at_end == ()
    print(
        f"VALUES | {side} | expected expired {row} | engine {result.events[-1]} | pass"
    )


@pytest.mark.parametrize(
    ("side", "touch_bar", "target_bar", "target"),
    [
        ("long", (100, 100.5, 99.70, 100), _LONG_TP, 104),
        ("short", (99.5, 100, 99, 99.5), _SHORT_TP, 96),
    ],
    ids=["long", "short"],
)
def test_limit_touches_at_equality(
    side: Direction, touch_bar: OHLC, target_bar: OHLC, target: float
) -> None:
    result = _run(_intent(side), [touch_bar, target_bar])
    # Both targets gap favorably and close at the submitted level.
    _assert_execution(result, _Expected((1, 100), (2, target, "tp"), 2, 1.925))


def test_numpy_buy_limit_fills_at_its_canonical_tick() -> None:
    entry = np.float64(float.fromhex("0x1.00633d2b36ebcp+25"))
    intent = CardIntent(
        0, "long", "limit", entry, 33_605_240, 0.01, target_price=33_605_250
    )
    candles = _candles(
        [
            (33_605_244, 33_605_245, 33_605_243, 33_605_244),
            (33_605_244, 33_605_245, 33_605_241, 33_605_244),
        ]
    )
    config = replace(_REVIEW_CONFIG, digits=8)
    result = run(candles, [intent], np.ones(len(candles.ts)), config)
    (trade,) = result.trades
    assert trade.fill_bar == 1
    assert trade.entry_price == 33_605_242.33761355
    assert trade.intent.entry_level is entry


@pytest.mark.parametrize(
    ("side", "bar"),
    [
        ("long", (100, 100.5, 99.700000001, 100)),
        ("short", (99.5, 99.999999999, 99, 99.5)),
    ],
    ids=["long", "short"],
)
def test_limit_misses_by_one_billionth(side: Direction, bar: OHLC) -> None:
    config = replace(_PRESET, digits=9)
    result = _run(_intent(side), [bar], config)
    _assert_expired(result, side, 1)


@pytest.mark.parametrize(
    ("side", "gap_bar", "target_bar", "target"),
    [
        ("long", (99, 100, 98.5, 99.5), _LONG_TP, 104),
        ("short", (101, 101.5, 100.5, 101), _SHORT_TP, 96),
    ],
    ids=["long", "short"],
)
def test_limit_gap_fills_at_limit(
    side: Direction, gap_bar: OHLC, target_bar: OHLC, target: float
) -> None:
    result = _run(_intent(side), [gap_bar, target_bar])
    _assert_execution(result, _Expected((1, 100), (2, target, "tp"), 2, 1.925))


@pytest.mark.parametrize(
    ("side", "gap_bar", "target_bar", "prices"),
    [
        ("long", (101.7, 102.5, 101.5, 102), (109, 110, 108, 109), (102, 110)),
        ("short", (98, 98.5, 97.5, 98), (91, 92, 89.70, 91), (98, 90)),
    ],
    ids=["long", "short"],
)
def test_stop_gap_uses_worse_open_for_fixed_multiple(
    side: Direction, gap_bar: OHLC, target_bar: OHLC, prices: tuple[float, float]
) -> None:
    entry, target = prices
    intent = replace(_intent(side, "stop"), target_price=None, target_multiple=2)
    # The gap makes initial R four. Resolving 2R at the trigger would give 104/96.
    result = _run(intent, [gap_bar, target_bar])
    _assert_execution(result, _Expected((1, entry), (2, target, "tp"), 4, 1.9625))
    assert result.trades[0].intent.target_multiple == 2


@pytest.mark.parametrize(
    ("side", "gap_bar", "target_bar", "prices"),
    [
        ("long", (101.7, 102.5, 101.5, 102), (105.5, 106, 105, 105.5), (102, 105)),
        ("short", (98, 98.5, 97.5, 98), (94, 94.5, 93.5, 94), (98, 95)),
    ],
    ids=["long", "short"],
)
def test_absolute_target_stays_at_submission_price(
    side: Direction, gap_bar: OHLC, target_bar: OHLC, prices: tuple[float, float]
) -> None:
    entry, target = prices
    intent = replace(_intent(side, "stop"), target_price=target)
    result = _run(intent, [gap_bar, target_bar])
    _assert_execution(result, _Expected((1, entry), (2, target, "tp"), 4, 0.7125))


@pytest.mark.parametrize("window", [1, 2], ids=["expired", "filled"])
@pytest.mark.parametrize(
    ("side", "resting_bars", "target"),
    [
        ("long", [(99, 99.6, 98.5, 99), (99, 99.70, 98.5, 99), _LONG_TP], 104),
        ("short", [(101, 101.5, 100.1, 101), (101, 101.5, 100, 101), _SHORT_TP], 96),
    ],
    ids=["long", "short"],
)
def test_stop_uses_configured_pending_rows(
    side: Direction, resting_bars: list[OHLC], target: float, window: int
) -> None:
    result = _run(
        _intent(side, "stop"), resting_bars, replace(_PRESET, max_pending_bars=window)
    )
    if window == 1:
        _assert_expired(result, side, 1)
        return
    _assert_execution(result, _Expected((2, 100), (3, target, "tp"), 2, 1.925))


@pytest.mark.parametrize(
    ("kind", "side", "bar", "expected"),
    [
        (
            "limit",
            "long",
            (100, 104, 98, 100),
            _Expected((1, 100), (1, 98, "sl"), 2, -1.075),
        ),
        (
            "limit",
            "short",
            (100, 101.70, 95.70, 100),
            _Expected((1, 100), (1, 102, "sl"), 2, -1.075),
        ),
        (
            "stop",
            "long",
            (99.5, 104, 98, 100),
            _Expected((1, 100), (1, 98, "sl"), 2, -1.075),
        ),
        (
            "stop",
            "short",
            (100.5, 101.70, 95.70, 100),
            _Expected((1, 100), (1, 102, "sl"), 2, -1.075),
        ),
        (
            "market",
            "long",
            (100, 104, 98, 100),
            _Expected((1, 100.30), (1, 98, "sl"), 2.30, -2.45 / 2.30),
        ),
        (
            "market",
            "short",
            (100, 101.70, 95.70, 100),
            _Expected((1, 100), (1, 102, "sl"), 2, -1.075),
        ),
    ],
    ids=[
        "limit-long",
        "limit-short",
        "stop-long",
        "stop-short",
        "market-long",
        "market-short",
    ],
)
def test_stop_wins_when_both_exits_touch_fill_bar(
    kind: CardEntryKind, side: Direction, bar: OHLC, expected: _Expected
) -> None:
    result = _run(_intent(side, kind), [bar])
    _assert_execution(result, expected)


@pytest.mark.parametrize(
    ("side", "bar", "stop"),
    [
        ("long", (97, 100, 96, 99), 98),
        ("short", (103, 104, 100, 103), 102),
    ],
    ids=["long", "short"],
)
def test_limit_through_stop_is_filled_loss(
    side: Direction, bar: OHLC, stop: float
) -> None:
    result = _run(_intent(side), [bar])
    # The 50 units lose 2.00 each at SL, plus 0.15 each in exit slippage.
    trade = _assert_execution(result, _Expected((1, 100), (1, stop, "sl"), 2, -1.075))
    (exit_,) = trade.exits
    assert trade.initial_lot == 0.50
    assert exit_.gross_pnl == -100
    assert exit_.cost == 7.50


@pytest.mark.parametrize(
    ("side", "bars", "exit_quote", "net_r"),
    [
        ("long", [(100, 100.5, 99.70, 100), (97, 100, 96, 99)], 97, -1.575),
        ("short", [(99.5, 100, 99, 99.5), (103, 104, 100, 103)], 103.30, -1.725),
    ],
    ids=["long", "short"],
)
def test_limit_stop_gap_on_next_row_exits_at_open(
    side: Direction, bars: list[OHLC], exit_quote: float, net_r: float
) -> None:
    result = _run(_intent(side), bars)
    _assert_execution(result, _Expected((1, 100), (2, exit_quote, "sl"), 2, net_r))


@pytest.mark.parametrize(
    ("side", "levels", "target_bar"),
    [
        ("long", (100.30, 98.30, 104.30), (104.5, 105, 104, 104.5)),
        ("short", (100, 102, 96), _SHORT_TP),
    ],
    ids=["long", "short"],
)
def test_market_uses_next_observed_executable_open(
    side: Direction, levels: tuple[float, float, float], target_bar: OHLC
) -> None:
    fill, stop, target = levels
    intent = replace(_intent(side, "market"), stop_level=stop, target_price=target)
    bars = _candles([_SIGNAL, (100, 101, 99, 100), target_bar], [0, 180, 240])
    config = replace(_PRESET, market_fill="signal_close")
    result = run(bars, [intent], np.ones(3), config)
    _assert_execution(result, _Expected((1, fill), (2, target, "tp"), 2, 1.925))


@pytest.mark.parametrize("case", range(4), ids=["at-sl", "past-sl", "at-tp", "past-tp"])
@pytest.mark.parametrize(
    ("side", "prices"),
    [
        ("long", (97.70, 97.6, 103.70, 103.8)),
        ("short", (102, 102.1, 96, 95.9)),
    ],
    ids=["long", "short"],
)
def test_market_gap_rejects_at_or_through_sl_or_target(
    side: Direction, prices: tuple[float, ...], case: int
) -> None:
    bid = prices[case]
    result = _run(_intent(side, "market"), [(bid, bid, bid, bid)])
    _assert_rejected(result, "gap_invalid", side)


@pytest.mark.parametrize("case", [0, 1], ids=["at-tp", "past-tp"])
@pytest.mark.parametrize(
    ("side", "prices"),
    [("long", (103.70, 103.8)), ("short", (96, 95.9))],
    ids=["long", "short"],
)
def test_stop_gap_rejects_at_or_through_absolute_target(
    side: Direction, prices: tuple[float, float], case: int
) -> None:
    bid = prices[case]
    result = _run(_intent(side, "stop"), [(bid, bid, bid, bid)])
    _assert_rejected(result, "gap_invalid", side)


@pytest.mark.parametrize(
    ("stop", "multiple"), [(-1e308, 2), (98, 1e308)], ids=["risk", "target"]
)
def test_nonfinite_fill_geometry_is_rejected(stop: float, multiple: float) -> None:
    intent = CardIntent(0, "long", "market", None, stop, 0.01, target_multiple=multiple)
    result = _run(intent, [(100, 100, 100, 100)])
    _assert_rejected(result, "nonfinite_geometry", "long")


def _assert_rejected(
    result: SimResult[CardIntent],
    reason: Literal["gap_invalid", "nonfinite_geometry"],
    side: Direction,
) -> None:
    assert result.events == (
        OrderEvent("placed", 0, 0, setup_id=0),
        OrderEvent("rejected", 0, 1, reason=reason, setup_id=0),
    )
    assert result.rejected_at_fill == 1
    assert result.trades == ()
    assert result.open_at_end == ()
    assert result.final_balance == _PRESET.start_balance
    print(f"VALUES | {side} | expected {reason} 1 | engine {result.events[-1]} | pass")


def test_buy_limit_waits_for_the_rounded_ask_touch() -> None:
    intent = CardIntent(0, "long", "limit", 1980.013, 1979.505, 0.01, target_price=1981)
    bars: list[OHLC] = [(1980, 1980.10, 1979.73, 1980), (1980, 1980.10, 1979.72, 1980)]
    result = _run(intent, bars, replace(_PRESET, max_pending_bars=2))
    assert result.events == (
        OrderEvent("placed", 0, 0, setup_id=0),
        OrderEvent("filled", 0, 2, 1980.02, setup_id=0),
    )
    (position,) = result.open_at_end
    assert position.intent is intent
    assert position.intent.entry_level == 1980.013
    assert position.intent.stop_level == 1979.505
    assert (position.entry_price, position.stop_loss) == (1980.02, 1979.50)


def test_sell_limit_and_absolute_target_round_down() -> None:
    intent = CardIntent(
        0, "short", "limit", 1980.013, 1981, 0.01, target_price=1979.505
    )
    result = _run(
        intent, [(1980, 1980.01, 1979.30, 1980), (1979.30, 1980, 1979.20, 1979.30)]
    )
    (trade,) = result.trades
    assert trade.intent is intent
    assert trade.intent.target_price == 1979.505
    assert trade.entry_price == 1980.01
    assert trade.exits[0].price == 1979.50
    assert result.events == (
        OrderEvent("placed", 0, 0, setup_id=0),
        OrderEvent("filled", 0, 1, 1980.01, setup_id=0),
        OrderEvent("closed", 0, 2, 1979.50, "tp", setup_id=0),
    )


def test_long_absolute_target_rounds_up() -> None:
    intent = CardIntent(
        0, "long", "market", None, 1979.505, 0.01, target_price=1980.505
    )
    result = _run(
        intent, [(1980, 1980.50, 1979.90, 1980), (1980, 1980.51, 1979.90, 1980)]
    )
    (trade,) = result.trades
    assert trade.initial_stop == 1979.50
    assert trade.exits[0].price == 1980.51
    assert result.events[-1] == OrderEvent("closed", 0, 2, 1980.51, "tp", setup_id=0)


@pytest.mark.parametrize(
    ("side", "target", "bars", "stop"),
    [
        (
            "long",
            1981,
            [(1979.90, 1980, 1979.51, 1979.90), (1979.90, 1980, 1979.50, 1979.90)],
            1979.50,
        ),
        (
            "short",
            1978,
            [(1979.10, 1979.20, 1979, 1979.10), (1979.10, 1979.21, 1979, 1979.10)],
            1979.51,
        ),
    ],
)
def test_stop_loss_uses_rounded_level_on_executable_side(
    side: Direction, target: float, bars: list[OHLC], stop: float
) -> None:
    intent = CardIntent(0, side, "market", None, 1979.505, 0.01, target_price=target)
    result = _run(intent, bars)
    (trade,) = result.trades
    assert trade.initial_stop == stop
    assert trade.exits[0].price == stop
    assert result.events[-1] == OrderEvent("closed", 0, 2, stop, "sl", setup_id=0)


@pytest.mark.parametrize(
    ("side", "stop", "bars", "target"),
    [
        ("long", 99.995, [(100, 100.01, 100, 100), (100, 100.02, 100, 100)], 100.02),
        ("short", 100.005, [(100, 100, 99.99, 100), (100, 100, 99.98, 100)], 99.98),
    ],
)
def test_fractional_r_target_rounds_after_using_rounded_stop(
    side: Direction, stop: float, bars: list[OHLC], target: float
) -> None:
    config = replace(_PRESET, costs=replace(_PRESET.costs, spread=0))
    intent = CardIntent(0, side, "market", None, stop, 0.01, target_multiple=1.5)
    result = _run(intent, bars, config)
    (trade,) = result.trades
    assert trade.exits[0].price == target
    assert result.events[-1] == OrderEvent("closed", 0, 2, target, "tp", setup_id=0)


def test_rounded_limit_fill_at_target_is_gap_invalid() -> None:
    intent = CardIntent(
        0, "long", "limit", 1980.013, 1979.50, 0.01, target_price=1980.02
    )
    result = _run(intent, [(1980, 1980.10, 1979.71, 1980)])
    _assert_rejected(result, "gap_invalid", "long")


def _run_review_case(
    intent: CardIntent,
    bar: OHLC,
    spread: float,
    *,
    config: SimConfig = _REVIEW_CONFIG,
    signal_bar: OHLC = _REVIEW_SIGNAL,
) -> SimResult[CardIntent]:
    candles = _candles([signal_bar, bar], minutes=[0, 180])
    costs = CostModel(
        np.asarray([0.75, spread]),
        0,
        0,
        np.zeros(2),
        np.zeros(2),
        np.zeros(2, dtype=np.bool_),
    )
    return run(candles, [intent], np.ones(2), replace(config, costs=costs))


@pytest.mark.parametrize(
    ("intent", "bar", "spread", "expected"),
    [
        (
            CardIntent(0, "long", "limit", 1980.28, 1978, 0.01, target_price=1983),
            _REVIEW_LIMIT_BAR,
            0.15,
            _Expected((1, 1980.28), (1, 1980.50, "max_hold"), 2.28, 0.22 / 2.28),
        ),
        (
            CardIntent(0, "long", "stop", 1980.38, 1978, 0.01, target_price=1983),
            _REVIEW_STOP_BAR,
            0.30,
            _Expected((1, 1980.38), (1, 1980, "max_hold"), 2.38, -0.38 / 2.38),
        ),
        (
            CardIntent(0, "short", "market", None, 1980.38, 0.01, target_price=1978),
            _REVIEW_STOP_BAR,
            0.30,
            _Expected((1, 1980), (1, 1980.38, "sl"), 0.38, -1),
        ),
        (
            CardIntent(0, "short", "market", None, 1983, 0.01, target_price=1980.28),
            _REVIEW_LIMIT_BAR,
            0.15,
            _Expected((1, 1980.50), (1, 1980.28, "tp"), 2.50, 0.088),
        ),
    ],
    ids=["6000-long-limit", "6001-long-stop", "6002-short-sl", "6003-short-tp"],
)
def test_review_price_grid_touches(
    intent: CardIntent, bar: OHLC, spread: float, expected: _Expected
) -> None:
    result = _run_review_case(intent, bar, spread)
    trade = _assert_execution(result, expected)
    assert trade.entry_price == expected.fill[1]
    assert trade.exits[0].price == expected.exit[1]
    assert trade.initial_lot == 0.5


@pytest.mark.parametrize(
    ("intent", "bid", "spread"),
    [
        (
            CardIntent(0, "long", "market", None, 1980.28, 0.01, target_price=1983),
            1980.13,
            0.15,
        ),
        (
            CardIntent(0, "long", "stop", 1979, 1978, 0.01, target_price=1980.38),
            1980.08,
            0.30,
        ),
    ],
    ids=["6004-market-at-sl", "6005-stop-at-tp"],
)
def test_review_price_grid_rejects_gaps(
    intent: CardIntent, bid: float, spread: float
) -> None:
    result = _run_review_case(intent, (bid, bid, bid, bid), spread)
    _assert_rejected(result, "gap_invalid", "long")


def test_review_case_6009_rejects_nonfinite_realized_money_risk() -> None:
    intent = CardIntent(0, "long", "market", None, -1e308, 0.01, target_price=2000)
    config = replace(
        _REVIEW_CONFIG,
        contract_size=1,
        lots=replace(_REVIEW_CONFIG.lots, min_lot=4, max_lot=4),
    )
    result = _run_review_case(intent, _REVIEW_SIGNAL, 0, config=config)
    _assert_rejected(result, "nonfinite_geometry", "long")


@pytest.mark.parametrize(
    ("side", "stop", "bar", "grid_target"),
    [
        ("long", 99.82, (99.85, 100.36, 99.84, 100.10), 100.36),
        ("short", 100.18, (100, 100.01, 99.49, 99.84), 99.64),
    ],
    ids=["8410-long", "8411-short"],
)
def test_review_derived_target_touches_grid_quote(
    side: Direction, stop: float, bar: OHLC, grid_target: float
) -> None:
    intent = CardIntent(0, side, "market", None, stop, 0.01, target_multiple=2)
    result = _run_review_case(
        intent,
        bar,
        0.15,
        config=_TARGET_REVIEW_CONFIG,
        signal_bar=_TARGET_REVIEW_SIGNAL,
    )
    trade = _assert_execution(
        result, _Expected((1, 100), (1, grid_target, "tp"), 0.18, 2)
    )
    assert trade.exits[0].price == grid_target
    assert trade.initial_lot == 0.5
    assert result.final_balance == pytest.approx(10018, rel=0, abs=1e-9)


@pytest.mark.parametrize(
    ("side", "stop", "bar", "target", "expected"),
    [
        (
            "long",
            99.82,
            (99.85, 100.36, 99.84, 100.10),
            100.37,
            _Expected((1, 100), (1, 100.10, "end_of_data"), 0.18, 0.10 / 0.18),
        ),
        (
            "short",
            100.18,
            (100, 100.01, 99.49, 99.84),
            99.63,
            _Expected((1, 100), (1, 99.99, "end_of_data"), 0.18, 0.01 / 0.18),
        ),
    ],
    ids=["long", "short"],
)
def test_card_target_one_point_past_quote_misses(
    side: Direction, stop: float, bar: OHLC, target: float, expected: _Expected
) -> None:
    intent = CardIntent(0, side, "market", None, stop, 0.01, target_price=target)
    result = _run_review_case(
        intent,
        bar,
        0.15,
        config=_TARGET_REVIEW_CONFIG,
        signal_bar=_TARGET_REVIEW_SIGNAL,
    )
    _assert_execution(result, expected)


def test_card_like_long_sl_touches_grid_quote_without_open_gap() -> None:
    stop = 99.82000000000001
    intent = CardIntent(0, "long", "market", None, stop, 0.01, target_price=101)
    result = _run_review_case(intent, (99.82, 99.98, 99.82, 99.85), 0.15)
    grid_stop = 99.82
    trade = _assert_execution(
        result, _Expected((1, 99.97), (1, grid_stop, "sl"), 0.15, -1)
    )
    assert trade.exits[0].price == grid_stop


@pytest.mark.parametrize(
    ("intent", "bid"),
    [
        (
            CardIntent(
                0, "long", "market", None, nextafter(100, -inf), 0.01, target_price=102
            ),
            99.85,
        ),
        (
            CardIntent(
                0, "short", "market", None, 102, 0.01, target_price=nextafter(100, -inf)
            ),
            100,
        ),
    ],
    ids=["long-at-sl", "short-at-tp"],
)
def test_market_gap_invalid_at_binary64_noisy_equality(
    intent: CardIntent, bid: float
) -> None:
    result = _run_review_case(intent, (bid,) * 4, 0.15)
    _assert_rejected(result, "gap_invalid", intent.direction)


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        (878.31, _Expected((1, 878.30), (1, 878.31, "tp"), 1.30, 0.01 / 1.30)),
        (878.32, _Expected((1, 878.30), (1, 878, "max_hold"), 1.30, -0.30 / 1.30)),
        (
            nextafter(878.31, inf),
            _Expected((1, 878.30), (1, 878.31, "tp"), 1.30, 0.01 / 1.30),
        ),
    ],
    ids=["decimal-touch", "one-point-miss", "unrounded-level"],
)
def test_long_target_compares_normalized_bid(
    target: float, expected: _Expected
) -> None:
    intent = CardIntent(0, "long", "market", None, 877, 0.01, target_price=target)
    # The adjacent float preserves the artifact after parsing into binary64.
    high = nextafter(878.31, -inf)
    result = _run_review_case(intent, (878, high, 877.90, 878), 0.30)
    trade = _assert_execution(result, expected)
    assert trade.exits[0].price == expected.exit[1]


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        (882.94, _Expected((1, 882.94), (1, 883.24, "max_hold"), 1.06, -0.30 / 1.06)),
        (882.93, None),
    ],
    ids=["decimal-touch", "one-point-miss"],
)
def test_short_stop_compares_normalized_bid(
    entry: float, expected: _Expected | None
) -> None:
    intent = CardIntent(0, "short", "stop", entry, 884, 0.01, target_price=881)
    bid = nextafter(882.94, inf)
    result = _run_review_case(intent, (bid, bid, bid, bid), 0.30)
    if expected is None:
        _assert_expired(result, "short", 1)
        return
    trade = _assert_execution(result, expected)
    assert trade.entry_price == expected.fill[1]
    assert trade.exits[0].price == expected.exit[1]


def test_legacy_stop_uses_raw_quotes_with_card_grid_configured() -> None:
    candles = _candles([_SIGNAL, (100, 100, 100, 100), (100, 100.001, 100, 100.001)])
    intent = StopIntent(0, "short", 100, 102, 2, 0.01)
    config = replace(_PRESET, end_of_data="close_at_last_close")
    legacy_config = replace(config, digits=None)
    with_grid = run(candles, [intent], np.ones(3), config)
    without_grid = run(candles, [intent], np.ones(3), legacy_config)
    assert replace(with_grid, config=legacy_config) == without_grid
    assert with_grid.trades[0].exits[0].price == 100.001 + 0.30


def test_legacy_stop_preserves_off_grid_trigger_with_card_grid_configured() -> None:
    candles = _candles([_SIGNAL, (100, 101, 99, 100), (101, 102.1, 100, 101)])
    intent = StopIntent(0, "short", 99.505, 102.005, 2, 0.01)
    config = replace(_PRESET, digits=2, costs=replace(_PRESET.costs, spread=0.0))

    result = run(candles, [intent], np.ones(3), config)

    (trade,) = result.trades
    (exit_,) = trade.exits
    assert trade.fill_bar == 1
    assert (trade.entry_price, trade.initial_stop) == (99.505, 102.005)
    assert (exit_.bar, exit_.reason, exit_.price) == (2, "sl", 102.005)


@pytest.mark.parametrize(
    ("side", "bars", "spread", "expected"),
    [
        (
            "long",
            [(100, 101, 99.5, 100), (100, 101, 99.5, 100), _LONG_TP],
            [1.2, 0.6, 0.5, 0.9],
            _Expected((2, 100), (3, 104, "tp"), 2, 1.925),
        ),
        (
            "short",
            [(99.5, 100, 99, 99.5), (96, 96.1, 95.9, 96), (96, 96.1, 95.9, 96)],
            [1.2, 0.2, 0.2, 0.1],
            _Expected((1, 100), (3, 96, "tp"), 2, 1.925),
        ),
    ],
    ids=["long-ask-entry", "short-ask-exit"],
)
def test_ask_touch_uses_evaluated_row_spread(
    side: Direction, bars: list[OHLC], spread: list[float], expected: _Expected
) -> None:
    costs = replace(_PRESET.costs, spread=np.asarray(spread))
    config = replace(_PRESET, costs=costs, max_pending_bars=2)
    # The earlier bid extremum is identical, but its ask quote misses by 0.10.
    result = _run(_intent(side), bars, config)
    _assert_execution(result, expected)


@pytest.mark.parametrize(
    ("side", "levels", "target_bar", "swap"),
    [
        (
            "long",
            (100.30, 98.30, 104.30),
            (104.5, 105, 104, 104.5),
            -0.075 * 100 * 50 * 3 / 365,
        ),
        ("short", (100, 102, 96), _SHORT_TP, 0.0),
    ],
    ids=["long", "short"],
)
def test_cost_components_reconcile_with_one_embedded_spread(
    side: Direction, levels: tuple[float, float, float], target_bar: OHLC, swap: float
) -> None:
    fill, stop, target = levels
    candles = _candles([_SIGNAL, (100, 101, 99, 100), target_bar])
    dates = np.asarray(
        ["2026-12-02", "2026-12-02", "2026-12-03"], dtype="datetime64[D]"
    )
    config = card_sim_config(card_costs(candles, dates))
    intent = replace(_intent(side, "market"), stop_level=stop, target_price=target)
    result = run(candles, [intent], np.ones(3), config)
    # 4.30 bid-equivalent move over 50 units, less entry/exit spread on one side.
    price_pnl = 4.30 * 50 - 0.30 * 50
    exit_cost = 0.15 * 50
    net_r = (price_pnl - exit_cost + swap) / (2.00 * 50)
    trade = _assert_execution(result, _Expected((1, fill), (2, target, "tp"), 2, net_r))
    (exit_,) = trade.exits
    assert trade.initial_lot == 0.50
    assert trade.risk_money == pytest.approx(100, rel=0, abs=1e-12)
    assert trade.swap_total == pytest.approx(swap, rel=0, abs=1e-12)
    assert exit_.gross_pnl == pytest.approx(price_pnl, rel=0, abs=1e-12)
    assert exit_.cost == pytest.approx(exit_cost, rel=0, abs=1e-12)
    assert exit_.net_pnl == pytest.approx(price_pnl - exit_cost, rel=0, abs=1e-12)
    assert trade.net_pnl == pytest.approx(
        price_pnl - exit_cost + swap, rel=0, abs=1e-12
    )
    assert result.balance[1] == pytest.approx(10000 + swap, rel=0, abs=1e-12)


@pytest.mark.parametrize("reason", ["max_hold", "end_of_data"])
def test_configured_liquidation_uses_short_ask_and_one_exit_cost(
    reason: CloseReason,
) -> None:
    config = replace(
        _PRESET,
        max_hold_bars=1 if reason == "max_hold" else None,
        end_of_data="close_at_last_close",
        costs=replace(_PRESET.costs, commission_per_lot=2),
    )
    result = _run(_intent("short", "market"), [(100, 101, 99, 99.70)], config)
    # Ask close is 100.00. On 0.50 lots, cost is 7.50 slippage + 1.00 commission.
    _assert_execution(result, _Expected((1, 100), (1, 100, reason), 2, -0.085))


@pytest.mark.parametrize("kind", ["limit", "stop", "market"])
def test_final_row_submission_expires(kind: CardEntryKind) -> None:
    candles = _candles([_SIGNAL])
    result = run(candles, [_intent("long", kind)], np.ones(1), _PRESET)
    _assert_expired(result, "long", 0)


def test_card_limit_is_supported_by_policy_runner() -> None:
    intent = _intent("long")

    class SubmitAtClose:
        def on_bar(self, bar: int, events: Sequence[OrderEvent]) -> list[CardIntent]:
            return [intent] if bar == intent.bar else []

    candles = _candles([_SIGNAL, (100, 100.5, 99.70, 100), _LONG_TP])
    atr = np.ones(3)
    result = run_policy(candles, SubmitAtClose(), atr, _PRESET)
    assert result == run(candles, [intent], atr, _PRESET)
    _assert_execution(result, _Expected((1, 100), (2, 104, "tp"), 2, 1.925))
    with pytest.raises(ValueError, match=r"SimConfig\.digits.*CardIntent"):
        run_policy(candles, SubmitAtClose(), atr, replace(_PRESET, digits=None))


@pytest.mark.parametrize("start_bar", [0, 1], ids=["processed", "ignored"])
def test_precomputed_card_intents_require_price_grid(start_bar: int) -> None:
    config = replace(_PRESET, digits=None, start_bar=start_bar)
    with pytest.raises(ValueError, match=r"SimConfig\.digits.*CardIntent"):
        _run(_intent("long"), [(100, 100, 100, 100)], config)


@pytest.mark.parametrize("digits", [-1, True])
def test_price_grid_requires_nonnegative_integer_digits(digits: int) -> None:
    with pytest.raises(ValueError, match="digits must be a nonnegative integer"):
        replace(_PRESET, digits=digits)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"direction": "sideways"}, "direction"),
        ({"kind": "unknown"}, "entry kind"),
        ({"kind": "market"}, "entry_level"),
        ({"entry_level": None}, "entry_level"),
        ({"entry_level": inf}, "entry_level"),
        ({"stop_level": nan}, "stop_level"),
        ({"stop_level": 100}, "entry_level.*stop_level"),
        ({"target_price": 100}, "target_price.*entry_level"),
        ({"target_price": -inf}, "target_price"),
        ({"target_price": None}, "exactly one target"),
        ({"target_multiple": 2.0}, "exactly one target"),
        ({"target_price": None, "target_multiple": 0.0}, "target_multiple"),
        ({"entry_level": None, "kind": "market", "target_price": 98}, "target_price"),
        ({"risk_fraction": 0}, "risk_fraction"),
    ],
)
def test_card_intent_rejects_invalid_fields(
    overrides: _IntentOverrides, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        replace(_intent("long"), **overrides)


def test_card_intent_is_immutable() -> None:
    intent = _intent("short")
    with pytest.raises(FrozenInstanceError):
        setattr(intent, "target_price", 90)


def test_card_bar_index_must_name_an_observed_row() -> None:
    intent = replace(_intent("short"), bar=2)
    with pytest.raises(ValueError, match="intent bar 2"):
        _run(intent, [(100, 100, 100, 100)])
