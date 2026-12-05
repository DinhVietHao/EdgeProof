"""Exercise bar-event policies with independently calculated rational expectations."""

from dataclasses import replace
from fractions import Fraction
from typing import Literal, cast

import numpy as np
import pytest
from engine.data import Candles
from engine.indicators import FloatArray
from engine.sim import (
    CostModel,
    ExitFill,
    Intent,
    LotRules,
    OrderIntent,
    SimConfig,
    SimResult,
    StopIntent,
    run,
)
from numpy.typing import NDArray

type OHLC = tuple[float, float, float, float]

FLAT: OHLC = (100, 101, 99, 100)
TARGETS: OHLC = (100, 124, 99, 109)


def _run[IntentT: Intent](
    bars: list[OHLC],
    config: SimConfig,
    intents: list[IntentT],
    atr: list[float] | None = None,
) -> SimResult[IntentT]:
    open_, high, low, close = np.asarray(bars, dtype=np.float64).reshape(-1, 4).T
    timestamps = np.arange(len(bars)).astype("datetime64[m]")
    candles = Candles(
        timestamps,
        open_,
        high,
        low,
        close,
        np.ones(len(bars)),
        "unknown",
        None,
        "synthetic",
    )
    volatility = (
        np.full(len(bars), np.nan) if atr is None else np.array(atr, dtype=np.float64)
    )
    return run(candles, intents, volatility, config)


@pytest.fixture
def config() -> SimConfig:
    return replace(SimConfig.parity(), start_bar=0)


def _market(bar: int = 0) -> OrderIntent:
    return OrderIntent(bar, "long", "market", None, 90, 110, 120, 0.02)


def _limit(bar: int = 0) -> OrderIntent:
    return replace(_market(bar), kind="limit", limit_price=98, stop_loss=88)


def _short_market() -> OrderIntent:
    return replace(_market(), direction="short", stop_loss=110, tp1=90, tp2=80)


def test_equity_equals_balance_while_only_a_pending_order_exists(
    config: SimConfig,
) -> None:
    result = _run([FLAT, FLAT], config, [_limit()])
    assert result.trades == ()
    assert result.open_at_end == ()
    np.testing.assert_array_equal(result.equity, result.balance)
    with pytest.raises(ValueError, match="WRITEABLE"):
        result.equity.setflags(write=True)


@pytest.mark.parametrize(
    ("intent", "managed_bar"),
    [(_market(), (100, 109, 98, 106)), (_short_market(), (100, 102, 91, 94))],
    ids=["long", "short"],
)
def test_equity_marks_signal_close_position_and_keeps_discarded_float(
    config: SimConfig, intent: OrderIntent, managed_bar: OHLC
) -> None:
    result = _run([(100, 160, 80, 100), managed_bar], config, [intent])
    (position,) = result.open_at_end
    assert position.fill_bar == 0
    np.testing.assert_array_equal(result.balance, [1000, 1000])
    # Entry at 100 contributes zero on bar 0 and a favorable 6 × 100 × .02 on bar 1.
    np.testing.assert_array_equal(result.equity, [1000, 1012])
    assert (position.mfe_price, position.mae_price) == (9, 2)


@pytest.mark.parametrize(
    ("intent", "partial_bar", "stop_bar"),
    [
        (_market(), (100, 114, 96, 107), (100, 125, 84, 100)),
        (_short_market(), (100, 104, 86, 93), (100, 116, 75, 100)),
    ],
    ids=["long", "short"],
)
def test_excursions_use_full_partial_bar_and_only_sl_price_on_final_bar(
    config: SimConfig, intent: OrderIntent, partial_bar: OHLC, stop_bar: OHLC
) -> None:
    result = _run([(100, 160, 80, 100), partial_bar, stop_bar], config, [intent])
    (trade,) = result.trades
    assert [(fill.bar, fill.reason) for fill in trade.exits] == [(1, "tp1"), (2, "sl")]
    assert (trade.mfe_price, trade.mae_price) == (14, 10)
    # Balance gains a net 9.55 at TP1. Equity adds 7 for the remaining .01 lot.
    assert result.balance[1] == pytest.approx(1009.55)
    assert result.equity[1] == pytest.approx(1016.55)
    assert result.equity[2] == result.balance[2]


def test_max_hold_excursions_use_only_final_close(config: SimConfig) -> None:
    bars = [FLAT, (100, 103, 98, 100), (100, 119, 91, 96)]
    result = _run(bars, replace(config, max_hold_bars=2), [_market()])
    (trade,) = result.trades
    assert [fill.reason for fill in trade.exits] == ["tp1", "max_hold"]
    assert (trade.mfe_price, trade.mae_price) == (3, 4)


def test_early_balance_stop_finish_uses_only_final_close(config: SimConfig) -> None:
    bars = [FLAT, (100, 106, 89, 95), TARGETS]
    large_long = replace(_market(), risk_fraction=1)
    short = replace(_short_market(), stop_loss=120, tp1=85)
    result = _run(
        bars, replace(config, end_of_data="close_at_last_close"), [large_long, short]
    )
    assert result.stopped_at_bar == 2
    assert result.open_at_end == ()
    stopped, liquidated = result.trades
    assert stopped.exits[-1].reason == "sl"
    assert liquidated.exits[-1].reason == "end_of_data"
    assert (liquidated.mfe_price, liquidated.mae_price) == (5, 0)
    # The long costs 1045. The short nets 5 - .45 on the last simulated bar.
    np.testing.assert_allclose(result.balance, [1000, -40.45, np.nan])
    np.testing.assert_array_equal(result.equity, result.balance)


def _money(fill: ExitFill, gross: Fraction, cost: Fraction) -> None:
    assert fill.gross_pnl == pytest.approx(float(gross))
    assert fill.cost == pytest.approx(float(cost))
    assert fill.net_pnl == pytest.approx(float(gross - cost))


def test_limit_acts_only_from_next_bar(config: SimConfig) -> None:
    touch: OHLC = (100, 101, 97, 100)
    result = _run([touch, touch], config, [_limit()])
    (position,) = result.open_at_end
    assert position.fill_bar == 1
    assert position.entry_price == 98
    assert position.initial_lot == pytest.approx(float(Fraction(20, 10 * 100)))


def test_limit_can_fill_on_final_pending_bar(config: SimConfig) -> None:
    bars = [FLAT] * 12 + [(95, 101, 94, 100)]
    result = _run(bars, config, [_limit()])
    (position,) = result.open_at_end
    assert position.fill_bar == 12
    assert position.entry_price == 98
    assert result.expired_orders == 0


def test_limit_expires_after_final_pending_touch_check(config: SimConfig) -> None:
    result = _run([FLAT] * 13 + [(95, 101, 94, 100)], config, [_limit()])
    assert result.expired_orders == 1
    assert not result.open_at_end
    assert not result.trades


def test_sl_wins_when_both_targets_are_touched(config: SimConfig) -> None:
    result = _run([FLAT, (100, 121, 89, 110)], config, [_market()])
    (fill,) = result.trades[0].exits
    assert fill.reason == "sl"
    _money(fill, Fraction(-20), Fraction(9, 10))


@pytest.mark.parametrize(("kind", "price"), [("at_level", 90), ("at_open", 85)])
def test_stop_gap_fill_policy(
    config: SimConfig, kind: Literal["at_level", "at_open"], price: int
) -> None:
    result = _run(
        [FLAT, (85, 121, 84, 110)], replace(config, gap_fill=kind), [_market()]
    )
    (fill,) = result.trades[0].exits
    assert (fill.bar, fill.price, fill.reason) == (1, price, "sl")
    _money(fill, (Fraction(price) - 100) * 2, Fraction(9, 10))


@pytest.mark.parametrize(
    ("kind", "bar", "entry"), [("signal_close", 0, 100), ("next_open", 1, 105)]
)
def test_market_fill_policy(
    config: SimConfig, kind: Literal["signal_close", "next_open"], bar: int, entry: int
) -> None:
    result = _run(
        [FLAT, (105, 108, 99, 104)], replace(config, market_fill=kind), [_market()]
    )
    (position,) = result.open_at_end
    assert (position.fill_bar, position.entry_price) == (bar, entry)
    assert position.initial_lot == pytest.approx(
        float(Fraction(20, (entry - 90) * 100))
    )


def test_final_bar_next_open_order_is_expired(config: SimConfig) -> None:
    result = _run([FLAT], replace(config, market_fill="next_open"), [_market()])
    assert (result.expired_orders, result.open_at_end) == (1, ())


@pytest.mark.parametrize("direction", ["long", "short"])
def test_next_open_at_stop_is_rejected_and_later_intent_trades(
    config: SimConfig, direction: Literal["long", "short"]
) -> None:
    invalid = replace(_market(), direction=direction, stop_loss=100)
    later = _market(1)
    result = _run(
        [FLAT, FLAT, TARGETS],
        replace(config, market_fill="next_open"),
        [invalid, later],
    )
    assert result.rejected_at_fill == 1
    assert result.expired_orders == 0
    assert result.open_at_end == ()
    np.testing.assert_array_equal(result.balance[:2], [1000, 1000])
    (trade,) = result.trades
    assert (trade.intent, trade.fill_bar) == (later, 2)


@pytest.mark.parametrize(("direction", "stop"), [("long", 101), ("short", 99)])
def test_next_open_through_stop_is_rejected(
    config: SimConfig, direction: Literal["long", "short"], stop: float
) -> None:
    intent = replace(_market(), direction=direction, stop_loss=stop)
    result = _run([FLAT, FLAT], replace(config, market_fill="next_open"), [intent])
    assert result.rejected_at_fill == 1
    assert result.trades == ()
    assert result.open_at_end == ()
    np.testing.assert_array_equal(result.balance, [1000, 1000])


@pytest.mark.parametrize(
    "intent",
    [replace(_limit(), stop_loss=98), replace(_market(), stop_loss=100)],
    ids=["limit", "signal_close"],
)
def test_known_price_fill_at_stop_is_rejected(
    config: SimConfig, intent: OrderIntent
) -> None:
    result = _run([FLAT, (100, 101, 98, 100)], config, [intent])
    assert result.rejected_at_fill == 1
    assert result.trades == ()
    assert result.open_at_end == ()
    np.testing.assert_array_equal(result.balance, [1000, 1000])


def test_valid_side_fill_is_rejected_if_per_lot_risk_underflows(
    config: SimConfig,
) -> None:
    flat: OHLC = (1, 1, 1, 1)
    intent = replace(_market(), stop_loss=0.99)
    result = _run([flat], replace(config, contract_size=5e-324), [intent])
    assert result.rejected_at_fill == 1
    assert result.trades == ()
    assert result.open_at_end == ()
    assert result.final_balance == 1000


def test_next_open_stop_touch_is_managed_on_fill_bar_at_age_one(
    config: SimConfig,
) -> None:
    # The untouched control position exposes the starting age through max hold.
    untouched = replace(_market(), stop_loss=89)
    result = _run(
        [FLAT, (100, 101, 90, 100)],
        replace(config, market_fill="next_open", max_hold_bars=1),
        [_market(), untouched],
    )
    stopped, held = result.trades
    (stop,) = stopped.exits
    (timeout,) = held.exits
    assert result.rejected_at_fill == 0
    assert (stopped.fill_bar, stop.bar, stop.reason, stop.price) == (1, 1, "sl", 90)
    _money(stop, Fraction(-20), Fraction(9, 10))
    assert (held.fill_bar, timeout.bar, timeout.reason) == (1, 1, "max_hold")


def test_partial_exits_aggregate_once_with_cost_and_r_multiple(
    config: SimConfig,
) -> None:
    result = _run([FLAT, (123, 124, 99, 123)], config, [_market()])
    (trade,) = result.trades
    tp1, tp2 = trade.exits
    assert [(fill.reason, fill.price) for fill in trade.exits] == [
        ("tp1", 110),
        ("tp2", 120),
    ]
    cost = Fraction(45, 100)
    _money(tp1, Fraction(10), cost)
    _money(tp2, Fraction(20), cost)
    net = Fraction(30) - 2 * cost
    assert trade.net_pnl == pytest.approx(float(net))
    assert trade.risk_money == float(Fraction(20))
    assert trade.r_multiple == pytest.approx(float(net / 20))
    assert result.final_balance == pytest.approx(float(1000 + net))


@pytest.mark.parametrize("policy", ["allow", "skip"])
def test_partial_below_minimum_policy(
    config: SimConfig, policy: Literal["allow", "skip"]
) -> None:
    rules = LotRules(0.01, 0.01, None, policy)
    intent = replace(_market(), risk_fraction=0.001)
    result = _run([FLAT, TARGETS], replace(config, lots=rules), [intent])
    (trade,) = result.trades
    expected = [("tp1", Fraction(1, 200)), ("tp2", Fraction(1, 200))]
    if policy == "skip":
        expected = [("tp2", Fraction(1, 100))]
    assert [(fill.reason, fill.lot) for fill in trade.exits] == [
        (reason, float(lot)) for reason, lot in expected
    ]


@pytest.mark.parametrize(("cap", "initial"), [(None, "0.31"), (0.30, "0.30")])
def test_lot_step_cap_and_stepped_partial(
    config: SimConfig, cap: float | None, initial: str
) -> None:
    rules = LotRules(0.01, 0.01, cap, "skip")
    result = _run(
        [FLAT, TARGETS],
        replace(config, lots=rules),
        [replace(_market(), risk_fraction=0.319)],
    )
    (trade,) = result.trades
    assert trade.initial_lot == float(Fraction(initial))
    assert [fill.lot for fill in trade.exits] == pytest.approx(
        [float(Fraction(15, 100)), float(Fraction(initial) - Fraction(15, 100))]
    )


@pytest.mark.parametrize(
    ("risk", "expected_steps"),
    [("0.006", 3), ("0.0058", 2)],
    ids=["decimal_boundary", "below_boundary"],
)
def test_stepped_sizing_retains_decimal_boundary_and_floors_below_it(
    config: SimConfig, risk: str, expected_steps: int
) -> None:
    raw_lot = 1000 * Fraction(risk) / ((100 - Fraction("99.8")) * 100)
    step = Fraction(1, 10)
    assert raw_lot // step == expected_steps
    intent = replace(_market(), stop_loss=99.8, risk_fraction=float(Fraction(risk)))
    rules = LotRules(0.01, float(step), None, "skip")
    result = _run([FLAT], replace(config, lots=rules), [intent])
    (position,) = result.open_at_end
    assert position.initial_lot == float(expected_steps * step)


def test_stepped_sizing_caps_lot_when_float_quotient_would_overflow(
    config: SimConfig,
) -> None:
    rules = replace(config.lots, lot_step=1e-310, max_lot=0.01)
    config = replace(config, lots=rules, end_of_data="close_at_last_close")
    result = _run([(100, 100, 100, 100)], config, [_market()])
    (trade,) = result.trades
    assert trade.initial_lot == 0.01


@pytest.mark.parametrize("fixed_basis", [True, False], ids=["fixed", "realized"])
@pytest.mark.parametrize("cap", [0.5, None], ids=["capped", "uncapped"])
def test_raw_lot_overflow_uses_cap_or_raises(
    config: SimConfig, fixed_basis: bool, cap: float | None
) -> None:
    config = replace(
        config,
        start_balance=1000.0 if fixed_basis else 1e308,
        sizing_balance=1e308 if fixed_basis else None,
        contract_size=1.0,
        lots=LotRules(0.01, 0.01, cap, "allow"),
        costs=CostModel(0, 0, 0, 0, 0, None),
        end_of_data="close_at_last_close",
    )
    bars = [(100.0, 100.0, 100.0, 100.0)] * 2
    intent = OrderIntent(0, "long", "market", None, 99.9990234375, 101, 102, 0.01)
    if cap is None:
        with pytest.raises(
            ValueError, match="Lot sizing overflow: raw lot inf requires max_lot"
        ):
            _run(bars, config, [intent])
        return
    (trade,) = _run(bars, config, [intent]).trades
    assert trade.initial_lot == 0.5


def test_skip_partial_retains_boundary_within_step_tolerance(config: SimConfig) -> None:
    cap = Fraction("0.5999999999999999")
    partial = Fraction(3, 10)
    rules = LotRules(0.01, 0.1, float(cap), "skip")
    intent = replace(_market(), risk_fraction=0.7)
    result = _run([FLAT, TARGETS], replace(config, lots=rules), [intent])
    (trade,) = result.trades
    tp1, tp2 = trade.exits
    assert trade.initial_lot == float(cap)
    assert (tp1.reason, tp1.lot) == ("tp1", float(partial))
    assert tp2.reason == "tp2"
    assert tp2.lot == pytest.approx(float(cap - partial))


def test_pending_limits_filling_on_same_bar_keep_creation_order(
    config: SimConfig,
) -> None:
    first = _limit()
    second = replace(_limit(1), limit_price=97)
    result = _run([FLAT, FLAT, (100, 101, 97, 100)], config, [first, second])
    assert [
        (position.intent, position.fill_bar) for position in result.open_at_end
    ] == [
        (first, 2),
        (second, 2),
    ]
    assert [position.initial_lot for position in result.open_at_end] == pytest.approx(
        [float(Fraction(20, 10 * 100)), float(Fraction(20, 9 * 100))]
    )


def test_max_open_counts_pending_and_preserves_same_bar_order(
    config: SimConfig,
) -> None:
    result = _run(
        [FLAT, (100, 101, 97, 100), FLAT],
        replace(config, max_open=1),
        [_limit(), _market(), _market(2)],
    )
    assert result.skipped_by_max_open == 2
    (position,) = result.open_at_end
    assert position.intent == _limit()


def test_pending_sizes_before_same_bar_exit_and_signal_sizes_after(
    config: SimConfig,
) -> None:
    result = _run(
        [FLAT, (100, 124, 97, 109)], config, [_market(), _limit(), _market(1)]
    )
    first, limit = result.trades
    (market,) = result.open_at_end
    assert limit.initial_lot == pytest.approx(float(Fraction(20, 1000)))
    balance = Fraction(1000) + Fraction(291, 10) + Fraction(331, 10)
    assert market.initial_lot == pytest.approx(float(balance / 50 / 1900))
    assert first.intent == _market()


@pytest.mark.parametrize(
    ("intent", "market_fill"),
    [
        (_market(), "signal_close"),
        (_market(), "next_open"),
        (_limit(), "next_open"),
        (StopIntent(0, "long", 100, 90, 2, 0.02), "next_open"),
    ],
    ids=["market-at-close", "market-at-open", "limit", "stop"],
)
def test_fixed_sizing_balance_preserves_lot_after_a_loss(
    config: SimConfig, intent: Intent, market_fill: Literal["signal_close", "next_open"]
) -> None:
    bars = [FLAT, (100, 101, 97, 100), (100, 101, 87, 100), FLAT, (100, 101, 97, 100)]
    intents = [intent, replace(intent, bar=3)]
    config = replace(
        config, market_fill=market_fill, costs=CostModel(0, 0, 0, 0, 0, None)
    )

    fixed = _run(bars, replace(config, sizing_balance=2000), intents)
    assert fixed.balance[2] == 960
    assert fixed.trades[0].initial_lot == fixed.open_at_end[0].initial_lot == 0.04

    default = _run(bars, config, intents)
    assert default.balance[2] == 980
    assert default.trades[0].initial_lot == 0.02
    assert default.open_at_end[0].initial_lot == pytest.approx(0.0196)


def test_discard_retains_realized_partial_in_balance(config: SimConfig) -> None:
    result = _run([FLAT, (100, 112, 99, 109)], config, [_market()])
    assert result.trades == ()
    (position,) = result.open_at_end
    (fill,) = position.exits
    assert fill.reason == "tp1"
    assert position.remaining_lot == float(Fraction(1, 100))
    assert result.final_balance == pytest.approx(
        float(Fraction(1000 + 10) - Fraction(45, 100))
    )
    assert (position.mfe_price, position.mae_price) == (12, 1)
    assert result.equity[-1] == pytest.approx(1018.55)


def test_end_of_data_closes_remainder_with_cost(config: SimConfig) -> None:
    result = _run(
        [FLAT, (100, 112, 99, 109)],
        replace(config, end_of_data="close_at_last_close"),
        [_market(), _limit()],
    )
    assert result.open_at_end == ()
    (trade,) = result.trades
    partial, terminal = trade.exits
    assert (partial.reason, terminal.reason, terminal.bar) == ("tp1", "end_of_data", 1)
    _money(terminal, Fraction(9), Fraction(45, 100))
    assert result.balance[1] == pytest.approx(float(Fraction(1019) - Fraction(9, 10)))
    assert (trade.mfe_price, trade.mae_price) == (9, 0)
    np.testing.assert_array_equal(result.equity, result.balance)


def test_breakeven_stop_first_applies_next_bar_with_cost(config: SimConfig) -> None:
    result = _run([FLAT, (99, 109, 98, 106), FLAT], config, [_market()], [5, 5, 5])
    (fill,) = result.trades[0].exits
    assert (fill.bar, fill.reason, fill.price) == (2, "breakeven_sl", 100)
    _money(fill, Fraction(0), Fraction(9, 10))


def test_targets_remain_eligible_on_bar_after_breakeven(config: SimConfig) -> None:
    result = _run(
        [FLAT, (99, 109, 98, 106), (102, 124, 101, 110)], config, [_market()], [5, 5, 5]
    )
    (trade,) = result.trades
    assert [(fill.bar, fill.reason) for fill in trade.exits] == [(2, "tp1"), (2, "tp2")]


def test_targets_remain_eligible_on_same_bar_as_breakeven(config: SimConfig) -> None:
    result = _run([FLAT, TARGETS], config, [_market()], [5, 5])
    (trade,) = result.trades
    assert [(fill.bar, fill.reason) for fill in trade.exits] == [(1, "tp1"), (1, "tp2")]


def test_hold_age_starts_on_limit_fill_bar_and_after_signal_close(
    config: SimConfig,
) -> None:
    bars = [FLAT, (100, 101, 97, 100)]
    result = _run(bars, replace(config, max_hold_bars=1), [_limit(), _market(1)])
    (trade,) = result.trades
    (position,) = result.open_at_end
    assert (trade.fill_bar, trade.exits[0].bar, trade.exits[0].reason) == (
        1,
        1,
        "max_hold",
    )
    assert position.intent == _market(1)
    result = _run(bars + [FLAT], replace(config, max_hold_bars=1), [_market(1)])
    (fill,) = result.trades[0].exits
    assert (fill.bar, fill.reason) == (2, "max_hold")


def test_spread_commission_and_swap_only_after_signal_close_entry(
    config: SimConfig,
) -> None:
    costs = CostModel(
        np.array([0.0, 0.0, 0.2, 0.5]),
        0.1,
        10,
        -4,
        6,
        np.array([True, False, True, True]),
    )
    result = _run(
        [FLAT, FLAT, (100, 112, 99, 109), TARGETS],
        replace(config, costs=costs),
        [_market()],
    )
    (trade,) = result.trades
    partial, terminal = trade.exits
    _money(partial, Fraction(10), Fraction(40, 100))
    _money(terminal, Fraction(20), Fraction(70, 100))
    assert trade.fill_bar == 0
    np.testing.assert_array_equal(result.balance[:2], [1000, 1000])
    swap = -4 * Fraction(1, 100)
    assert result.balance[2] == pytest.approx(float(1010 - Fraction(40, 100) + swap))
    assert trade.swap_total == pytest.approx(float(swap))
    assert result.final_balance == pytest.approx(
        float(1030 - Fraction(110, 100) + swap)
    )
    assert not result.cost_free


def test_short_limit_targets_and_signed_swap(config: SimConfig) -> None:
    costs = CostModel(0, 0, 0, -4, 6, np.array([False, True, False]))
    intent = OrderIntent(0, "short", "limit", 102, 112, 92, 82, 0.02)
    result = _run(
        [FLAT, (100, 103, 91, 94), (80, 101, 79, 90)],
        replace(config, costs=costs),
        [intent],
    )
    (trade,) = result.trades
    assert (trade.fill_bar, trade.entry_price) == (1, 102)
    assert [fill.price for fill in trade.exits] == [92, 82]
    assert trade.swap_total == pytest.approx(float(Fraction(6, 100)))
    assert trade.net_pnl == pytest.approx(float(Fraction(3006, 100)))


def test_scalar_and_constant_swap_arrays_have_identical_execution(
    config: SimConfig,
) -> None:
    bars = [FLAT, FLAT, FLAT]
    rollover = np.array([True, False, True])
    scalar = CostModel(0, 0, 0, -4, 6, rollover)
    per_bar = CostModel(0, 0, 0, np.full(3, -4.0), np.full(3, 6.0), rollover)
    intents = [_market(), _short_market()]
    config = replace(config, end_of_data="close_at_last_close")

    first = _run(bars, replace(config, costs=scalar), intents)
    second = _run(bars, replace(config, costs=per_bar), intents)

    # SimResult records the supplied config, including the form of each rate.
    assert first == replace(second, config=first.config)


def test_swap_uses_side_rate_at_marked_bar(config: SimConfig) -> None:
    long_rates = np.array([-100.0, -3.0, -500.0, -7.0])
    short_rates = np.array([100.0, 5.0, 500.0, 11.0])
    rollover = np.array([True, True, False, True])
    costs = CostModel(0, 0, 0, long_rates, short_rates, rollover)
    config = replace(config, costs=costs, end_of_data="close_at_last_close")
    result = _run([FLAT] * 4, config, [_market(), _short_market()])

    long, short = result.trades
    assert long.swap_total == pytest.approx((-3 - 7) * long.initial_lot)
    assert short.swap_total == pytest.approx((5 + 11) * short.initial_lot)
    assert result.balance == pytest.approx([1000, 1000.04, 1000.04, 1000.12])


@pytest.mark.parametrize(
    ("rates", "message"),
    [
        (np.zeros(2, dtype=np.float32), "one-dimensional float64"),
        (np.zeros((2, 1)), "one-dimensional float64"),
        (np.array([np.inf]), "non-finite"),
    ],
)
def test_swap_array_validation(
    rates: FloatArray | NDArray[np.float32], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        # Exercise runtime validation for callers without static typing.
        CostModel(0, 0, 0, cast(FloatArray, rates), 0, None)


def test_swap_arrays_are_immutable_and_compare_by_value() -> None:
    rates = np.zeros(2)
    costs = CostModel(0, 0, 0, rates, np.zeros(2), None)
    rates[0] = -3

    assert costs == CostModel(0, 0, 0, np.zeros(2), np.zeros(2), None)
    assert costs != CostModel(0, 0, 0, np.zeros(2), rates, None)
    assert costs.cost_free
    assert not replace(costs, swap_short_per_lot=rates).cost_free
    assert isinstance(costs.swap_long_per_lot, np.ndarray)
    with pytest.raises(ValueError, match="WRITEABLE"):
        costs.swap_long_per_lot.setflags(write=True)
    with pytest.raises(ValueError, match="lengths differ"):
        replace(costs, rollover=np.ones(3, dtype=bool))


def test_runner_rejects_swap_array_not_matching_candle_length(
    config: SimConfig,
) -> None:
    costs = replace(config.costs, swap_short_per_lot=np.zeros(2))
    with pytest.raises(ValueError, match="swap_short_per_lot shape"):
        _run([FLAT], replace(config, costs=costs), [])


def test_balance_stop_leaves_unsimulated_bars_nan(config: SimConfig) -> None:
    intent = replace(_market(1), risk_fraction=1)
    result = _run(
        [FLAT, FLAT, (89, 101, 89, 100), TARGETS],
        replace(config, start_bar=1),
        [_market(), intent, _market(3)],
    )
    assert result.stopped_at_bar == 3
    assert result.ignored_intents == 1
    assert result.final_balance == pytest.approx(float(Fraction(-45)))
    np.testing.assert_allclose(result.balance, [np.nan, 1000, -45, np.nan])
    np.testing.assert_array_equal(result.equity, result.balance)


def test_config_rejects_nonpositive_values(config: SimConfig) -> None:
    with pytest.raises(ValueError, match="start_balance"):
        replace(config, start_balance=0)
    with pytest.raises(ValueError, match="contract_size"):
        replace(config, contract_size=0)
    with pytest.raises(ValueError, match="max_hold_bars"):
        replace(config, max_hold_bars=0)
    with pytest.raises(ValueError, match="max_pending_bars"):
        replace(config, max_pending_bars=0)
    with pytest.raises(ValueError, match="max_open"):
        replace(config, max_open=0)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, -np.inf, "100", True])
def test_config_rejects_invalid_sizing_balance(
    config: SimConfig, value: object
) -> None:
    with pytest.raises(ValueError, match="sizing_balance"):
        replace(config, sizing_balance=cast(float, value))


@pytest.mark.parametrize("value", [0, 1, "false", None])
def test_config_rejects_non_boolean_stop_on_ruin(
    config: SimConfig, value: object
) -> None:
    with pytest.raises(ValueError, match="stop_on_ruin"):
        replace(config, stop_on_ruin=cast(bool, value))


def test_cost_validation_rejects_negative_magnitude_and_inconsistent_arrays() -> None:
    with pytest.raises(ValueError, match="slippage"):
        CostModel(0, -1, 0, 0, 0, None)
    with pytest.raises(ValueError, match="lengths"):
        CostModel(np.zeros(2), 0, 0, 0, 0, np.ones(1, dtype=bool))


def test_runner_rejects_arrays_not_matching_candle_length(config: SimConfig) -> None:
    with pytest.raises(ValueError, match="atr shape"):
        _run([FLAT], config, [], [1, 2])
    costs = replace(config.costs, rollover=np.ones(2, dtype=bool))
    with pytest.raises(ValueError, match="rollover shape"):
        _run([FLAT], replace(config, costs=costs), [])


def test_runner_rejects_unsorted_or_out_of_range_intents(config: SimConfig) -> None:
    with pytest.raises(ValueError, match="follows later bar"):
        _run([FLAT, FLAT], config, [_market(1), _market()])
    with pytest.raises(ValueError, match="outside"):
        _run([FLAT], config, [_market(1)])


def test_order_intent_requires_limit_price_exactly_for_limits() -> None:
    with pytest.raises(ValueError, match="limit_price"):
        replace(_market(), limit_price=98)
    with pytest.raises(ValueError, match="limit_price"):
        replace(_limit(), limit_price=None)


def test_runs_compare_equal_with_nan_balances_and_distinct_cost_arrays(
    config: SimConfig,
) -> None:
    bars = [FLAT, FLAT, TARGETS]
    first_costs = CostModel(np.zeros(3), 0, 0, 0, 0, np.zeros(3, dtype=bool))
    second_costs = CostModel(np.zeros(3), 0, 0, 0, 0, np.zeros(3, dtype=bool))
    first = _run(bars, replace(config, start_bar=1, costs=first_costs), [_market(1)])
    second = _run(bars, replace(config, start_bar=1, costs=second_costs), [_market(1)])
    assert first == second
    assert first != replace(second, equity=np.array([np.nan, 1000, 1000]))
    assert first.cost_free
