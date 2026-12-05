"""Verify policy decisions use ordered simulator events and replay existing intents."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from random import Random
from typing import Literal

import numpy as np
import pytest
from engine.data import Candles
from engine.sim import (
    CostModel,
    Direction,
    Intent,
    LotRules,
    OrderEvent,
    OrderIntent,
    SimConfig,
    StopIntent,
    run,
    run_policy,
)

type OHLC = tuple[float, float, float, float]

_FLAT: OHLC = (100, 101, 99, 100)
_GAP: OHLC = (88, 91, 87, 89)
_CASES = 1024
_SEED = 49


def _candles(bars: Sequence[OHLC]) -> Candles:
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


def _market(bar: int) -> OrderIntent:
    return OrderIntent(bar, "long", "market", None, 90, 110, 120, 0.02)


def _resting_limit(bar: int) -> OrderIntent:
    return OrderIntent(bar, "long", "limit", 70, 60, 110, 120, 0.02)


class _PrecomputedPolicy:
    def __init__(self, intents: Sequence[Intent]) -> None:
        self.intents_by_bar: dict[int, list[Intent]] = defaultdict(list)
        for intent in intents:
            self.intents_by_bar[intent.bar].append(intent)
        self.calls: dict[int, tuple[OrderEvent, ...]] = {}

    def on_bar(self, bar: int, events: Sequence[OrderEvent]) -> Sequence[Intent]:
        self.calls[bar] = tuple(events)
        return self.intents_by_bar.get(bar, ())


@pytest.mark.parametrize("fixed_basis", [True, False], ids=["fixed", "realized"])
@pytest.mark.parametrize("cap", [0.5, None], ids=["capped", "uncapped"])
def test_policy_raw_lot_overflow_uses_cap_or_raises(
    fixed_basis: bool, cap: float | None
) -> None:
    config = replace(
        SimConfig.parity(),
        start_bar=0,
        start_balance=1000.0 if fixed_basis else 1e308,
        sizing_balance=1e308 if fixed_basis else None,
        contract_size=1.0,
        lots=LotRules(0.01, 0.01, cap, "allow"),
        costs=CostModel(0, 0, 0, 0, 0, None),
        end_of_data="close_at_last_close",
    )
    candles = _candles([(100.0, 100.0, 100.0, 100.0)] * 2)
    policy = _PrecomputedPolicy(
        [OrderIntent(0, "long", "market", None, 99.9990234375, 101, 102, 0.01)]
    )
    atr = np.ones(len(candles.ts))
    if cap is None:
        with pytest.raises(
            ValueError, match="Lot sizing overflow: raw lot inf requires max_lot"
        ):
            run_policy(candles, policy, atr, config)
        return
    (trade,) = run_policy(candles, policy, atr, config).trades
    assert trade.initial_lot == 0.5


def test_policy_sees_same_bar_sl_and_deferred_submission_events() -> None:
    config = replace(SimConfig.parity(), start_bar=1, max_open=2, max_pending_bars=1)
    candles = _candles([_FLAT, _FLAT, _GAP, _GAP])
    initial = [_market(1), _resting_limit(1), _market(1)]
    reentry = replace(_market(2), stop_loss=80)
    sl = OrderEvent("closed", 0, 2, 90, "sl")

    class ReentryPolicy(_PrecomputedPolicy):
        def on_bar(self, bar: int, events: Sequence[OrderEvent]) -> Sequence[Intent]:
            planned = super().on_bar(bar, events)
            return (reentry,) if sl in events else planned

    policy = ReentryPolicy(initial)
    atr = np.ones(len(candles.ts))
    result = run_policy(candles, policy, atr, config)

    assert policy.calls == {
        1: (),
        2: (
            OrderEvent("placed", 0, 1),
            OrderEvent("filled", 0, 1, 100),
            OrderEvent("placed", 1, 1),
            OrderEvent("skipped_busy", 2, 1),
            OrderEvent("expired", 1, 2),
            sl,
        ),
        3: (OrderEvent("placed", 3, 2), OrderEvent("filled", 3, 2, 89)),
    }
    assert result.open_at_end[0].intent == reentry
    assert result.ignored_intents == 0
    assert result == run(candles, [*initial, reentry], atr, config)


@pytest.mark.parametrize(
    "balance_stop", [False, True], ids=["last-bar", "balance-stop"]
)
def test_policy_starts_at_start_bar_and_ends_before_finish_events(
    balance_stop: bool,
) -> None:
    candles = _candles([_FLAT, _FLAT, _GAP if balance_stop else _FLAT, _FLAT, _FLAT])
    config = replace(SimConfig.parity(), start_bar=1, end_of_data="close_at_last_close")
    intents = [
        replace(_market(1), risk_fraction=2),
        replace(_market(1), stop_loss=60),
        _resting_limit(1),
    ]
    policy = _PrecomputedPolicy(intents)
    result = run_policy(candles, policy, np.ones(len(candles.ts)), config)

    last_bar = 2 if balance_stop else 4
    end_reason: Literal["balance_stop", "end_of_data"] = (
        "balance_stop" if balance_stop else "end_of_data"
    )
    assert tuple(policy.calls) == tuple(range(config.start_bar, last_bar + 1))
    assert result.ignored_intents == 0
    assert result.stopped_at_bar == (last_bar + 1 if balance_stop else None)
    close = float(candles.close[last_bar])
    terminal = [OrderEvent("expired", 2, last_bar, reason=end_reason)]
    if not balance_stop:
        terminal.append(OrderEvent("closed", 0, last_bar, close, "end_of_data"))
    terminal.append(OrderEvent("closed", 1, last_bar, close, "end_of_data"))
    assert result.events[-len(terminal) :] == tuple(terminal)
    delivered = {event for events in policy.calls.values() for event in events}
    assert delivered.isdisjoint(terminal)


def test_policy_continues_after_ruin_with_end_of_data_terminal_events() -> None:
    candles = _candles([_FLAT, _GAP, _FLAT, _FLAT])
    config = replace(
        SimConfig.parity(),
        start_bar=0,
        end_of_data="close_at_last_close",
        stop_on_ruin=False,
    )
    intents = [replace(_market(0), risk_fraction=2), _market(2), _resting_limit(2)]
    policy = _PrecomputedPolicy(intents)
    atr = np.ones(len(candles.ts))
    result = run_policy(candles, policy, atr, config)

    assert result.stopped_at_bar is None
    assert tuple(policy.calls) == (0, 1, 2, 3)
    np.testing.assert_allclose(result.balance, [1000, -1090, -1090, -1090.45])
    assert result.events[-2:] == (
        OrderEvent("expired", 2, 3, reason="end_of_data"),
        OrderEvent("closed", 1, 3, 100, "end_of_data"),
    )
    assert result == run(candles, intents, atr, config)


def test_policy_rejects_an_intent_for_another_bar() -> None:
    class WrongBarPolicy:
        def on_bar(
            self, bar: int, events: Sequence[OrderEvent]
        ) -> Sequence[OrderIntent]:
            return (_market(bar + 1),)

    config = replace(SimConfig.parity(), start_bar=0)
    with pytest.raises(
        ValueError, match="policy intent bar 1 must match current bar 0"
    ):
        run_policy(_candles([_FLAT, _FLAT]), WrongBarPolicy(), np.ones(2), config)


def test_policy_rejects_stop_intent_on_last_bar() -> None:
    config = replace(SimConfig.parity(), start_bar=0)
    policy = _PrecomputedPolicy([StopIntent(1, "short", 100, 102, 2, 0.01)])
    with pytest.raises(ValueError, match="stop intent bar 1 has no next candle"):
        run_policy(_candles([_FLAT, _FLAT]), policy, np.ones(2), config)


def _random_bar(rng: Random) -> OHLC:
    open_ = rng.uniform(85, 115)
    close = open_ + rng.uniform(-4, 4)
    high = max(open_, close) + rng.uniform(0, 6)
    low = min(open_, close) - rng.uniform(0, 6)
    return open_, high, low, close


def _random_intent(rng: Random, bar: int, close: float, last_bar: int) -> Intent:
    direction: Direction = rng.choice(("long", "short"))
    sign = 1 if direction == "long" else -1
    kinds: tuple[Literal["market", "limit", "stop"], ...] = ("market", "limit", "stop")
    kind = rng.choice(kinds) if bar < last_bar else "market"
    risk = rng.choice((0.01, 0.05, 0.4, 1.25))
    distance = rng.uniform(1, 12)
    if kind == "stop":
        entry = close + sign * distance
        return StopIntent(bar, direction, entry, close, rng.uniform(0.5, 3), risk)
    limit = close - sign * distance if kind == "limit" else None
    reference = close if limit is None else limit
    stop = reference - sign * rng.uniform(1, 10)
    tp1, tp2 = reference + sign * 5, reference + sign * 12
    return OrderIntent(bar, direction, kind, limit, stop, tp1, tp2, risk)


def _random_config(rng: Random, length: int) -> SimConfig:
    costs = CostModel(
        np.array([rng.uniform(0, 1) for _ in range(length)]),
        0.15,
        2.0,
        np.array([rng.uniform(-4, 4) for _ in range(length)]),
        2.0,
        np.array([rng.choice((False, True)) for _ in range(length)]),
    )
    return replace(
        SimConfig.parity(),
        start_bar=rng.randrange(4),
        max_hold_bars=rng.choice((None, 1, 4)),
        max_pending_bars=rng.randrange(1, 5),
        market_fill=rng.choice(("signal_close", "next_open")),
        gap_fill=rng.choice(("at_level", "at_open")),
        costs=costs,
        max_open=rng.choice((None, 1, 3)),
        end_of_data=rng.choice(("discard", "close_at_last_close")),
    )


def test_seeded_policy_replay_matches_precomputed_intents_field_for_field() -> None:
    rng = Random(_SEED)
    event_kinds: set[str] = set()
    intent_kinds: set[str] = set()
    saw_balance_stop = saw_sl_gap = False
    for case in range(_CASES):
        length = rng.randrange(8, 35)
        config = _random_config(rng, length)
        bars = [_random_bar(rng) for _ in range(length)]
        candles = _candles(bars)
        atr = np.array([rng.choice((np.nan, 1.0, 5.0)) for _ in bars])
        signals = sorted(
            rng.randrange(config.start_bar, length) for _ in range(rng.randrange(40))
        )
        intents = [
            _random_intent(rng, bar, bars[bar][3], length - 1) for bar in signals
        ]
        expected = run(candles, intents, atr, config)
        actual = run_policy(candles, _PrecomputedPolicy(intents), atr, config)

        assert actual == expected, f"seed={_SEED} case={case}"
        event_kinds.update(event.kind for event in actual.events)
        intent_kinds.update(
            intent.kind if isinstance(intent, OrderIntent) else "stop"
            for intent in intents
        )
        saw_balance_stop |= actual.stopped_at_bar is not None
        saw_sl_gap |= any(
            trade.exits[-1].reason == "sl"
            and trade.exits[-1].price != trade.initial_stop
            for trade in actual.trades
        )

    assert event_kinds == {
        "placed",
        "filled",
        "expired",
        "skipped_busy",
        "rejected",
        "closed",
    }
    assert intent_kinds == {"market", "limit", "stop"}
    assert saw_balance_stop and saw_sl_gap
