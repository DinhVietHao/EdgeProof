"""Exercise R12 resting-order arbitration and close actions on explicit rows."""

from collections.abc import Sequence
from dataclasses import replace
from math import nan
from typing import cast

import numpy as np
import pytest
from engine.data import Candles
from engine.sim import (
    CancelOrder,
    CardEntryKind,
    CardIntent,
    CardOrderAction,
    CostModel,
    Direction,
    Intent,
    OrderEvent,
    OrderIntent,
    ReplaceOrder,
    SimConfig,
    SimResult,
    StopIntent,
    run,
    run_policy,
)

type OHLC = tuple[float, float, float, float]
type Outcome = tuple[int | None, str, int]

_QUIET: OHLC = (100, 100, 100, 100)
_COSTS = CostModel(0, 0, 0, 0, 0, None)
_CONFIG = replace(
    SimConfig.parity(),
    start_bar=0,
    max_hold_bars=None,
    max_pending_bars=4,
    max_open=1,
    digits=2,
    costs=_COSTS,
)


def _candles(bars: Sequence[OHLC], minutes: Sequence[int] | None = None) -> Candles:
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


def _card(
    side: Direction,
    kind: CardEntryKind,
    level: float | None,
    *,
    bar: int = 0,
    life: int | None = None,
) -> CardIntent:
    center = 100 if level is None else level
    sign = 1 if side == "long" else -1
    return CardIntent(
        bar,
        side,
        kind,
        level,
        center - sign * 5,
        0.01,
        target_price=center + sign * 9,
        pending_bars=life,
    )


def _run[IntentT: Intent](
    orders: Sequence[IntentT],
    bars: Sequence[OHLC],
    *,
    actions: Sequence[CardOrderAction] = (),
    config: SimConfig = _CONFIG,
    minutes: Sequence[int] | None = None,
) -> SimResult[IntentT]:
    return run(
        _candles(bars, minutes), orders, np.ones(len(bars)), config, actions=actions
    )


def _assert_outcomes(result: SimResult[Intent], *expected: Outcome) -> None:
    actual = tuple((e.setup_id, e.kind, e.bar) for e in result.setup_outcomes)
    assert actual == expected
    for event in result.setup_outcomes:
        assert result.events.count(event) == 1
    print(f"OUTCOMES | expected {expected} | engine {actual}")


@pytest.mark.parametrize("cap", [1, None], ids=["legacy-cap-one", "uncapped"])
def test_exit_bar_touch_is_skipped_when_busy_at_open(cap: int | None) -> None:
    """A position exiting on the touch row makes both touched sides busy."""
    orders = (
        _card("long", "market", None),
        _card("long", "limit", 99),
        _card("short", "limit", 108, bar=1),
    )
    result = _run(
        orders,
        [_QUIET, _QUIET, _QUIET, (100, 110, 98, 100)],
        actions=[
            ReplaceOrder(3, 1, entry_level=nan, stop_level=nan),
            CancelOrder(3, 2),
        ],
        config=replace(_CONFIG, max_open=cap),
    )
    _assert_outcomes(
        result, (0, "filled", 1), (1, "skipped_busy", 3), (2, "skipped_busy", 3)
    )
    (trade,) = result.trades
    assert trade.setup_id == 0
    assert result.events[-1] == OrderEvent("closed", 0, 3, 109, "tp", setup_id=0)
    assert result.skipped_by_max_open == 0


def test_flat_opposite_touches_consume_every_touched_order() -> None:
    """Consume three competing touches and retain the order that missed."""
    orders = (
        _card("long", "limit", 99),
        _card("long", "limit", 98),
        _card("long", "limit", 96),
        _card("short", "limit", 102, bar=1),
    )
    result = _run(orders, [_QUIET, _QUIET, (100, 103, 97, 100), (100, 100, 95, 100)])
    _assert_outcomes(
        result,
        (0, "both_sides", 2),
        (1, "both_sides", 2),
        (2, "filled", 3),
        (3, "both_sides", 2),
    )
    fills = [event.setup_id for event in result.events if event.kind == "filled"]
    assert fills == [2]


def test_nearest_same_side_touch_fills_once() -> None:
    """Same-close submissions all rest, with one fill even on a fill-row stop."""
    orders = tuple(_card("long", "limit", level) for level in (100, 99, 98))
    result = _run(orders, [_QUIET, (99.1, 101, 92, 100)])
    _assert_outcomes(
        result, (0, "skipped_busy", 1), (1, "filled", 1), (2, "skipped_busy", 1)
    )
    assert [e.setup_id for e in result.events if e.kind == "placed"] == [0, 1, 2]
    (trade,) = result.trades
    assert (trade.setup_id, trade.entry_price, trade.exits[0].reason) == (1, 99, "sl")


@pytest.mark.parametrize("second_bar", [1, 0], ids=["earlier-arm", "lower-id"])
def test_sell_grid_tie_uses_arming_row_then_setup_id(second_bar: int) -> None:
    """Respect the grid epsilon when the earlier setup is farther in binary64."""
    orders = (
        _card("short", "limit", 1980.13),
        _card("short", "limit", 1979.89, bar=second_bar),
    )
    quiet = (1979, 1979, 1979, 1979)
    result = _run(orders, [quiet, quiet, (1980.01, 1980.20, 1979.80, 1980.01)])
    _assert_outcomes(result, (0, "filled", 2), (1, "skipped_busy", 2))
    assert result.setup_outcomes[0].price == 1980.13


def test_buy_grid_tie_uses_current_row_ask() -> None:
    """Use the rounded bid plus same-row spread to tie the buy entries."""
    orders = (
        _card("long", "limit", 1980.13),
        _card("long", "limit", 1979.89, bar=1),
    )
    config = replace(_CONFIG, costs=replace(_COSTS, spread=np.array([0.1, 0.8, 0.3])))
    quiet = (1981, 1981, 1981, 1981)
    result = _run(
        orders, [quiet, quiet, (1979.714, 1980, 1979.5, 1979.714)], config=config
    )
    _assert_outcomes(result, (0, "filled", 2), (1, "skipped_busy", 2))
    assert result.setup_outcomes[0].price == 1980.13


@pytest.mark.parametrize("nonfinite", [False, True], ids=["gap-invalid", "nonfinite"])
def test_rejected_winner_falls_back_to_next_touch(nonfinite: bool) -> None:
    """A rejected nearest stop consumes its setup and leaves the next candidate."""
    winner = CardIntent(0, "long", "stop", 99.9, 95, 0.01, target_price=100)
    if nonfinite:
        winner = replace(winner, stop_level=-1e308, target_price=110)
    orders = (winner, _card("long", "limit", 99), _card("long", "limit", 99.5))
    result = _run(
        orders,
        [_QUIET, (100, 101, 98, 100)],
        actions=[
            CancelOrder(1, 0),
            ReplaceOrder(1, 1, entry_level=nan, stop_level=nan),
        ],
    )
    _assert_outcomes(
        result, (0, "rejected", 1), (1, "skipped_busy", 1), (2, "filled", 1)
    )
    rejection = "nonfinite_geometry" if nonfinite else "gap_invalid"
    assert result.setup_outcomes[0].reason == rejection
    assert result.rejected_at_fill == 1
    assert result.open_at_end[0].setup_id == 2
    print(
        f"REJECTION | expected {rejection} | engine {result.setup_outcomes[0].reason}"
    )


def test_market_has_zero_touch_distance() -> None:
    """A next-row market beats a same-side resting limit with positive distance."""
    result = _run(
        [_card("long", "limit", 99), _card("long", "market", None)],
        [_QUIET, (100, 101, 98, 100)],
        minutes=[0, 180],
    )
    _assert_outcomes(result, (0, "skipped_busy", 1), (1, "filled", 1))
    assert result.setup_outcomes[1].price == 100


def test_opposite_submissions_leave_resting_orders_live() -> None:
    """Log T1 on every new setup without touching the older resting setup."""
    orders = (
        _card("long", "limit", 98),
        _card("long", "limit", 101, bar=1),
        _card("short", "limit", 99, bar=1),
        _card("long", "limit", 100, bar=1),
    )
    result = _run(
        orders,
        [_QUIET, _QUIET, (100, 101, 97, 100)],
        actions=[CancelOrder(2, 1)],
    )
    _assert_outcomes(
        result,
        (0, "filled", 2),
        (1, "both_sides", 1),
        (2, "both_sides", 1),
        (3, "both_sides", 1),
    )
    assert [e.setup_id for e in result.events if e.kind == "placed"] == [0]
    assert all(e.kind != "cancelled" for e in result.events)


def test_cancel_at_close_respects_current_row_fill() -> None:
    """A close cancel acts only on orders surviving the current row."""
    orders = (_card("long", "limit", 100), _card("long", "limit", 98))
    result = _run(
        orders,
        [(100, 100, 100, 100), (101, 101, 99, 101), (101, 101, 97, 101)],
        actions=[CancelOrder(1, 0), CancelOrder(1, 1), CancelOrder(2, 1)],
    )
    _assert_outcomes(result, (0, "filled", 1), (1, "cancelled", 1))
    assert result.open_at_end[0].setup_id == 0


def test_pending_life_counts_observed_rows() -> None:
    """Test the touch at the life boundary even across a timestamp gap."""
    orders = (
        _card("long", "limit", 99, life=2),
        _card("long", "limit", 98, life=2),
        _card("long", "limit", 97, life=3),
    )
    result = _run(
        orders,
        [_QUIET, _QUIET, (100, 110, 98.5, 100), (100, 100, 96, 100)],
        minutes=[0, 60, 240, 300],
    )
    _assert_outcomes(result, (0, "filled", 2), (1, "expired", 2), (2, "filled", 3))
    assert result.expired_orders == 1


@pytest.mark.parametrize("compete", [False, True], ids=["new-geometry", "older-tie"])
def test_replace_changes_geometry_life_and_time_key(compete: bool) -> None:
    """Replacement restarts life and the arming key while keeping setup identity."""
    orders = [_card("long", "limit", 99, life=2)]
    if compete:
        orders.append(_card("long", "limit", 97))
    result = _run(
        orders,
        [_QUIET, _QUIET, (100, 100, 98.5, 100), (97.5, 104.2, 97, 100)],
        actions=[
            ReplaceOrder(
                1, 0, entry_level=98, stop_level=95.5, target_price=104, pending_bars=2
            )
        ],
    )
    assert OrderEvent("replaced", 0, 1, setup_id=0) in result.events
    if compete:
        _assert_outcomes(result, (0, "skipped_busy", 3), (1, "filled", 3))
        assert result.open_at_end[0].entry_price == 97
        return
    _assert_outcomes(result, (0, "filled", 3))
    (trade,) = result.trades
    assert (trade.setup_id, trade.intent.bar, trade.initial_stop) == (0, 0, 95.5)
    assert (trade.entry_price, trade.exits[0].price) == (98, 104)
    print(
        "REPLACEMENT | expected entry 98, SL 95.5, TP 104 | engine",
        trade.entry_price,
        trade.initial_stop,
        trade.exits[0].price,
    )


@pytest.mark.parametrize("close_bar", [1, 2], ids=["same-row", "later-row"])
def test_terminal_actions_are_noops(close_bar: int) -> None:
    """Later cancel and invalid replacement leave an earlier fill and trade intact."""
    orders = [_card("long", "limit", 100), _card("long", "limit", 99, life=1)]
    bars = [_QUIET, (100, 110, 99.5, 100), (100, 100, 98, 100)]
    original = _run(orders, bars)
    result = _run(
        orders,
        bars,
        actions=[
            ReplaceOrder(
                close_bar, 0, entry_level=nan, stop_level=nan, pending_bars=-1
            ),
            CancelOrder(close_bar, 0),
            CancelOrder(close_bar, 1),
            ReplaceOrder(close_bar, 1, entry_level=nan, stop_level=nan),
        ],
    )
    _assert_outcomes(result, (0, "filled", 1), (1, "expired", 1))
    assert result == original
    assert result.trades[0].setup_id == 0


@pytest.mark.parametrize(
    "action",
    [
        CancelOrder(1, 42),
        ReplaceOrder(1, 42, entry_level=99, stop_level=95, target_price=104),
    ],
    ids=["cancel", "replace"],
)
def test_unknown_setup_id_names_id(action: CardOrderAction) -> None:
    """Both close APIs name an unknown setup before touching replacement fields."""
    with pytest.raises(ValueError, match="unknown setup id 42") as error:
        _run([_card("long", "limit", 98)], [_QUIET, _QUIET], actions=[action])
    print(f"UNKNOWN | expected unknown setup id 42 | engine {error.value}")


def test_legacy_combined_cap() -> None:
    """A legacy resting order still takes the only pending-plus-open slot."""
    first = OrderIntent(0, "long", "limit", 99, 93, 103, 109, 0.01)
    second = StopIntent(0, "short", 99, 104, 2, 0.01)
    orders: list[Intent] = [first, second]
    result = _run(orders, [_QUIET, _QUIET])
    assert result.events == (
        OrderEvent("placed", 0, 0),
        OrderEvent("skipped_busy", 1, 0),
        OrderEvent("expired", 0, 1, reason="end_of_data"),
    )
    assert result.skipped_by_max_open == 1
    assert result.setup_outcomes == ()
    print(f"LEGACY | expected one cap skip | engine {result.skipped_by_max_open}")


@pytest.mark.parametrize("start_bar", [0, 1], ids=["processed", "ignored"])
def test_mixed_intent_families_raise(start_bar: int) -> None:
    """Reject CardIntent mixed with legacy, even if one intent is ignored."""
    card = _card("long", "limit", 99)
    legacy = OrderIntent(1, "long", "market", None, 95, 105, 110, 0.01)
    orders: list[Intent] = [card, legacy]
    config = replace(_CONFIG, start_bar=start_bar)
    with pytest.raises(ValueError, match="CardIntent.*OrderIntent.*StopIntent"):
        _run(orders, [_QUIET] * 3, config=config)


@pytest.mark.parametrize(
    "same_close", [True, False], ids=["within-batch", "later-batch"]
)
def test_policy_rejects_mixed_intent_families(same_close: bool) -> None:
    """Reject a policy's mixed batch or its later switch to another family."""
    card = _card("long", "limit", 99)
    legacy = StopIntent(0 if same_close else 1, "long", 105, 95, 2, 0.01)

    class Policy:
        def on_bar(self, bar: int, events: Sequence[OrderEvent]) -> Sequence[Intent]:
            return tuple(order for order in (card, legacy) if order.bar == bar)

    with pytest.raises(ValueError, match="CardIntent.*OrderIntent.*StopIntent"):
        run_policy(_candles([_QUIET] * 3), Policy(), np.ones(3), _CONFIG)


def test_policy_actions_match_precomputed_close_schedule() -> None:
    """Expose setup IDs to callbacks and apply their actions before new intents."""
    initial = _card("long", "limit", 99)
    amended = _card("long", "limit", 97)
    next_order = _card("long", "limit", 98, bar=1)
    replacement = ReplaceOrder(1, 1, entry_level=99.5, stop_level=94, target_price=105)
    records: dict[int, tuple[OrderEvent, ...]] = {}

    class Policy:
        def on_bar(
            self, bar: int, events: Sequence[OrderEvent]
        ) -> Sequence[CardIntent | CardOrderAction]:
            records[bar] = tuple(events)
            if bar == 0:
                return (initial, amended)
            if bar == 1:
                placed, other = events
                assert placed.setup_id == 0
                assert other.setup_id == replacement.setup_id
                return (next_order, CancelOrder(bar, placed.setup_id), replacement)
            return ()

    bars = [_QUIET, _QUIET, (100, 100, 97.5, 100)]
    result = run_policy(_candles(bars), Policy(), np.ones(3), _CONFIG)
    fixed = _run(
        [initial, amended, next_order],
        bars,
        actions=[CancelOrder(1, 0), replacement],
    )
    assert result == fixed
    assert [event.kind for event in records[2]] == [
        "cancelled",
        "replaced",
        "placed",
        "filled",
        "skipped_busy",
    ]
    _assert_outcomes(
        result, (0, "cancelled", 1), (1, "filled", 2), (2, "skipped_busy", 2)
    )


def test_replace_rounds_all_levels_before_the_next_touch() -> None:
    initial = _card("long", "limit", 99)
    replacement = ReplaceOrder(
        1, 0, entry_level=99.505, stop_level=94.505, target_price=104.505
    )

    class Policy:
        def on_bar(
            self, bar: int, events: Sequence[OrderEvent]
        ) -> Sequence[CardIntent | CardOrderAction]:
            if bar == 0:
                return (initial,)
            if bar == replacement.bar:
                return (replacement,)
            return ()

    touch = (100, 100, 99.51, 100)
    bars = [_QUIET, touch, touch, (104.50, 104.51, 104.50, 104.51)]
    result = run_policy(_candles(bars), Policy(), np.ones(len(bars)), _CONFIG)
    assert result == _run([initial], bars, actions=[replacement])
    assert result.events == (
        OrderEvent("placed", 0, 0, setup_id=0),
        OrderEvent("replaced", 0, 1, setup_id=0),
        OrderEvent("filled", 0, 2, 99.51, setup_id=0),
        OrderEvent("closed", 0, 3, 104.51, "tp", setup_id=0),
    )
    (trade,) = result.trades
    assert (trade.entry_price, trade.initial_stop, trade.exits[0].price) == (
        99.51,
        94.50,
        104.51,
    )
    assert (
        trade.intent.entry_level,
        trade.intent.stop_level,
        trade.intent.target_price,
    ) == (99.505, 94.505, 104.505)


def test_setup_identity_ignores_presimulation_intents() -> None:
    """Preserve the precomputed index while allocating IDs only at submission."""
    result = _run(
        [_card("long", "limit", 99), _card("long", "market", None, bar=1)],
        [_QUIET] * 3,
        config=replace(_CONFIG, start_bar=1),
    )
    _assert_outcomes(result, (0, "filled", 2))
    assert result.ignored_intents == 1
    assert result.setup_outcomes[0].intent_index == 1


@pytest.mark.parametrize("life", [0, -1, True, 1.5])
def test_pending_bars_must_be_a_positive_integer(life: object) -> None:
    """Reject zero, Boolean and non-integral life overrides."""
    with pytest.raises(ValueError, match="pending_bars"):
        _card("long", "stop", 105, life=cast(int, life))


def test_market_rejects_pending_bars_override() -> None:
    """Only a limit or stop accepts an explicit pending life."""
    with pytest.raises(ValueError, match="market.*pending_bars"):
        _card("long", "market", None, life=2)


def test_live_replacement_validates_card_geometry() -> None:
    """A live replacement must satisfy CardIntent level and target rules."""
    order = _card("long", "limit", 99)
    action = ReplaceOrder(1, 0, entry_level=98, stop_level=99, target_price=104)
    with pytest.raises(ValueError, match="entry_level.*stop_level"):
        _run([order], [_QUIET] * 3, actions=[action])


@pytest.mark.parametrize(
    "rows", [(2, 1), (0,), (4,)], ids=["unsorted", "too-early", "too-late"]
)
def test_precomputed_action_rows_are_validated(rows: tuple[int, ...]) -> None:
    """Sorted action rows must lie in the input range from start_bar."""
    config = replace(_CONFIG, start_bar=1)
    with pytest.raises(ValueError, match="action bar"):
        _run(
            [],
            [_QUIET] * 4,
            config=config,
            actions=[CancelOrder(row, 0) for row in rows],
        )


def test_policy_action_must_name_current_bar() -> None:
    """The policy cannot schedule an action for a different close."""

    class Policy:
        def on_bar(
            self, bar: int, events: Sequence[OrderEvent]
        ) -> Sequence[CancelOrder]:
            return (CancelOrder(bar + 1, 0),)

    with pytest.raises(
        ValueError, match="policy action bar 1 must match current bar 0"
    ):
        run_policy(_candles([_QUIET] * 2), Policy(), np.ones(2), _CONFIG)
