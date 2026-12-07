"""Verify R12 zone formation and first executable returns."""

from dataclasses import replace
from decimal import Decimal
from math import inf, nan, nextafter

import numpy as np
import pytest
from engine.cards import card_sim_config
from engine.cards.live_zones import (
    ZoneCandidate,
    filter_live_zones,
    first_touch_end_bar,
    is_zone_blocked,
)
from engine.sim import CardIntent, CostModel, Direction, run

from ._fixtures import Bar, candles


def _zone(setup_id: int = 0) -> ZoneCandidate:
    return ZoneCandidate(
        bottom=99, top=100, side="long", form_bar=2, origin_bar=1, setup_id=setup_id
    )


@pytest.mark.parametrize(
    ("side", "end_bar", "bottom", "blocked"),
    [
        ("long", 4, 99.5, True),
        ("long", None, 100.0, True),
        ("long", 3, 99.5, False),
        ("short", None, 99.5, False),
    ],
    ids=["live-overlap", "edge-contact", "at-end-close", "other-side"],
)
def test_single_candidate_admission(
    side: Direction, end_bar: int | None, bottom: float, blocked: bool
) -> None:
    prior = replace(_zone(), side=side, end_bar=end_bar)
    candidate = replace(_zone(1), form_bar=3, bottom=bottom, top=101)
    assert is_zone_blocked(candidate, [prior]) is blocked


@pytest.mark.parametrize(
    ("bottom", "forms"),
    [(100.0, False), (100.01, True), (nextafter(100.0, inf), True)],
    ids=["edge-contact", "one-tick-apart", "one-binary64-step-apart"],
)
def test_overlap_includes_edge_contact_with_exact_detection_levels(
    bottom: float, forms: bool
) -> None:
    old = _zone()
    new = replace(_zone(1), bottom=bottom, top=101, form_bar=3)
    assert filter_live_zones([old, new]) == ((old, new) if forms else (old,))


def test_zero_width_zone_blocks_on_contact() -> None:
    point = replace(_zone(), bottom=100)
    new = replace(_zone(1), form_bar=3)
    assert filter_live_zones([point, new]) == (point,)


def test_opposite_side_zones_form_independently() -> None:
    long = _zone()
    short = replace(_zone(1), side="short")
    assert filter_live_zones([short, long]) == (long, short)


def test_earliest_form_bar_wins_over_an_earlier_origin() -> None:
    earlier = replace(_zone(1), origin_bar=2)
    later = replace(_zone(), form_bar=3, origin_bar=0)
    assert filter_live_zones([later, earlier]) == (earlier,)


def test_same_close_orders_by_origin_then_setup_id() -> None:
    later_origin = replace(_zone(), origin_bar=2)
    higher_id = _zone(2)
    winner = _zone(1)
    assert filter_live_zones([higher_id, later_origin, winner]) == (winner,)


def test_unformed_zone_cannot_block_another_candidate() -> None:
    first = _zone()
    blocked = replace(_zone(1), form_bar=3, bottom=100, top=101)
    last = replace(_zone(2), form_bar=4, bottom=101, top=102)
    assert filter_live_zones([last, blocked, first]) == (first, last)


@pytest.mark.parametrize(
    ("end_bar", "forms"),
    [(5, False), (4, True), (None, False)],
    ids=["bar-before-end", "at-end-close", "live-through-data"],
)
def test_only_zones_live_at_candidate_close_block(
    end_bar: int | None, forms: bool
) -> None:
    old = replace(_zone(), end_bar=end_bar)
    new = replace(_zone(1), form_bar=4)
    assert filter_live_zones([new, old]) == ((old, new) if forms else (old,))


def test_zone_ending_at_formation_never_blocks() -> None:
    ends_at_formation = replace(_zone(), end_bar=2)
    same_close = _zone(1)
    assert filter_live_zones([ends_at_formation, same_close]) == (
        ends_at_formation,
        same_close,
    )


def test_detection_levels_are_converted_to_builtin_floats() -> None:
    zone = ZoneCandidate(
        bottom="99.125",
        top=Decimal("100.005"),
        side="long",
        form_bar=2,
        origin_bar=1,
        setup_id=0,
    )
    assert (zone.bottom, zone.top) == (99.125, 100.005)
    assert type(zone.bottom) is type(zone.top) is float


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("bottom", nan),
        ("top", inf),
        ("bottom", 101),
        ("top", object()),
        ("top", 10**400),
        ("side", "buy"),
        ("form_bar", -1),
        ("form_bar", 2.0),
        ("origin_bar", True),
        ("origin_bar", 3),
        ("end_bar", 1),
        ("end_bar", "3"),
        ("setup_id", -1),
    ],
    ids=[
        "nan",
        "infinite",
        "inverted",
        "not-convertible",
        "overflow",
        "side",
        "negative-form",
        "float-form",
        "bool-origin",
        "late-origin",
        "early-end",
        "string-end",
        "negative-id",
    ],
)
def test_invalid_zone_fields_raise_value_error(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        # Supply untyped data to exercise the runtime domain checks.
        replace(_zone(), **{field: value})  # type: ignore[arg-type]


def test_repeated_setup_id_is_rejected_within_a_hypothesis() -> None:
    first = _zone()
    later = replace(first, form_bar=3)
    with pytest.raises(ValueError, match="duplicate setup_id 0"):
        filter_live_zones([first, later])


_ARMING: Bar = (100, 101, 99, 100)
_MISS: Bar = (103, 104, 101, 103)
_TOUCH: Bar = (101, 103, 100, 101)
_LONG_LIMIT = CardIntent(0, "long", "limit", 100, 90, 0.01, target_multiple=2)
_LONG_MARKET = CardIntent(0, "long", "market", None, 90, 0.01, target_multiple=2)


@pytest.mark.parametrize(
    ("bars", "entry", "spread", "expected_bar", "expected_price"),
    [
        ([_ARMING, _MISS, _TOUCH], 100, [0, 0, 0], 2, 100),
        ([_ARMING, (98, 99, 97, 98)], 100, [0, 0], 1, 100),
        (
            [_ARMING, (101, 102, 99.80, 101), (101, 102, 99.90, 101)],
            100,
            [0, 0.30, 0.10],
            2,
            100,
        ),
        ([_ARMING, (101, 102, 100.01, 101), _TOUCH], 100.004, [0, 0, 0], 1, 100.01),
    ],
    ids=[
        "later-equality",
        "favorable-limit-gap",
        "buy-limit-spread",
        "rounded-buy-limit",
    ],
)
def test_first_touch_matches_fill_bar(
    bars: list[Bar],
    entry: float,
    spread: list[float],
    expected_bar: int,
    expected_price: float,
) -> None:
    data = candles(bars)
    config = card_sim_config(
        CostModel(np.asarray(spread, dtype=float), 0, 0, 0, 0, None)
    )
    intent = replace(_LONG_LIMIT, entry_level=entry, pending_bars=2)
    (outcome,) = run(data, [intent], np.ones(len(bars)), config).setup_outcomes

    assert (outcome.kind, outcome.bar, outcome.price) == (
        "filled",
        expected_bar,
        expected_price,
    )
    assert first_touch_end_bar(data, intent, config) == outcome.bar


@pytest.mark.parametrize(
    ("intents", "expected"),
    [
        (
            [_LONG_MARKET, replace(_LONG_LIMIT, bar=1)],
            [("filled", 1), ("skipped_busy", 2)],
        ),
        (
            [
                replace(_LONG_LIMIT, pending_bars=2),
                CardIntent(1, "short", "limit", 102, 110, 0.01, target_multiple=2),
            ],
            [("both_sides", 2), ("both_sides", 2)],
        ),
        (
            [replace(_LONG_LIMIT, bar=1), replace(_LONG_LIMIT, bar=1, entry_level=101)],
            [("skipped_busy", 2), ("filled", 2)],
        ),
    ],
    ids=["busy-at-open", "both-sides-touch", "loses-arbitration"],
)
def test_first_touch_matches_consumption_in_the_presence_of_other_orders(
    intents: list[CardIntent], expected: list[tuple[str, int]]
) -> None:
    data = candles([_ARMING, _MISS, _TOUCH])
    config = card_sim_config(CostModel(0, 0, 0, 0, 0, None))
    outcomes = run(data, intents, np.ones(len(data.ts)), config).setup_outcomes

    assert [(outcome.kind, outcome.bar) for outcome in outcomes] == expected
    for intent, outcome in zip(intents, outcomes, strict=True):
        assert first_touch_end_bar(data, intent, config) == outcome.bar


@pytest.mark.parametrize(
    ("intent", "touch", "reason"),
    [
        (
            CardIntent(0, "long", "stop", 101, 90, 0.01, target_price=105),
            (110, 111, 109, 110),
            "gap_invalid",
        ),
        (replace(_LONG_LIMIT, target_multiple=1e308), _TOUCH, "nonfinite_geometry"),
    ],
)
def test_first_touch_matches_rejection_bar(
    intent: CardIntent, touch: Bar, reason: str
) -> None:
    data = candles([_ARMING, touch])
    config = card_sim_config(CostModel(0, 0, 0, 0, 0, None))
    (outcome,) = run(data, [intent], np.ones(len(data.ts)), config).setup_outcomes

    assert (outcome.kind, outcome.bar, outcome.reason) == ("rejected", 1, reason)
    assert first_touch_end_bar(data, intent, config) == outcome.bar


@pytest.mark.parametrize(
    ("side", "touch"),
    [("long", (101, 102, 100, 101)), ("short", (99, 100, 98, 99))],
)
def test_first_touch_ignores_prices_after_order_life(
    side: Direction, touch: Bar
) -> None:
    miss: Bar = _MISS if side == "long" else (97, 99, 96, 97)
    data = candles([_ARMING, miss, touch])
    config = card_sim_config(CostModel(0, 0, 0, 0, 0, None))
    intent = replace(
        _LONG_LIMIT, direction=side, stop_level=90 if side == "long" else 110
    )
    (outcome,) = run(data, [intent], np.ones(len(data.ts)), config).setup_outcomes

    assert (outcome.kind, outcome.bar) == ("expired", 1)
    assert first_touch_end_bar(data, intent, config) is None
