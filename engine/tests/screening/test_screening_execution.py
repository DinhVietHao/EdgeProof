"""Synthetic paired-minute fixtures for ET17 decision execution."""

from dataclasses import replace
from datetime import date
from fractions import Fraction
from typing import cast

import pytest
from engine.screening import MINUTE_MS
from engine.screening.clock import session_bin
from engine.screening.data import OHLC, Instrument, M1Pair, M1Row, pair_minutes
from engine.screening.execution import (
    Decision,
    Expiry,
    Fill,
    NoOrder,
    Split,
    execution_intervals,
)


def _et17(day: int) -> int:
    return session_bin(date(2021, 1, day)).close_ms


def _pair(label: int, bid: int, ask: int | None) -> M1Pair:
    bid_row = M1Row(label, OHLC(bid, bid, bid, bid), Fraction(0))
    asks = () if ask is None else (M1Row(label, OHLC(ask, ask, ask, ask), Fraction(0)),)
    return next(pair_minutes((bid_row,), asks))


@pytest.mark.parametrize(
    "wait", [0, 1439 * MINUTE_MS], ids=["at-T", "at-D-minus-minute"]
)
def test_fill_uses_open_and_records_wait_and_prices(wait: int) -> None:
    start, deadline = _et17(4), _et17(5)
    label = start + wait
    bid = M1Row(label, OHLC(100000, 200000, 100000, 200000), Fraction(0))
    ask = M1Row(label, OHLC(100001, 200001, 100001, 200001), Fraction(0))
    (interval,) = execution_intervals(
        Split(start, deadline),
        Instrument.EURUSD,
        [Decision(start, 3)],
        pair_minutes([bid], [ask]),
    )
    assert interval.event == Fill(
        start,
        label,
        "buy",
        3,
        Fraction(1),
        Fraction(100001, 100000),
        Fraction(100001, 100000),
        False,
        wait,
    )
    assert interval.holding_thirds == 3


def test_deadline_quote_cannot_fill_expired_order_or_use_previous_quotes() -> None:
    start, deadline, end = _et17(4), _et17(5), _et17(6)
    intervals = tuple(
        execution_intervals(
            Split(start, end),
            Instrument.EURUSD,
            [Decision(start, 3), Decision(deadline, -1)],
            [_pair(start - MINUTE_MS, 100000, 100001), _pair(deadline, 100001, 100002)],
        )
    )
    assert intervals[0].event == Expiry(start, deadline, 3, "expired")
    assert intervals[0].holding_thirds == 0
    assert intervals[0].mark is None
    event = intervals[1].event
    assert isinstance(event, Fill)
    assert (event.timestamp_ms, event.delta_thirds, event.side) == (
        deadline,
        -1,
        "sell",
    )


def test_skips_closed_hours_and_invalid_open_pairs_then_flags_zero_spread() -> None:
    start, end = _et17(4), _et17(5)
    reopen = start + 60 * MINUTE_MS
    minutes = [
        _pair(start, 1000, 1001),
        _pair(reopen, 1001, 1000),
        _pair(reopen + MINUTE_MS, 1000, None),
        _pair(reopen + 2 * MINUTE_MS, 0, 1001),
        _pair(reopen + 3 * MINUTE_MS, cast(int, Fraction(10001, 10)), 1001),
        _pair(reopen + 4 * MINUTE_MS, 1001, 1001),
    ]
    (interval,) = execution_intervals(
        Split(start, end), Instrument.XAUUSD, [Decision(start, 1)], minutes
    )
    fill = interval.event
    assert isinstance(fill, Fill)
    assert fill.timestamp_ms == reopen + 4 * MINUTE_MS
    assert fill.wait_ms == 64 * MINUTE_MS
    assert (
        fill.bid
        == fill.ask
        == fill.price
        == fill.stressed_price
        == Fraction(1001, 1000)
    )
    assert fill.zero_spread


def test_flip_is_single_order_and_trims_use_signed_delta() -> None:
    instants = tuple(_et17(day) for day in range(4, 9))
    targets = (3, -3, -2, 0)
    intervals = tuple(
        execution_intervals(
            Split(instants[0], instants[-1]),
            Instrument.EURUSD,
            [
                Decision(t, target)
                for t, target in zip(instants[:-1], targets, strict=True)
            ],
            [_pair(t, 100000, 100002) for t in instants[:-1]],
        )
    )
    assert [interval.holding_thirds for interval in intervals] == list(targets)
    fills = [
        interval.event for interval in intervals if isinstance(interval.event, Fill)
    ]
    assert [(fill.side, fill.delta_thirds, fill.price) for fill in fills] == [
        ("buy", 3, Fraction(50001, 50000)),
        ("sell", -6, Fraction(1)),
        ("buy", 1, Fraction(50001, 50000)),
        ("buy", 2, Fraction(50001, 50000)),
    ]


def test_no_order_and_terminal_decision_without_a_fill_window() -> None:
    start, t, end = _et17(4), _et17(5), _et17(6)
    first, terminal = execution_intervals(
        Split(start, end),
        Instrument.EURUSD,
        [Decision(start, 0), Decision(t, 3), Decision(end, -3)],
        [_pair(t, 100000, 100002)],
    )
    assert first.event == NoOrder(start, 0)
    assert isinstance(terminal.event, Fill)
    assert terminal.terminal_event == Expiry(end, end, -6, "split_end")
    assert terminal.holding_thirds == 3


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (_et17(4) + 1, _et17(5)),
        (_et17(4), _et17(4) + 1),
        (_et17(4), _et17(4) + MINUTE_MS),
        (_et17(9), _et17(11)),
        (_et17(8), _et17(10)),
    ],
    ids=[
        "start-offset",
        "end-one-ms",
        "end-one-minute",
        "saturday-start",
        "sunday-end",
    ],
)
def test_f02_split_requires_weekday_et17_endpoints(start: int, end: int) -> None:
    with pytest.raises(ValueError, match="must be a weekday ET17 instant"):
        Split(start, end)


@pytest.mark.parametrize("side", ["ask", "bid"])
def test_f03_injected_pair_rejects_stale_side_label(side: str) -> None:
    start, end = 1710190800000, 1710277200000
    pair = _pair(start, 100000, 100002)
    row = pair.ask if side == "ask" else pair.bid
    assert row is not None
    with pytest.raises(
        ValueError, match=rf"{side} timestamp .* differs from pair label"
    ):
        stale_row = replace(row, timestamp_ms=start - MINUTE_MS)
        bad_pair = (
            replace(pair, ask=stale_row)
            if side == "ask"
            else replace(pair, bid=stale_row)
        )
        tuple(
            execution_intervals(
                Split(start, end), Instrument.EURUSD, [Decision(start, 1)], [bad_pair]
            )
        )


@pytest.mark.parametrize("target", [True, -4, 4, 1.0])
def test_target_requires_integer_thirds(target: int) -> None:
    with pytest.raises(ValueError, match="invalid target thirds"):
        Decision(_et17(4), target)


@pytest.mark.parametrize(
    "labels",
    [
        (_et17(4) - MINUTE_MS,),
        (_et17(4) + MINUTE_MS,),
        (_et17(9),),
        (_et17(12),),
        (_et17(5), _et17(4)),
        (_et17(4), _et17(4)),
        (float(_et17(4)),),
    ],
    ids=[
        "before-start",
        "not-ET17",
        "Saturday",
        "after-end",
        "decreasing",
        "duplicate",
        "float",
    ],
)
def test_invalid_decisions_raise(labels: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="decision"):
        tuple(
            execution_intervals(
                Split(_et17(4), _et17(11)),
                Instrument.EURUSD,
                [Decision(label, 1) for label in labels],
                (),
            )
        )


@pytest.mark.parametrize("offset", [0, MINUTE_MS])
def test_no_quotes_at_or_after_split_end_even_without_orders(offset: int) -> None:
    start, end = _et17(4), _et17(5)
    with pytest.raises(ValueError, match="minute label .* split end"):
        tuple(
            execution_intervals(
                Split(start, end),
                Instrument.EURUSD,
                (),
                [_pair(start, 100000, 100001), _pair(end + offset, 100000, 100001)],
            )
        )
