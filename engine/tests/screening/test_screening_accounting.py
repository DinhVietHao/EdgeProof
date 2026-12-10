"""Hand-accounted screening books against synthetic paired quotes."""

from datetime import date
from fractions import Fraction

import pytest
from engine.screening import MINUTE_MS
from engine.screening.accounting import Inconclusive, Valuation, account_screening
from engine.screening.clock import session_bin
from engine.screening.data import (
    OHLC,
    Instrument,
    M1Pair,
    M1Row,
    SwapMode,
    SwapSpec,
    pair_minutes,
)
from engine.screening.execution import Decision, Expiry, Mark, Split


def _et17(day: int, month: int = 1) -> int:
    return session_bin(date(2021, month, day)).close_ms


def _row(label: int, opening: int, closing: int) -> M1Row:
    return M1Row(
        label,
        OHLC(opening, max(opening, closing), min(opening, closing), closing),
        Fraction(0),
    )


def _pair(
    label: int, bid: int, ask: int, *, close: tuple[int, int] | None = None
) -> M1Pair:
    bid_close, ask_close = close if close is not None else (bid, ask)
    return next(
        pair_minutes([_row(label, bid, bid_close)], [_row(label, ask, ask_close)])
    )


_FX = SwapSpec(
    Instrument.EURUSD,
    "USD",
    SwapMode.POINTS,
    Fraction(-2),
    Fraction(1),
    Fraction(1, 10),
    Fraction(100_000),
    (1, 1, 3, 1, 1),
)
_JPY = SwapSpec(
    Instrument.USDJPY,
    "JPY",
    SwapMode.POINTS,
    Fraction("6.73"),
    Fraction("-21.38"),
    Fraction("0.001"),
    Fraction(100_000),
    (1, 1, 3, 1, 1),
)
_GER40 = SwapSpec(
    Instrument.DEUIDXEUR,
    "EUR",
    SwapMode.CURRENCY_SYMBOL,
    Fraction("-4.0107"),
    Fraction("0.4266"),
    Fraction("0.01"),
    Fraction(1),
    (1, 1, 1, 1, 3),
)
_BRENT = SwapSpec(
    Instrument.BRENTCMDUSD,
    "USD",
    SwapMode.POINTS,
    Fraction("55.8963"),
    Fraction("-112.6407"),
    Fraction("0.001"),
    Fraction(1000),
    (1, 1, 1, 1, 3),
)
_GOLD = SwapSpec(
    Instrument.XAUUSD,
    "USD",
    SwapMode.POINTS,
    Fraction("-66.91"),
    Fraction("29.44"),
    Fraction("0.01"),
    Fraction(100),
    (1, 1, 3, 1, 1),
)
_GBP = SwapSpec(
    Instrument.GBPUSD,
    "USD",
    SwapMode.POINTS,
    Fraction("-3.65"),
    Fraction("-3.64"),
    Fraction("0.00001"),
    Fraction(100_000),
    (1, 1, 3, 1, 1),
)


def test_hand_accounted_two_week_journal() -> None:
    monday, wednesday, friday, second_tuesday = (_et17(d) for d in (4, 6, 8, 12))
    sunday = _et17(10)
    result = account_screening(
        Split(monday, _et17(15)),
        _FX,
        [
            Decision(monday, 3),
            Decision(wednesday, 1),
            Decision(friday, -2),
            Decision(second_tuesday, 0),
        ],
        iter(
            [
                _pair(monday, 900_000, 1_100_000),
                _pair(wednesday, 1_200_000, 1_400_000),
                _pair(sunday, 800_000, 1_000_000),
                _pair(second_tuesday, 600_000, 800_000),
            ]
        ),
    )
    assert [fill.timestamp_ms for fill in result.fills] == [
        monday,
        wednesday,
        sunday,
        second_tuesday,
    ]
    assert [fill.delta_thirds for fill in result.fills] == [3, -2, -3, 2]
    assert result.fills[2].wait_ms == 172_800_000
    assert [checkpoint.timestamp_ms for checkpoint in result.checkpoints] == [
        _et17(d) for d in (5, 6, 7, 8, 11, 12, 13, 14, 15)
    ]
    assert [checkpoint.holding_thirds for checkpoint in result.checkpoints] == [
        3,
        3,
        1,
        1,
        -2,
        -2,
        0,
        0,
        0,
    ]
    assert [checkpoint.x1 for checkpoint in result.checkpoints] == [
        Valuation(Fraction(-1, 5), Fraction(-56, 5), Fraction(-6, 5)),
        Valuation(Fraction(-3, 5), Fraction(-59, 5), Fraction(-9, 5)),
        Valuation(Fraction(-1, 15), Fraction(-58, 15), Fraction(7, 15)),
        Valuation(Fraction(-1, 15), Fraction(-59, 15), Fraction(2, 5)),
        Valuation(Fraction(1, 15), Fraction(62, 15), Fraction(-28, 15)),
        Valuation(Fraction(1, 15), Fraction(21, 5), Fraction(-9, 5)),
        Valuation(Fraction(0), Fraction(-17, 15), Fraction(-17, 15)),
        Valuation(Fraction(0), Fraction(-17, 15), Fraction(-17, 15)),
        Valuation(Fraction(0), Fraction(-17, 15), Fraction(-17, 15)),
    ]
    assert [checkpoint.x2 for checkpoint in result.checkpoints] == [
        Valuation(Fraction(-2, 5), Fraction(-62, 5), Fraction(-12, 5)),
        Valuation(Fraction(-6, 5), Fraction(-68, 5), Fraction(-18, 5)),
        Valuation(Fraction(-2, 15), Fraction(-32, 5), Fraction(-31, 15)),
        Valuation(Fraction(-2, 15), Fraction(-98, 15), Fraction(-11, 5)),
        Valuation(Fraction(1, 15), Fraction(8, 15), Fraction(-82, 15)),
        Valuation(Fraction(1, 15), Fraction(3, 5), Fraction(-27, 5)),
        Valuation(Fraction(0), Fraction(-27, 5), Fraction(-27, 5)),
        Valuation(Fraction(0), Fraction(-27, 5), Fraction(-27, 5)),
        Valuation(Fraction(0), Fraction(-27, 5), Fraction(-27, 5)),
    ]
    assert result.x1.final_cash == Fraction(-17, 15)
    assert result.x2.final_cash == Fraction(-27, 5)
    assert result.x1.status == result.x2.status == "ok"


@pytest.mark.parametrize(
    ("swap", "day", "thirds", "native", "amounts"),
    [
        (_JPY, 6, -2, "JPY", (Fraction(-1069, 25000), Fraction(-1069, 12500))),
        (_GER40, 8, 3, "EUR", (Fraction(-120321, 10000), Fraction(-120321, 5000))),
        (
            _BRENT,
            8,
            3,
            "USD",
            (Fraction(1676889, 10000000), Fraction(1676889, 10000000)),
        ),
        (_GOLD, 6, 3, "USD", (Fraction(-20073, 10000), Fraction(-20073, 5000))),
        (_GBP, 5, 3, "USD", (Fraction(-73, 2000000), Fraction(-73, 1000000))),
        (_GBP, 5, -3, "USD", (Fraction(-91, 2500000), Fraction(-91, 1250000))),
    ],
    ids=["USDJPY", "GER40", "Brent", "gold", "GBPUSD-long", "GBPUSD-short"],
)
def test_broker_swap_sign_triples_and_profit_currency(
    swap: SwapSpec,
    day: int,
    thirds: int,
    native: str,
    amounts: tuple[Fraction, Fraction],
) -> None:
    start, end = _et17(day - 1), _et17(day)
    quote = _pair(start + 12 * 60 * MINUTE_MS, 100000, 100002)
    result = account_screening(
        Split(start, end), swap, [Decision(start, thirds)], [quote]
    )
    (checkpoint,) = result.checkpoints
    assert result.profit_currency == native
    assert (checkpoint.x1.swap, checkpoint.x2.swap) == amounts
    assert result.x1.status == result.x2.status == "ok"


def test_holiday_without_quotes_charges_swap_and_marks_stale() -> None:
    t, holiday, end = (_et17(d, 12) for d in (22, 24, 27))
    result = account_screening(
        Split(t, end),
        _FX,
        [Decision(t, 3)],
        [_pair(t, 100000, 100002), _pair(end - MINUTE_MS, 101000, 101002)],
    )
    thursday, friday, monday = result.checkpoints
    assert friday.timestamp_ms == holiday
    assert friday.x1.swap == Fraction(-1, 5)
    assert thursday.mark == friday.mark == Mark(t + MINUTE_MS, Fraction(100001, 100000))
    assert friday.stale and friday.stale_ms == holiday - t - MINUTE_MS
    assert monday.mark == Mark(end, Fraction(101001, 100000))
    assert not monday.stale and monday.stale_ms == 0


def test_mark_uses_valid_scheduled_closes_and_stale_terminal_is_inconclusive() -> None:
    start, first, end = (_et17(d) for d in (4, 5, 6))
    result = account_screening(
        Split(start, end),
        _GOLD,
        [Decision(start, 3), Decision(first, 0)],
        [
            _pair(start + 60 * MINUTE_MS, 1000, 1002),
            _pair(first - MINUTE_MS, 2002, 2000, close=(2000, 2002)),
            _pair(first, 5000, 5002),
            _pair(end - MINUTE_MS, 3002, 3000),
        ],
    )
    initial, terminal = result.checkpoints
    assert initial.mark == terminal.mark == Mark(first, Fraction(2001, 1000))
    assert not initial.stale and initial.stale_ms == 0
    assert terminal.stale and terminal.stale_ms == end - first
    assert terminal.holding_thirds == 3
    assert result.expiries == (Expiry(first, end, -3, "expired"),)
    assert (
        result.x1.issues
        == result.x2.issues
        == (Inconclusive("missing_terminal_mark", end),)
    )
    assert result.x1.status == result.x2.status == "inconclusive"


def test_open_only_fill_keeps_accruing_with_no_mark_ever_then_recovers_mark() -> None:
    t, c, end = (_et17(d) for d in (4, 5, 6))
    result = account_screening(
        Split(t, end),
        _FX,
        [Decision(t, 1)],
        [_pair(t, 100000, 100002, close=(100003, 100002)), _pair(c, 100001, 100001)],
    )
    missing, recovered = result.checkpoints
    assert missing.mark is None and missing.stale_ms is None
    assert missing.x1.swap == Fraction(-1, 15) and missing.x1.nav is None
    assert recovered.mark == Mark(c + MINUTE_MS, Fraction(100001, 100000))
    assert recovered.x1.nav is not None
    assert result.x1.issues == result.x2.issues == (Inconclusive("missing_mark", c),)


def test_checkpoint_precedes_fill_at_same_instant() -> None:
    start, c, end = (_et17(d) for d in (4, 5, 6))
    result = account_screening(
        Split(start, end),
        _FX,
        [Decision(c, 3)],
        [_pair(c - MINUTE_MS, 100000, 100002), _pair(c, 200000, 200002)],
    )
    before, after = result.checkpoints
    assert before.mark == Mark(c, Fraction(100001, 100000))
    assert before.holding_thirds == 0 and before.x1 == Valuation(
        Fraction(0),
        Fraction(0),
        Fraction(0),
    )
    assert result.fills[0].timestamp_ms == c
    assert after.holding_thirds == 3 and after.mark == Mark(
        c + MINUTE_MS,
        Fraction(200001, 100000),
    )
    assert after.x1.swap == Fraction(-3, 5)


@pytest.mark.parametrize("ask", [300000, 300002], ids=["zero", "negative"])
def test_nonpositive_stress_only_invalidates_x2(ask: int) -> None:
    t, end = (_et17(d) for d in (4, 5))
    result = account_screening(
        Split(t, end),
        _FX,
        [Decision(t, -3)],
        [_pair(t, 100000, ask)],
    )
    (fill,) = result.fills
    (checkpoint,) = result.checkpoints
    assert fill.stressed_price <= 0
    assert result.x1.status == "ok"
    assert result.x2.status == "inconclusive"
    assert result.x2.issues == (Inconclusive("nonpositive_stressed_fill", t),)
    assert checkpoint.x1.cash == Fraction(11, 10)
    assert checkpoint.x2 == Valuation(Fraction(1, 10), None, None)


@pytest.mark.parametrize("include_end_decision", [False, True])
def test_f01_deadline_at_split_end_expires_before_terminal_decision(
    include_end_decision: bool,
) -> None:
    start, end = 1710190800000, 1710277200000
    decisions = [Decision(start, 1)]
    expected = [Expiry(start, end, 1, "expired")]
    if include_end_decision:
        decisions.append(Decision(end, -1))
        expected.append(Expiry(end, end, -1, "split_end"))
    result = account_screening(Split(start, end), _FX, decisions, ())
    assert result.expiries == tuple(expected)
    assert result.fills == ()
    assert result.holding_thirds == 0
    assert len(result.checkpoints) == 1


def test_f07_flatten_does_not_restore_unavailable_x2_balances() -> None:
    start, flatten, end = (_et17(day) for day in (4, 5, 6))
    result = account_screening(
        Split(start, end),
        _FX,
        [Decision(start, -3), Decision(flatten, 0)],
        [_pair(start, 100000, 300000), _pair(flatten, 100000, 100000)],
    )
    sell, buy = result.fills
    assert sell.stressed_price == 0
    assert buy.stressed_price == 1
    before, after = result.checkpoints
    assert before.x2 == Valuation(Fraction(1, 10), None, None)
    assert after.holding_thirds == result.holding_thirds == 0
    assert after.x2 == Valuation(Fraction(0), None, None)
    assert result.x2.final_cash is None
    assert result.x2.issues == (Inconclusive("nonpositive_stressed_fill", start),)
    assert after.x1 == Valuation(Fraction(0), Fraction(1, 10), Fraction(1, 10))
    assert result.x1.final_cash == Fraction(1, 10)
    assert result.x1.status == "ok"


def test_currency_symbol_divides_by_contract_and_zero_ratio_waives_charge() -> None:
    start, end = _et17(6), _et17(8)
    spec = SwapSpec(
        Instrument.DEUIDXEUR,
        "EUR",
        SwapMode.CURRENCY_SYMBOL,
        Fraction(-9),
        Fraction(1),
        Fraction(1, 10),
        Fraction(4),
        (1, 1, 1, 0, 3),
    )
    result = account_screening(
        Split(start, end),
        spec,
        [Decision(start, 2)],
        [_pair(start + 12 * 60 * MINUTE_MS, 100000, 100002)],
    )
    thursday, friday = result.checkpoints
    assert thursday.x1.swap == 0
    assert friday.x1.swap == Fraction(-9, 2)
    assert friday.x2.swap == Fraction(-9)
