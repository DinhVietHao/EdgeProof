import pytest
from engine.cards import batch1_signals
from engine.indicators import atr
from engine.sim import Direction

from ._fixtures import BASE, SIDES, UP_BAR, Bar, candles

_CONGESTION: tuple[Bar, ...] = ((10, 14, 9, 9),) * 3
_BREAKOUT: Bar = (10, 11, 7, 8)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("body", "grade"), [(1, "weak"), (1.5, "medium"), (2, "strong")]
)
def test_h041_inside_edge_breakout_anchor_strength_and_bid_levels(
    side: Direction, body: float, grade: str
) -> None:
    data = candles((*BASE, UP_BAR, *_CONGESTION, _BREAKOUT, (8, 11, 7, 8 + body)), side)
    result = batch1_signals(data)
    (signal,) = result.signals["H-041"]
    assert (signal.side, signal.signal_index, signal.anchor_index) == (side, 19, 17)
    assert signal.setup_ids == ()
    assert signal.tags == (grade,)
    assert result.h1_swing.state[19] == (-1 if side == "long" else 1)
    offset = 0.02 * atr(data.high, data.low, data.close)[19]
    if side == "long":
        assert signal.entry_bid == data.high[19] + offset
        assert signal.sl_bid == data.low[19] - offset
    else:
        assert signal.entry_bid == data.low[19] - offset
        assert signal.sl_bid == data.high[19] + offset


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("prefix", "signal"),
    [
        (BASE, (8, 11, 7, 8)),
        (((9, 12, 8, 9),) * 4, (8, 11, 7, 10)),
    ],
    ids=["doji", "atr_warmup"],
)
def test_h041_rejects_doji_and_atr_warmup(
    side: Direction, prefix: tuple[Bar, ...], signal: Bar
) -> None:
    assert not batch1_signals(
        candles((*prefix, UP_BAR, *_CONGESTION, _BREAKOUT, signal), side)
    ).signals["H-041"]


@pytest.mark.parametrize("side", SIDES)
def test_h041_requires_three_inside_bars_and_a_defined_matching_anchor(
    side: Direction,
) -> None:
    data = candles((*BASE, *((9, 11, 8, 8),) * 3, (10, 11, 6, 7), (8, 11, 7, 10)), side)
    assert not batch1_signals(data).signals["H-041"]
    data = candles((*BASE, UP_BAR, *_CONGESTION[:2], _BREAKOUT, (8, 11, 7, 10)), side)
    assert not batch1_signals(data).signals["H-041"]


_RUN: tuple[Bar, ...] = ((12, 13, 9, 9.5), (10, 11, 7, 7.5))


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("bar", "tags"),
    [((7, 10, 6, 10), ("full_reversal",)), ((9, 10, 6, 7), ())],
    ids=["full_reversal", "half_range_bearish_body"],
)
def test_h043_maximal_run_uses_pre_run_anchor_and_strict_trend_bar(
    side: Direction, bar: Bar, tags: tuple[str, ...]
) -> None:
    result = batch1_signals(candles((*BASE, UP_BAR, *_RUN, bar), side))
    (signal,) = result.signals["H-043"]
    assert (signal.side, signal.signal_index, signal.anchor_index, signal.tags) == (
        side,
        17,
        14,
        tags,
    )
    assert result.h1_swing.state[17] == (-1 if side == "long" else 1)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("anchor", "last_run", "signal"),
    [
        (UP_BAR, (9.5, 9.5, 9, 9), (7, 10, 6, 10)),
        (BASE[0], _RUN[-1], (7, 10, 6, 10)),
        (UP_BAR, _RUN[-1], (6, 6, 6, 6)),
        (UP_BAR, _RUN[-1], (7, 10, 7, 10)),
    ],
    ids=["own_atr_size", "undefined_anchor", "zero_range", "equal_low"],
)
def test_h043_rejects_nonqualifying_run_or_signal(
    side: Direction, anchor: Bar, last_run: Bar, signal: Bar
) -> None:
    data = candles((*BASE, anchor, _RUN[0], last_run, signal), side)
    assert not batch1_signals(data).signals["H-043"]
