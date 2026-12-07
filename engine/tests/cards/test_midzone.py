"""H-046 witnesses, visibility and exact raw detection bounds."""

from collections.abc import Sequence
from math import inf, nan, nextafter

import numpy as np
import pytest
from engine.cards import midzone
from engine.cards._swing import DOWN, UNDEFINED, UP, swing_series
from engine.data import Candles
from engine.sim import Direction

from ._fixtures import SIDES, Bar
from .test_engulfing import bid_candles, neighbors

ORIGIN, LEG_END, C1, C2, F = 5, 14, 15, 16, 17
QUIET: Bar = (100.25, 100.5, 100, 100.25)
C1_ROW: Bar = (100.75, 101.25, 100.25, 100.5)
C2_ROW: Bar = (101.125, 101.125, 99.125, 99.125)
FOLLOW: Bar = (100.5, 100.5, 98.5, 98.5)
REST: Bar = (99, 99.5, 98.5, 99)


def boundary_rows() -> list[Bar]:
    rows = [QUIET] * C1 + [C1_ROW, C2_ROW, FOLLOW, REST]
    rows[ORIGIN] = (100.25, 102.25, 100, 100.25)
    return rows


def wilder_rows() -> list[Bar]:
    quiet = (100, 100.25, 99.75, 100)
    rows = [quiet] * C1 + [
        (100, 100.125, 100, 100.0625),
        (100.125, 100.125, 99.125, 99.125),
        (100.3, 100.3, 98, 98),
        (100, 101, 98.3, 100),
    ]
    rows[ORIGIN] = (100, 103, 99.75, 100)
    rows[12] = (100, 100.25, 98.5, 100)
    rows[13] = (100.25, 100.75, 98.5, 100.25)
    return rows


def with_atr(
    monkeypatch: pytest.MonkeyPatch,
    rows: Sequence[Bar],
    side: Direction,
    values: dict[int, float] | None = None,
) -> tuple[Candles, midzone.MidzoneDetection]:
    source = bid_candles(rows, side)
    # Distinct ATR elsewhere makes a read from the wrong row visible.
    overrides = {LEG_END: 2.0, C2: 2.0, F: 2.0} | (values or {})
    atr_values = np.array([overrides.get(row, 11.0) for row in range(len(rows))])
    monkeypatch.setattr(midzone, "atr", lambda *_: atr_values)
    return source, midzone.detect_midzone(source)


def selected(detection: midzone.MidzoneDetection) -> midzone.MidzoneObservation:
    return next(o for o in detection.observations if o.pair.c2_bar == C2)


@pytest.mark.parametrize("side", SIDES)
def test_wilder_witnesses_and_post_follow_trend(side: Direction) -> None:
    source = bid_candles(wilder_rows(), side)
    detection = midzone.detect_midzone(source)
    observation = selected(detection)
    leg, pair, follow = observation.leg_in, observation.pair, observation.follow
    assert (pair.side, pair.c1_bar, pair.c2_bar, pair.follow_bar) == (side, C1, C2, F)
    assert (leg.bar, leg.origin_bar, leg.close) == (
        LEG_END,
        ORIGIN,
        source.close[LEG_END],
    )
    assert leg.high == max(source.high[ORIGIN:C1])
    assert leg.low == min(source.low[ORIGIN:C1])
    assert leg.atr == detection.atr_values[LEG_END]
    assert observation.c2_atr == detection.atr_values[C2]
    assert observation.c2_marubozu and observation.width_valid and leg.valid
    assert follow is not None
    assert follow.atr == detection.atr_values[F]
    assert (follow.high, follow.low, follow.close) == (
        max(source.high[C2 : F + 1]),
        min(source.low[C2 : F + 1]),
        source.close[F],
    )
    assert follow.strength == "strong"
    assert detection.atr_values[LEG_END] != detection.atr_values[C2] != follow.atr
    with pytest.raises(ValueError):
        detection.atr_values.setflags(write=True)
    swing = swing_series(source.high, source.low, source.close)
    aligned = DOWN if side == "short" else UP
    assert tuple(swing.state[C2 : F + 2]) == (-aligned, aligned, -aligned)
    assert follow.trend == aligned


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("high", neighbors(102.25))
def test_leg_bound_at_first_of_exactly_ten_rows(
    monkeypatch: pytest.MonkeyPatch, side: Direction, high: float
) -> None:
    rows = boundary_rows()
    rows[ORIGIN - 1] = (100.25, 108, 100, 100.25)
    rows[ORIGIN] = (100.25, high, 100, 100.25)
    source, detection = with_atr(monkeypatch, rows, side)
    leg = selected(detection).leg_in
    assert leg.high is not None and leg.low is not None and leg.close is not None
    distance = leg.high - leg.close if side == "short" else leg.close - leg.low
    assert distance - 2 == high - 102.25
    assert leg.valid == (high >= 102.25)
    record = next(
        r
        for r in midzone.run_midzone(source, detection).records
        if r.observation.pair.c2_bar == C2
    )
    assert (record.reason == "leg_too_small") == (high < 102.25)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("high", neighbors(101.25))
def test_width_bound_compares_exact_binary64(
    monkeypatch: pytest.MonkeyPatch, side: Direction, high: float
) -> None:
    rows = boundary_rows()
    rows[C1] = (100.75, high, 100.25, 100.5)
    _, detection = with_atr(monkeypatch, rows, side)
    observation = selected(detection)
    assert observation.pair.top - observation.pair.bottom - 1 == high - 101.25
    assert observation.width_valid == (high <= 101.25)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("low", neighbors(100.25))
def test_exact_wick_vs_body_selects_zone_edge(
    monkeypatch: pytest.MonkeyPatch, side: Direction, low: float
) -> None:
    rows = boundary_rows()
    rows[C1] = (100.75, 101.25, low, 100.5)
    _, detection = with_atr(monkeypatch, rows, side)
    pair = selected(detection).pair
    assert (100.5 - low) - (100.75 - 100.5) == 100.25 - low
    edge = 100.5 if low < 100.25 else low
    assert (pair.bottom, pair.top) == (
        (edge, 101.25) if side == "short" else (-101.25, -edge)
    )


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("close", neighbors(100.25))
def test_exact_strict_close_break(
    monkeypatch: pytest.MonkeyPatch, side: Direction, close: float
) -> None:
    rows = boundary_rows()
    rows[C2] = (101.25, 101.25, 99.9, close)
    source, detection = with_atr(monkeypatch, rows, side)
    difference = (
        source.close[C2] - source.low[C1]
        if side == "short"
        else source.high[C1] - source.close[C2]
    )
    assert difference == close - 100.25
    assert any(o.pair.c2_bar == C2 for o in detection.observations) == (close < 100.25)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("bar", [C2, F], ids=["pair", "follow"])
@pytest.mark.parametrize("body", neighbors(7.0))
def test_exact_marubozu_body_share(
    monkeypatch: pytest.MonkeyPatch, side: Direction, bar: int, body: float
) -> None:
    rows = boundary_rows()
    rows[bar] = (body, 10, 0, 0)
    source, detection = with_atr(monkeypatch, rows, side)
    computed_body = abs(source.open[bar] - source.close[bar])
    threshold = 0.7 * (source.high[bar] - source.low[bar])
    assert computed_body - threshold == body - 7.0
    passed = body >= 7.0
    if bar == C2:
        assert any(o.pair.c2_bar == C2 for o in detection.observations) == passed
    else:
        assert selected(detection).strength == ("strong" if passed else "weak")


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("bar", [C2, F], ids=["pair", "follow"])
@pytest.mark.parametrize("value", neighbors(2.0))
def test_exact_marubozu_range_at_its_own_atr_row(
    monkeypatch: pytest.MonkeyPatch, side: Direction, bar: int, value: float
) -> None:
    source, detection = with_atr(monkeypatch, boundary_rows(), side, {bar: value})
    assert (source.high[bar] - source.low[bar]) - detection.atr_values[bar] == 2 - value
    observation = selected(detection)
    if bar == C2:
        assert observation.c2_marubozu == (value <= 2)
    else:
        assert observation.strength == ("strong" if value <= 2 else "weak")


@pytest.mark.parametrize("side", SIDES)
def test_adjacent_witnesses_can_share_a_bar_and_doji_c1_is_allowed(
    side: Direction,
) -> None:
    rows: list[Bar] = [(101, 101, 101, 101), (101, 101, 100, 100), (100, 100, 99, 99)]
    source = bid_candles(rows, side)
    detection = midzone.detect_midzone(source)
    first, second = detection.observations
    assert first.pair.engulfing_type is None
    assert first.pair.c2_bar == second.pair.c1_bar == 1
    assert first.leg_in.bar is None and second.leg_in.bar == 0
    assert all(o.pair.side == side and o.c2_atr is None for o in detection.observations)
    assert all(o.leg_in.origin_bar is None for o in detection.observations)
    assert [r.reason for r in midzone.run_midzone(source, detection).records] == [
        "insufficient_leg_history",
        "insufficient_leg_history",
    ]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("warmup", ("atr_unavailable_leg", C2, "strong")),
        ("pair_atr", ("atr_unavailable_c2", C2, "strong")),
        ("follow_atr", ("atr_unavailable_follow", F, "unknown")),
        ("weak_atr", ("weak_follow", F, "weak")),
        ("missing", ("awaiting_follow", None, "unknown")),
        ("opposite", ("trend_opposite", F, "strong")),
        ("undefined", ("trend_undefined", F, "strong")),
        ("outside_tie", ("trend_opposite", F, "strong")),
    ],
)
def test_vetoes_retain_independent_observed_facts(
    monkeypatch: pytest.MonkeyPatch,
    side: Direction,
    case: str,
    expected: tuple[str, int | None, midzone.Strength],
) -> None:
    rows = boundary_rows()
    aligned = DOWN if side == "short" else UP
    values = {
        "warmup": {LEG_END: nan},
        "pair_atr": {C2: nan},
        "follow_atr": {F: nan},
        "weak_atr": {F: nan},
    }.get(case)
    if case == "weak_atr":
        rows[F] = REST
    if case == "missing":
        rows = rows[:F]
    if case == "outside_tie":
        rows[C2 - 2] = (100.25, 101, 98.5, 100.25)
        rows[F] = (102, 102, 98.49, C2_ROW[3])
    if case in ("opposite", "undefined"):
        state = -aligned if case == "opposite" else UNDEFINED
        source = bid_candles(rows, side)
        swing = swing_series(source.high, source.low, source.close)
        swing.state[F] = state
        monkeypatch.setattr(midzone, "swing_series", lambda *_: swing)
    source, detection = with_atr(monkeypatch, rows, side, values)
    if case == "outside_tie":
        swing = swing_series(source.high, source.low, source.close)
        assert swing.outside_unchanged[F] and swing.state[F - 1] == -aligned
    record = next(
        r
        for r in midzone.run_midzone(source, detection).records
        if r.observation.pair.c2_bar == C2
    )
    assert (record.reason, record.decision_bar, record.observation.strength) == expected
    assert record.form_bar is None
    assert not record.events


def test_binary64_probes_preserve_a_distinct_sub_epsilon_difference() -> None:
    for value in (2.0, 7.0, 100.25, 101.25, 102.25):
        assert 0 < value - nextafter(value, -inf) < 1e-9
        assert 0 < nextafter(value, inf) - value < 1e-9
