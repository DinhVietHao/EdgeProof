"""Quasimodo recognition, historical replay and binary64 boundaries."""

from collections.abc import Sequence
from dataclasses import replace
from math import inf, nan

import numpy as np
import pytest
from engine.cards import quasimodo as qm
from engine.cards._swing import Pivot, SwingSeries
from engine.cards._types import FloatArray
from engine.cards.engulfing import EngulfingCluster
from engine.data import Candles
from engine.sim import Direction

from ._fixtures import SIDES, Bar
from .test_engulfing import bid_candles, neighbors

type PivotRows = tuple[Direction, int, int]

QUIET: Bar = (99, 99.5, 98.75, 99)
ROWS: tuple[Bar, ...] = (
    QUIET,
    (101, 102, 100.5, 101),
    QUIET,
    (100.5, 101, 100, 100.5),
    QUIET,
    (108, 110, 100.25, 108),
    (101.875, 102.25, 101.750001, 102),
    (102, 102.125, 101, 101),
    (101.4, 101.5, 100.2, 100.2),
    (100.4, 100.5, 98.9, 99),
    QUIET,
    (99.8, 100.1, 99.5, 99.8),
    (99.4, 99.5, 98.6, 98.7),
    QUIET,
)
TRIPLE: tuple[PivotRows, ...] = (("short", 1, 2), ("long", 3, 4), ("short", 5, 8))
PIVOTS: tuple[PivotRows, ...] = (*TRIPLE, ("long", 9, 10), ("short", 11, 12))


def injected_detection(
    monkeypatch: pytest.MonkeyPatch,
    rows: Sequence[Bar],
    side: Direction,
    *,
    pivots: Sequence[PivotRows] = PIVOTS,
    atr_values: FloatArray | None = None,
) -> tuple[Candles, qm.QuasimodoDetection]:
    source = bid_candles(rows, side)
    by_kind: dict[Direction, list[Pivot]] = {"short": [], "long": []}
    for kind, extreme, confirm in pivots:
        if confirm >= len(rows):
            continue
        if side == "long":
            kind = "long" if kind == "short" else "short"
        price = source.high[extreme] if kind == "short" else source.low[extreme]
        by_kind[kind].append(Pivot(float(price), extreme, confirm))
    swings = SwingSeries(
        np.zeros(len(rows), dtype=np.int8),
        np.zeros(len(rows), dtype=np.bool_),
        tuple(by_kind["long"]),
        tuple(by_kind["short"]),
    )
    monkeypatch.setattr(qm, "swing_series", lambda *_: swings)
    values = np.ones(len(rows)) if atr_values is None else atr_values
    monkeypatch.setattr(qm, "atr", lambda *_: values)
    return source, qm.detect_quasimodo(source)


def first_pattern(detection: qm.QuasimodoDetection) -> qm.QuasimodoPattern:
    return next(pattern for pattern in detection.patterns if pattern.card_id == 8)


@pytest.mark.parametrize("side", SIDES)
def test_real_h001_pivots_and_wilder_atr(side: Direction) -> None:
    pad: Bar = (102, 102.125, 101.75, 102)
    rows = [pad] * 14 + [
        (102, 103, 101.8, 102.8),
        (101, 102, 100, 101),
        (102, 103.5, 100.75, 102.5),
        (108, 110, 102, 109),
        (102.75, 103, 102.5, 102.625),
        (102.875, 103, 101.5, 101.625),
        (101.5, 101.6, 100.5, 100.5),
        (100.25, 100.5, 98.75, 99),
    ]
    detection = qm.detect_quasimodo(bid_candles(rows, side))
    (pattern,) = detection.patterns
    assert pattern.side == side
    assert [
        pivot.extreme_index
        for pivot in (pattern.shoulder, pattern.trough, pattern.head)
    ] == [14, 15, 17]
    assert [
        pivot.confirm_index
        for pivot in (pattern.shoulder, pattern.trough, pattern.head)
    ] == [15, 16, 20]
    assert pattern.completion is not None and pattern.completion.bar == 21
    assert np.isnan(detection.atr_values[13]) and detection.atr_values[14] > 0


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("head", neighbors(102.0))
def test_hh_is_strict(
    monkeypatch: pytest.MonkeyPatch, side: Direction, head: float
) -> None:
    rows = list(ROWS)
    rows[5] = (102, head, 100.25, 102) if head >= 102 else (101, head, 100.25, 101)
    _, detection = injected_detection(monkeypatch, rows, side, pivots=TRIPLE)
    assert bool(detection.patterns) == (head > 102)


@pytest.mark.parametrize("same_close", [True, False])
def test_invalid_injected_pivot_stream(
    monkeypatch: pytest.MonkeyPatch, same_close: bool
) -> None:
    last = TRIPLE[-1]
    pivots: tuple[PivotRows, ...] = (
        (TRIPLE[0], ("long", 3, 8), last) if same_close else (TRIPLE[0], last)
    )
    with pytest.raises(ValueError, match="pivot sequence at row 8"):
        injected_detection(monkeypatch, ROWS, "short", pivots=pivots)


@pytest.mark.parametrize("side", SIDES)
def test_shared_extreme_rows_and_consecutive_triples(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = [*ROWS, (111, 112, 99, 111), QUIET]
    rows[3] = (101, 102, 100, 101)
    rows[9] = (100.4, 100.5, 98.9, 99)
    pivots: tuple[PivotRows, ...] = (
        ("short", 3, 3),
        ("long", 3, 4),
        TRIPLE[-1],
        ("long", 9, 10),
        ("short", 14, 15),
    )
    _, detection = injected_detection(monkeypatch, rows, side, pivots=pivots)
    assert [pattern.card_id for pattern in detection.patterns] == [8, 10, 15]
    first, opposite, second = detection.patterns
    assert first.shoulder.extreme_index == first.trough.extreme_index == 3
    assert second.shoulder == first.head
    assert opposite.side != side


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("low", neighbors(100.0))
def test_completion_is_first_strict_break_after_head(
    monkeypatch: pytest.MonkeyPatch, side: Direction, low: float
) -> None:
    rows = list(ROWS)
    rows[5] = (108, 110, 99, 108)
    o, hi, _, c = rows[6]
    rows[6] = (o, hi, low, c)
    _, detection = injected_detection(monkeypatch, rows, side, pivots=TRIPLE)
    completion = first_pattern(detection).completion
    assert completion is not None
    assert (completion.bar, completion.visible_bar) == ((6, 8) if low < 100 else (9, 9))


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("confirm", [8, 9, 10])
def test_completion_before_on_or_after_confirmation(
    monkeypatch: pytest.MonkeyPatch, side: Direction, confirm: int
) -> None:
    pivots = (*TRIPLE[:2], ("short", 5, confirm))
    _, detection = injected_detection(monkeypatch, ROWS, side, pivots=pivots)
    (pattern,) = detection.patterns
    assert pattern.completion is not None
    assert (pattern.completion.bar, pattern.completion.visible_bar) == (
        9,
        max(9, confirm),
    )


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("early", ["off_band", "wide", "weak", "atr_unknown"])
def test_first_band_pair_fixes_selection(
    monkeypatch: pytest.MonkeyPatch, side: Direction, early: str
) -> None:
    rows = [*ROWS[:6], (102, 102.25, 101.875, 102), (102, 102.125, 101, 101), *ROWS[6:]]
    if early == "off_band":
        rows[6:8] = [(104.5, 104.75, 104.25, 104.6), (104.5, 104.6, 103, 103)]
    if early == "wide":
        rows[6] = (102, 102.75, 101.875, 102)
    values = np.ones(len(rows))
    if early == "atr_unknown":
        values[7] = nan
    _, detection = injected_detection(
        monkeypatch, rows, side, pivots=TRIPLE, atr_values=values
    )
    cluster = first_pattern(detection).cluster
    assert cluster is not None
    assert cluster.pair.c2_bar == (9 if early == "off_band" else 7)
    assert cluster.width_valid is {"wide": False, "atr_unknown": None}.get(early, True)
    assert cluster.strength == ("strong" if early == "off_band" else "weak")


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_cluster_ends_no_later_than_completion(
    monkeypatch: pytest.MonkeyPatch, side: Direction, offset: int
) -> None:
    rows = list(ROWS)
    rows[5] = (108, 110, 105, 108)
    if offset == -1:
        rows[6] = (102, 102.25, 99, 102)
    if offset == 0:
        rows[7] = (102, 102.125, 99, 99)
        rows[8] = (100.4, 100.5, 98.9, 99)
    _, detection = injected_detection(monkeypatch, rows, side, pivots=TRIPLE)
    pattern = first_pattern(detection)
    if offset == -1:
        # Row 6 cannot end a pair whose first candle is the head.
        assert pattern.cluster is None
    else:
        assert pattern.cluster is not None and pattern.completion is not None
        assert pattern.cluster.pair.c2_bar == 7
        assert pattern.completion.bar == (7 if offset == 0 else 9)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("high", neighbors(102.25))
def test_width_limit_uses_atr_at_c2(
    monkeypatch: pytest.MonkeyPatch, side: Direction, high: float
) -> None:
    rows = list(ROWS)
    rows[6] = (101.875, high, 101.75, 102)
    values = np.full(len(rows), 0.9)
    values[7] = 1
    _, detection = injected_detection(monkeypatch, rows, side, atr_values=values)
    cluster = first_pattern(detection).cluster
    assert cluster is not None
    assert cluster.width_valid == (high - 101.75 <= 0.5)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("edge", ["bottom", "top"])
@pytest.mark.parametrize("case", range(5))
def test_band_has_two_closed_edges(side: Direction, edge: str, case: int) -> None:
    if edge == "bottom":
        lo, hi = neighbors(102.25)[case], 103.0
    else:
        lo, hi = 101.0, neighbors(101.75)[case]
    bounds = (lo, hi) if side == "short" else (-hi, -lo)
    pair = EngulfingCluster(side, 6, 7, bounds[0], bounds[1], None)
    assert qm._overlaps_band(pair, 102, 1) == (lo <= 102.25 and 101.75 <= hi)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("value", [*neighbors(1.5 - 0.2), nan, inf])
def test_follow_through_uses_its_own_atr(
    monkeypatch: pytest.MonkeyPatch, side: Direction, value: float
) -> None:
    rows = list(ROWS)
    rows[8] = (1.4, 1.5, 0.2, 0.2)
    values = np.ones(len(rows))
    values[8] = value
    _, detection = injected_detection(monkeypatch, rows, side, atr_values=values)
    cluster = first_pattern(detection).cluster
    assert cluster is not None
    strength = (
        "unknown"
        if not np.isfinite(value)
        else "strong"
        if value <= 1.5 - 0.2
        else "weak"
    )
    assert cluster.strength == strength


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("predicate", ["open", "close", "range"])
@pytest.mark.parametrize("case", range(5))
def test_clean_break_requires_open_above_close_below_and_atr_range(
    monkeypatch: pytest.MonkeyPatch, side: Direction, predicate: str, case: int
) -> None:
    rows = list(ROWS)
    values = np.ones(len(rows))
    open_, close = 100.99, 99.01
    if predicate == "open":
        open_ = neighbors(100.0)[case]
        rows[9] = (open_, 100.02, 98.99, close)
    elif predicate == "close":
        close = neighbors(100.0)[case]
        rows[9] = (open_, 101.01, 99.98, close)
    else:
        rows[9] = (open_, 101, 99, close)
        values[9] = neighbors(2.0)[case]
    _, detection = injected_detection(monkeypatch, rows, side, atr_values=values)
    completion = first_pattern(detection).completion
    assert completion is not None
    assert completion.clean == (open_ > 100 and close < 100 and values[9] <= 2)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("predicate", ["upper", "reach"])
@pytest.mark.parametrize("case", range(5))
def test_ftr_uses_own_atr_and_exact_closed_thresholds(
    monkeypatch: pytest.MonkeyPatch, side: Direction, predicate: str, case: int
) -> None:
    rows = list(ROWS)
    values = np.ones(len(rows))
    values[6] = 2
    if predicate == "upper":
        middle = neighbors(101.75)[case]
        rows[6] = (middle, 102.25, 101.25, middle)
        passes = middle <= 101.75
    else:
        high = neighbors(101.5)[case]
        rows[6] = (101.125, high, 101, 101.125)
        passes = high >= 101.5
    _, detection = injected_detection(monkeypatch, rows, side, atr_values=values)
    completion = first_pattern(detection).completion
    assert completion is not None
    assert completion.ftr_bar == (6 if passes else None)


@pytest.mark.parametrize("side", SIDES)
def test_ftr_excludes_head_break_and_zero_range(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = list(ROWS)
    rows[5] = (101, 110, 100.25, 101)
    rows[6] = (102, 102, 102, 102)
    rows[9] = (99.4, 102, 98.9, 99)
    _, detection = injected_detection(monkeypatch, rows, side)
    completion = first_pattern(detection).completion
    assert completion is not None and completion.ftr_bar is None


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("predicate", ["lower", "upper", "close"])
@pytest.mark.parametrize("case", range(5))
def test_fakeout_uses_atr_at_extreme_and_confirm_visibility(
    monkeypatch: pytest.MonkeyPatch, side: Direction, predicate: str, case: int
) -> None:
    rows = list(ROWS)
    lo, hi = 100 - 0.1 * 2, 100 + 0.1 * 2
    close, high = 99.75, 100.1
    if predicate == "lower":
        high = neighbors(lo)[case]
    elif predicate == "upper":
        high = neighbors(hi)[case]
    else:
        close = neighbors(100.0)[case]
    rows[11] = (99.75, high, 99.5, close)
    values = np.ones(len(rows))
    values[11] = 2
    _, detection = injected_detection(monkeypatch, rows, side, atr_values=values)
    fakeout = first_pattern(detection).fakeout
    assert (fakeout is not None) == (lo <= high <= hi and close < 100)
    if fakeout is not None:
        assert (fakeout.pivot.extreme_index, fakeout.pivot.confirm_index) == (11, 12)


@pytest.mark.parametrize("side", SIDES)
def test_first_unknown_fakeout_is_retained_instead_of_later_valid_one(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = [*ROWS, ROWS[11], QUIET]
    values = np.ones(len(rows))
    values[11] = nan
    pivots = (*PIVOTS, ("long", 12, 13), ("short", 14, 15))
    _, detection = injected_detection(
        monkeypatch, rows, side, pivots=pivots, atr_values=values
    )
    fakeout = first_pattern(detection).fakeout
    assert fakeout is not None and not fakeout.atr_available
    assert fakeout.pivot.extreme_index == 11


@pytest.mark.parametrize("column", ["open", "high", "low", "close", "ts", "nat"])
def test_invalid_input_names_earliest_row(column: str) -> None:
    source = bid_candles(ROWS, "short")
    if column in ("ts", "nat"):
        times = source.ts.copy()
        times[2] = times[1] if column == "ts" else np.datetime64("NaT", "m")
        malformed = replace(source, ts=times)
    else:
        values = getattr(source, column).copy()
        values[2] = {"open": inf, "high": 0, "low": 200, "close": nan}[column]
        malformed = replace(source, **{column: values})
    with pytest.raises(ValueError, match=r"row 2\b"):
        qm.detect_quasimodo(malformed)


def test_volume_is_ignored_short_history_has_no_setups() -> None:
    source = bid_candles(ROWS[:4], "short")
    detection = qm.detect_quasimodo(replace(source, volume=np.full(4, nan)))
    assert detection.patterns == ()
    assert np.isnan(detection.atr_values).all()
