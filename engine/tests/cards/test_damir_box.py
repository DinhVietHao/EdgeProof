"""Damir box rule boundaries, admission order and prefix causality."""

from collections.abc import Iterable, Sequence
from dataclasses import replace
from math import inf, nan, nextafter
from typing import Literal
from unittest.mock import Mock

import numpy as np
import pytest
from engine.cards import damir_box, live_zones
from engine.cards._swing import Pivot, SwingSeries
from engine.cards.damir_box import (
    DamirBoxDetection,
    DamirBoxProfile,
    detect_damir_boxes,
    prepare_damir_inputs,
)
from engine.data import Candles
from engine.indicators import FloatArray, atr
from engine.sim import Direction

from ._fixtures import Bar, candles

type _PivotKind = Literal["high", "low"]

_PROFILES: tuple[DamirBoxProfile, ...] = ("first_break", "two_close")
_PRICES = (10.0, 8.0, 10.0, 8.0)
_FORM = 6
_PAD: Bar = (10, 10.5, 9.5, 10)
_REAL_ROWS: tuple[Bar, ...] = (_PAD,) * 14 + (
    (10, 12, 8, 11),
    (11, 12, 9, 11),
    (11, 12, 7.75, 9),
    (9, 11, 7.75, 9),
    (9, 12.25, 7.75, 11),
    (11, 12.25, 8.25, 11),
    (11, 11, 7.5, 9),
    (9, 11, 7.5, 9),
    (9, 12.5, 7.5, 11),
    (11, 13.5, 10, 13),
    (13, 13.5, 11, 13),
    (13, 13, 8, 9),
)


def _closes(after_form: Sequence[float], form_close: float = 9) -> Candles:
    return candles([(price,) * 4 for price in (9,) * _FORM + (form_close, *after_form)])


def _alternating_pivots(
    prices: Sequence[float],
) -> tuple[tuple[_PivotKind, Pivot], ...]:
    return tuple(
        ("low" if i % 2 else "high", Pivot(price, i + 2, i + 3))
        for i, price in enumerate(prices)
    )


def _inject_swings(
    monkeypatch: pytest.MonkeyPatch, pivots: Sequence[tuple[_PivotKind, Pivot]]
) -> None:
    def supplied_swing(high: FloatArray, *_: FloatArray) -> SwingSeries:
        return SwingSeries(
            np.zeros(len(high), dtype=np.int8),
            np.zeros(len(high), dtype=np.bool_),
            tuple(pivot for kind, pivot in pivots if kind == "low"),
            tuple(pivot for kind, pivot in pivots if kind == "high"),
        )

    monkeypatch.setattr(damir_box, "swing_series", supplied_swing)


def _inject_box(
    monkeypatch: pytest.MonkeyPatch,
    prices: Sequence[float] = _PRICES,
    atr_values: FloatArray | None = None,
) -> None:
    _inject_swings(monkeypatch, _alternating_pivots(prices))
    monkeypatch.setattr(
        damir_box,
        "atr",
        lambda high, *_: np.ones_like(high) if atr_values is None else atr_values,
    )


@pytest.mark.parametrize("profile", _PROFILES)
def test_real_h001_and_wilder_atr_mirror_prices_and_end_side(
    profile: DamirBoxProfile,
) -> None:
    raw = candles(_REAL_ROWS)
    reflected = candles(_REAL_ROWS, "short")
    (box,) = detect_damir_boxes(raw, profile=profile).boxes
    (mirror,) = detect_damir_boxes(reflected, profile=profile).boxes
    assert box.candidate.orientation == "rally"
    assert mirror.candidate.orientation == "drop"
    assert box.candidate.setup_id == mirror.candidate.setup_id == 0
    assert box.form_bar == mirror.form_bar == 22
    assert box.origin_bar == mirror.origin_bar == 14
    assert (box.bottom, box.top) == (7.5, 12.25)
    assert (mirror.bottom, mirror.top) == (100 - box.top, 100 - box.bottom)
    assert (
        box.atr_at_form == mirror.atr_at_form == atr(raw.high, raw.low, raw.close)[22]
    )
    assert mirror.candidate.pivots == tuple(
        replace(pivot, price=100 - pivot.price) for pivot in box.candidate.pivots
    )
    assert box.end_bar == mirror.end_bar == (23 if profile == "first_break" else 24)
    assert (box.end_side, mirror.end_side) == ("up", "down")


@pytest.mark.parametrize("profile", _PROFILES)
@pytest.mark.parametrize("side", ("long", "short"))
def test_prepared_inputs_match_direct_detection(
    profile: DamirBoxProfile, side: Direction
) -> None:
    source = candles(_REAL_ROWS, side)
    prepared = prepare_damir_inputs(source)
    assert detect_damir_boxes(
        source, profile=profile, prepared=prepared
    ) == detect_damir_boxes(source, profile=profile)
    for values in (
        prepared.atr_values,
        prepared.swings.state,
        prepared.swings.outside_unchanged,
    ):
        with pytest.raises(ValueError, match="WRITEABLE"):
            values.setflags(write=True)


def test_prepared_inputs_require_the_same_candles_instance() -> None:
    source = candles(_REAL_ROWS)
    with pytest.raises(ValueError, match="different Candles instance"):
        detect_damir_boxes(
            candles(_REAL_ROWS),
            profile="first_break",
            prepared=prepare_damir_inputs(source),
        )


def test_h001_pivot_ties_keep_first_extreme_and_turn_contributes_to_both_legs() -> None:
    (box,) = detect_damir_boxes(candles(_REAL_ROWS[:23]), profile="first_break").boxes
    assert box.candidate.pivots == (
        Pivot(12, 14, 16),
        Pivot(7.75, 16, 18),
        Pivot(12.25, 18, 20),
        Pivot(7.5, 20, 22),
    )


def test_sliding_quartets_can_share_pivots_and_opposite_extreme_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _inject_box(monkeypatch, (*_PRICES, 10))
    pivots = list(_alternating_pivots((*_PRICES, 10)))
    pivots[1] = ("low", replace(pivots[1][1], extreme_index=pivots[0][1].extreme_index))
    _inject_swings(monkeypatch, pivots)
    first, second = detect_damir_boxes(_closes([9]), profile="first_break").candidates
    assert (first.setup_id, second.setup_id) == (0, 1)
    assert first.pivots[0].extreme_index == first.pivots[1].extreme_index
    assert first.pivots[1:] == second.pivots[:3]
    assert (first.status, second.status) == ("admitted", "overlap_suppressed")


@pytest.mark.parametrize("case", ("repeat_kind", "same_confirm", "unseen_extreme"))
def test_invalid_supplied_quartet_status(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    _inject_box(monkeypatch)
    pivots = list(_alternating_pivots(_PRICES))
    _, second = pivots[1]
    invalid: dict[str, tuple[_PivotKind, Pivot]] = {
        "repeat_kind": ("high", second),
        "same_confirm": ("low", replace(second, confirm_index=3)),
        "unseen_extreme": ("low", replace(second, extreme_index=5)),
    }
    pivots[1] = invalid[case]
    _inject_swings(monkeypatch, pivots)
    detection = detect_damir_boxes(_closes([]), profile="first_break")
    (candidate,) = detection.candidates
    assert candidate.status == "not_quartet_valid"
    assert detection.boxes == ()


@pytest.mark.parametrize("pair", ("a_c", "b_d"))
@pytest.mark.parametrize("outer", (1.0, nextafter(1.0, inf)), ids=("equal", "next"))
def test_half_atr_pivot_tolerance_is_inclusive_at_d_confirmation(
    monkeypatch: pytest.MonkeyPatch, pair: str, outer: float
) -> None:
    prices = (0.5, -1.0, outer, -1.0) if pair == "a_c" else (3.0, 0.5, 3.0, outer)
    values = np.full(_FORM + 1, 0.125)
    values[_FORM] = 1
    _inject_box(monkeypatch, prices, values)
    detection = detect_damir_boxes(_closes([]), profile="first_break")
    (candidate,) = detection.candidates
    if outer == 1:
        (box,) = detection.boxes
        assert candidate.status == "admitted" and box.atr_at_form == 1
    else:
        assert candidate.status == "tolerance_fail" and detection.boxes == ()


@pytest.mark.parametrize(
    ("width", "admitted"),
    (
        (nextafter(1.0, -inf), False),
        (1.0, True),
        (6.0, True),
        (nextafter(6.0, inf), False),
    ),
    ids=("below_min", "equal_min", "equal_max", "above_max"),
)
def test_height_at_one_and_six_atr_is_inclusive(
    monkeypatch: pytest.MonkeyPatch, width: float, admitted: bool
) -> None:
    _inject_box(monkeypatch, (width, 0, width, 0))
    detection = detect_damir_boxes(_closes([]), profile="first_break")
    (candidate,) = detection.candidates
    assert candidate.status == ("admitted" if admitted else "height_fail")
    assert bool(detection.boxes) == admitted


@pytest.mark.parametrize("missing", (nan, 0, -1, inf))
def test_missing_formation_atr_prevents_formation(
    monkeypatch: pytest.MonkeyPatch, missing: float
) -> None:
    values = np.ones(_FORM + 1)
    values[_FORM] = missing
    _inject_box(monkeypatch, atr_values=values)
    detection = detect_damir_boxes(_closes([]), profile="two_close")
    (candidate,) = detection.candidates
    assert candidate.status == "no_atr" and detection.boxes == ()


def test_first_break_strict_buffered_close_next_binary64_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = np.ones(_FORM + 3)
    values[_FORM + 1 :] = 2
    _inject_box(monkeypatch, atr_values=values)
    threshold = 8.0 - 0.1 * 2.0
    (live,) = detect_damir_boxes(_closes([threshold]), profile="first_break").boxes
    assert live.end_bar is None and live.end_side is None
    source = _closes([threshold, nextafter(threshold, -inf)])
    (broken,) = detect_damir_boxes(source, profile="first_break").boxes
    assert (broken.end_bar, broken.end_side) == (_FORM + 2, "down")


@pytest.mark.parametrize("profile", _PROFILES)
def test_wick_spanning_both_edges_does_not_break(
    monkeypatch: pytest.MonkeyPatch, profile: DamirBoxProfile
) -> None:
    _inject_box(monkeypatch)
    source = candles([(9, 9, 9, 9)] * (_FORM + 1) + [(9, 11, 7, 9)] * 2)
    (box,) = detect_damir_boxes(source, profile=profile).boxes
    assert box.end_bar is None and box.end_side is None


def _three_intervals(
    monkeypatch: pytest.MonkeyPatch, profile: DamirBoxProfile = "first_break"
) -> DamirBoxDetection:
    prices = (*_PRICES, 12, 10, 12, 10, 12, 12, 14, 12, 14)
    _inject_box(monkeypatch, prices)
    return detect_damir_boxes(_closes([10] * 9, form_close=10), profile=profile)


def test_admission_compares_only_new_box_against_live_boxes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    comparisons: list[int] = []

    def count_comparisons(overlaps: Iterable[bool]) -> bool:
        comparisons.append(0)
        for overlap in overlaps:
            comparisons[-1] += 1
            if overlap:
                return True
        return False

    monkeypatch.setattr(live_zones, "any", count_comparisons, raising=False)
    prices = (*_PRICES, 12, 10, 12, 10, 12, 10.125, 14, 10.125, 14, 10.125)
    _inject_box(monkeypatch, prices)
    # This close stays within the first-break buffer of both disjoint boxes.
    close = 10.0625
    detection = detect_damir_boxes(
        _closes([close] * 10, form_close=close), profile="first_break"
    )

    assert [box.candidate.setup_id for box in detection.boxes] == [0, 9]
    assert all(box.end_bar is None for box in detection.boxes)
    assert detection.candidates[5].status == "overlap_suppressed"
    assert detection.candidates[10].status == "overlap_suppressed"
    assert comparisons == [0, 1, 1, 1, 1, 2]


@pytest.mark.parametrize("profile", _PROFILES)
def test_liveness_resolves_each_admitted_box_once(
    monkeypatch: pytest.MonkeyPatch, profile: DamirBoxProfile
) -> None:
    first_break = Mock(wraps=damir_box._first_break)
    two_close = Mock(wraps=damir_box._two_close)
    monkeypatch.setattr(damir_box, "_first_break", first_break)
    monkeypatch.setattr(damir_box, "_two_close", two_close)

    detection = _three_intervals(monkeypatch, profile)

    assert detection.candidates[5].status == "overlap_suppressed"
    assert "tolerance_fail" in {candidate.status for candidate in detection.candidates}
    selected = first_break if profile == "first_break" else two_close
    unused = two_close if profile == "first_break" else first_break
    admitted_ids = [box.candidate.setup_id for box in detection.boxes]
    assert admitted_ids == [0, 9]
    assert [
        call.args[0].candidate.setup_id for call in selected.call_args_list
    ] == admitted_ids
    unused.assert_not_called()


@pytest.mark.parametrize("profile", _PROFILES)
def test_confined_range_scans_only_the_admitted_box_lifetime(
    monkeypatch: pytest.MonkeyPatch, profile: DamirBoxProfile
) -> None:
    warmup = [(105, 109, 101, 105)] * 16
    cycle = [(105, 110, 102, 105)] * 4 + [(105, 108, 100, 105)] * 4
    row_count = 2048
    source = candles(warmup + cycle * ((row_count - len(warmup)) // len(cycle)))
    close_side = Mock(wraps=damir_box._close_side)
    monkeypatch.setattr(damir_box, "_close_side", close_side)

    detection = detect_damir_boxes(source, profile=profile)

    (box,) = detection.boxes
    first, *later = detection.candidates
    assert first == box.candidate and first.status == "admitted"
    assert later
    assert {candidate.status for candidate in later} == {"overlap_suppressed"}
    assert box.end_bar is None
    assert close_side.call_count == row_count - 1 - box.form_bar


def test_edge_touch_overlap_suppresses_across_orientations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detection = _three_intervals(monkeypatch)
    first, second = detection.candidates[0], detection.candidates[5]
    assert (first.orientation, first.status) == ("rally", "admitted")
    assert (second.orientation, second.status) == ("drop", "overlap_suppressed")
    assert detection.boxes[0].top == min(second.pivots[0].price, second.pivots[2].price)


def test_suppressed_candidate_never_blocks_and_does_not_resurrect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detection = _three_intervals(monkeypatch)
    assert [box.candidate.setup_id for box in detection.boxes] == [0, 9]
    older, newer = detection.boxes
    bridge = detection.candidates[5]
    assert older.end_bar is None and bridge.status == "overlap_suppressed"
    assert max(bridge.pivots[1].price, bridge.pivots[3].price) == newer.bottom == 12
    assert min(bridge.pivots[0].price, bridge.pivots[2].price) == older.top == 10

    _inject_box(monkeypatch, (*_PRICES, 10))
    after_end = detect_damir_boxes(_closes([9, 11]), profile="first_break")
    assert after_end.candidates[1].status == "overlap_suppressed"
    assert [box.candidate.setup_id for box in after_end.boxes] == [0]
    assert after_end.boxes[0].end_bar == _FORM + 2


@pytest.mark.parametrize("profile", _PROFILES)
def test_box_ending_at_formation_close_no_longer_blocks(
    monkeypatch: pytest.MonkeyPatch, profile: DamirBoxProfile
) -> None:
    rows_to_end = 1 if profile == "first_break" else 2
    _inject_box(monkeypatch)
    extra: tuple[_PivotKind, Pivot] = ("high", Pivot(10, _FORM, _FORM + rows_to_end))
    _inject_swings(monkeypatch, (*_alternating_pivots(_PRICES), extra))
    source = _closes([11] * rows_to_end)
    older, newer = detect_damir_boxes(source, profile=profile).boxes
    assert older.end_bar == newer.form_bar == _FORM + rows_to_end
    assert (older.bottom, older.top) == (newer.bottom, newer.top)
    assert newer.end_bar is None and newer.end_side is None


def test_profiles_diverge_and_two_close_clears_runs_on_inside_or_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _inject_box(monkeypatch)
    closes = (11, 10, 11, 9, 11, 7, 8, 7, 11, 11)
    source = _closes(closes, form_close=11)
    (first,) = detect_damir_boxes(source, profile="first_break").boxes
    (second,) = detect_damir_boxes(source, profile="two_close").boxes
    assert (first.end_bar, first.end_side) == (_FORM + 1, "up")
    assert (second.end_bar, second.end_side) == (_FORM + len(closes), "up")


def test_two_close_opposite_outside_close_restarts_at_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _inject_box(monkeypatch)
    (box,) = detect_damir_boxes(_closes([11, 7, 7]), profile="two_close").boxes
    assert (box.end_bar, box.end_side) == (_FORM + 3, "down")


@pytest.mark.parametrize("profile", _PROFILES)
def test_formation_close_cannot_end_or_seed_a_break(
    monkeypatch: pytest.MonkeyPatch, profile: DamirBoxProfile
) -> None:
    _inject_box(monkeypatch)
    suffix = [11] if profile == "two_close" else []
    (box,) = detect_damir_boxes(_closes(suffix, form_close=11), profile=profile).boxes
    assert box.end_bar is None and box.end_side is None


@pytest.mark.parametrize("missing", (nan, 0, -1, inf))
def test_unavailable_break_atr_leaves_first_break_live_for_that_row(
    monkeypatch: pytest.MonkeyPatch, missing: float
) -> None:
    values = np.ones(_FORM + 3)
    values[_FORM + 1] = missing
    _inject_box(monkeypatch, atr_values=values)
    (live,) = detect_damir_boxes(_closes([7]), profile="first_break").boxes
    assert live.end_bar is None
    (ended,) = detect_damir_boxes(_closes([7, 11]), profile="first_break").boxes
    assert (ended.end_bar, ended.end_side) == (_FORM + 2, "up")


def test_two_close_liveness_uses_no_atr_after_formation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = np.ones(_FORM + 1)
    _inject_box(monkeypatch, atr_values=values)
    (box,) = detect_damir_boxes(_closes([7, 7]), profile="two_close").boxes
    assert (box.end_bar, box.end_side) == (_FORM + 2, "down")


@pytest.mark.parametrize("profile", _PROFILES)
def test_primary_has_no_expiry(
    monkeypatch: pytest.MonkeyPatch, profile: DamirBoxProfile
) -> None:
    _inject_box(monkeypatch)
    (box,) = detect_damir_boxes(_closes([9] * 250), profile=profile).boxes
    assert box.end_bar is None and box.end_side is None


@pytest.mark.parametrize("profile", _PROFILES)
def test_prefix_causality_uses_only_observed_formations_and_ends(
    profile: DamirBoxProfile,
) -> None:
    full = detect_damir_boxes(candles(_REAL_ROWS), profile=profile)
    assert full.boxes and full.boxes[0].end_bar is not None
    for n in (0, 14, 21, 22, 23, 24, 25, len(_REAL_ROWS)):
        prefix = detect_damir_boxes(candles(_REAL_ROWS[:n]), profile=profile)
        assert prefix.candidates == tuple(
            candidate
            for candidate in full.candidates
            if candidate.pivots[3].confirm_index < n
        )
        assert prefix.boxes == tuple(
            replace(box, end_bar=None, end_side=None)
            if box.end_bar is not None and box.end_bar >= n
            else box
            for box in full.boxes
            if box.form_bar < n
        )


def test_empty_and_invalid_raw_input() -> None:
    empty = detect_damir_boxes(candles([]), profile="first_break")
    assert empty.boxes == () and empty.candidates == ()
    assert empty.pivot_high_count == empty.pivot_low_count == 0
    valid = candles([_PAD, _PAD])
    invalid_price = replace(valid, close=np.array([10.0, nan]))
    with pytest.raises(ValueError, match="row 1: invalid OHLC"):
        detect_damir_boxes(invalid_price, profile="first_break")
    invalid_time = replace(valid, ts=np.repeat(valid.ts[:1], 2))
    with pytest.raises(ValueError, match="row 1: invalid or non-increasing time"):
        detect_damir_boxes(invalid_time, profile="two_close")
