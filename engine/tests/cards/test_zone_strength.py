"""Brute-force witnesses and exact binary64 recognition and grade thresholds."""

from collections.abc import Sequence
from dataclasses import replace
from math import nan

import numpy as np
import pytest
from engine.cards import zone_strength as zs
from engine.data import Candles
from engine.indicators import FloatArray

from ._fixtures import Bar, candles
from .test_engulfing import neighbors


def bid(rows: Sequence[Bar], reflected: bool = False) -> Candles:
    return candles([(-o, -lo, -hi, -c) for o, hi, lo, c in rows] if reflected else rows)


def injected_atr(monkeypatch: pytest.MonkeyPatch, values: dict[int, float]) -> None:
    # Deliberately distinct ATR elsewhere. Real Wilder coverage is separate.
    def series(high: FloatArray, low: FloatArray, close: FloatArray) -> FloatArray:
        return np.array([values.get(row, 0.25) for row in range(len(high))])

    monkeypatch.setattr(zs, "atr", series)


def _base_oracle(
    rows: Sequence[Bar], values: Sequence[float], bar: int
) -> tuple[zs.ZoneSide, int | None, str | None] | None:
    low = min(row[2] for row in rows[bar - 2 : bar])
    high = max(row[1] for row in rows[bar - 2 : bar])
    close = rows[bar][3]
    side: zs.ZoneSide
    if close > high:
        side = "support"
    elif close < low:
        side = "resistance"
    else:
        return None
    value = values[bar - 1]
    if np.isnan(value) or value <= 0:
        return side, None, "base_atr_unavailable"
    for first in range(max(0, bar - 10), bar - 1):
        high = max(row[1] for row in rows[first:bar])
        low = min(row[2] for row in rows[first:bar])
        if high - low <= value:
            return side, first, "base_no_departure" if low <= close <= high else None
    return side, None, "base_no_valid_width"


def _v_oracle(
    rows: Sequence[Bar], values: Sequence[float], pivot: int
) -> list[tuple[zs.ZoneSide, int, int, str | None]]:
    found: list[tuple[zs.ZoneSide, int, int, str | None]] = []
    sides: tuple[zs.ZoneSide, ...] = ("support", "resistance")
    for side in sides:
        sign, extreme, move = (1, 2, 1) if side == "support" else (-1, 1, 2)
        candidates = range(pivot - 5, pivot + 6)
        prices = [sign * rows[row][extreme] for row in candidates]
        if prices[5] != min(prices) or prices.count(prices[5]) != 1:
            continue
        before = max(range(pivot - 3, pivot), key=lambda row: sign * rows[row][move])
        after = max(range(pivot + 1, pivot + 4), key=lambda row: sign * rows[row][move])
        value = values[pivot]
        reason = None
        if np.isnan(value) or value <= 0:
            reason = "v_atr_unavailable"
        elif sign * rows[before][move] - prices[5] < value:
            reason = "v_into_failed"
        elif sign * rows[after][move] - prices[5] < value:
            reason = "v_out_failed"
        found.append((side, before, after, reason))
    return found


def _wilder(rows: Sequence[Bar]) -> list[float]:
    result = [nan] * len(rows)
    true_ranges = [
        max(hi - lo, abs(hi - previous[3]), abs(lo - previous[3]))
        for previous, (_, hi, lo, _) in zip(rows[:-1], rows[1:], strict=True)
    ]
    if len(result) > 14:
        result[14] = sum(true_ranges[:14]) / 14
    for row in range(15, len(result)):
        result[row] = (13 * result[row - 1] + true_ranges[row - 1]) / 14
    return result


@pytest.mark.parametrize("reflected", [False, True])
def test_real_wilder_prefix_matches_independent_suffix_and_v_oracles(
    reflected: bool,
) -> None:
    rng = np.random.default_rng(54)
    rows: list[Bar] = [(10, 19, 1, 10)] * 15 + [(10, 10.5, 9.5, 10)] * 9
    for _ in range(65):
        center = int(rng.integers(4, 17))
        rows.append((center, center + int(rng.integers(0, 4)), center - 1, center))
    rows = [(-o, -lo, -hi, -c) for o, hi, lo, c in rows] if reflected else rows
    values = _wilder(rows)
    detection = zs.detect_zone_strength(candles(rows))
    np.testing.assert_allclose(detection.atr_values, values, rtol=1e-14, atol=0)
    with pytest.raises(ValueError):
        detection.atr_values.setflags(write=True)
    bases = {
        o.form_bar: o
        for o in detection.observations
        if isinstance(o.origin, zs.BaseOrigin)
    }
    for bar in range(2, len(rows)):
        expected = _base_oracle(rows, values, bar)
        base = bases.get(bar)
        actual = (
            None
            if base is None
            else (base.side, base.span.first_bar if base.span else None, base.reason)
        )
        assert actual == expected
    vs = [o for o in detection.observations if isinstance(o.origin, zs.VOrigin)]
    actual_vs = [
        (o.form_bar, o.side, o.origin.into_bar, o.origin.out_bar, o.reason)
        for o in vs
        if isinstance(o.origin, zs.VOrigin)
    ]
    assert actual_vs == [
        (pivot + 5, side, before, after, reason)
        for pivot in range(5, len(rows) - 5)
        for side, before, after, reason in _v_oracle(rows, values, pivot)
    ]
    for cut in range(1, len(rows) + 1):
        prefix = zs.detect_zone_strength(candles(rows[:cut]))
        assert prefix.observations == tuple(
            o for o in detection.observations if o.form_bar < cut
        )


@pytest.mark.parametrize("reflected", [False, True])
@pytest.mark.parametrize("width", neighbors(2.0))
def test_base_width_is_exact_and_only_uses_prior_atr(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, width: float
) -> None:
    injected_atr(monkeypatch, {1: 2.0})
    rows: Sequence[Bar] = [(0, width, 0, 1)] * 2 + [(3, 3, 3, 3)]
    (base,) = zs.detect_zone_strength(bid(rows, reflected)).observations
    assert isinstance(base.origin, zs.BaseOrigin)
    assert base.origin.suffixes[0].width == width
    assert base.reason == (None if width <= 2 else "base_no_valid_width")
    assert (base.history_start, base.atr_bar, base.origin_atr) == (0, 1, 2)


@pytest.mark.parametrize("close", neighbors(2.0))
def test_base_shorter_break_does_not_override_longest_width_valid_suffix(
    monkeypatch: pytest.MonkeyPatch, close: float
) -> None:
    injected_atr(monkeypatch, {2: 2.0})
    rows: list[Bar] = [
        (1, 2, 0, 1),
        (0, 1, 0, 1),
        (0, 1, 0, 1),
        (close, close, close, close),
    ]
    (base,) = zs.detect_zone_strength(candles(rows)).observations
    assert base.span == zs.ZoneSpan(0, 2, 0, 0, 0, 2)
    assert base.reason == (None if close > 2 else "base_no_departure")


@pytest.mark.parametrize("close", neighbors(1.0))
def test_base_candidate_denominator_requires_strict_two_row_break(
    monkeypatch: pytest.MonkeyPatch, close: float
) -> None:
    injected_atr(monkeypatch, {1: 1.0})
    rows: list[Bar] = [(0, 1, 0, 1)] * 2 + [(close, close, close, close)]
    assert bool(zs.detect_zone_strength(candles(rows)).observations) == (close > 1)


@pytest.mark.parametrize("count", [2, 5, 6, 10, 11])
def test_base_cap_and_time_splits(monkeypatch: pytest.MonkeyPatch, count: int) -> None:
    rows: Sequence[Bar] = [(1, 5, 0, 1)] + [(0, 1, 0, 1)] * count + [(2, 3, 2, 3)] * 2
    injected_atr(monkeypatch, {count: 1.0, count + 1: 1.0})
    source = candles(rows)
    detection = zs.detect_zone_strength(source)
    run = zs.run_zone_strength(source, detection, hypothesis="H-054A@R12")
    record = next(r for r in run.records if r.form_bar == count + 1)
    assert record.observation.span is not None and record.evidence is not None
    assert record.observation.span.first_bar == 1 + max(0, count - 10)
    assert record.observation.history_start == max(0, count + 1 - 10)
    assert record.evidence.time_grade == ("2_to_5" if count <= 5 else "6_to_10")
    assert record.evidence.short_base == (count <= 5)


@pytest.mark.parametrize("offset", [-3, 3])
@pytest.mark.parametrize("move", neighbors(2.0))
@pytest.mark.parametrize("reflected", [False, True])
def test_v_move_threshold_includes_offset_three_and_uses_pivot_atr(
    monkeypatch: pytest.MonkeyPatch, offset: int, move: float, reflected: bool
) -> None:
    injected_atr(monkeypatch, {5: 2.0})
    rows: list[Bar] = [(1, 1.5, 1, 1)] * 11
    rows[5] = (0, 1, 0, 1)
    rows[5 + offset] = (1, move, 1, 1)
    rows[5 - offset] = (1, 2, 1, 1)
    rows[1] = rows[9] = (1, 3, 1, 1)
    source = bid(rows, reflected)
    assert all(
        not isinstance(o.origin, zs.VOrigin)
        for o in zs.detect_zone_strength(bid(rows[:10], reflected)).observations
    )
    (obs,) = [
        o
        for o in zs.detect_zone_strength(source).observations
        if isinstance(o.origin, zs.VOrigin)
    ]
    assert isinstance(obs.origin, zs.VOrigin)
    assert (obs.atr_bar, obs.form_bar, obs.history_start, obs.origin_atr) == (
        5,
        10,
        0,
        2,
    )
    assert (obs.origin.into_bar, obs.origin.out_bar) == (2, 8)
    assert (obs.origin.into_move, obs.origin.out_move) == (
        (move, 2) if offset < 0 else (2, move)
    )
    assert obs.reason == (
        None if move >= 2 else "v_into_failed" if offset < 0 else "v_out_failed"
    )


@pytest.mark.parametrize("offset", [-5, 5])
@pytest.mark.parametrize("low", neighbors(0.0))
def test_v_extreme_is_strict_at_both_ends(offset: int, low: float) -> None:
    rows: list[Bar] = [(1, 2, 1, 1)] * 11
    rows[5] = (0, 1, 0, 1)
    rows[5 + offset] = (1, 2, low, 1)
    vs = [
        o
        for o in zs.detect_zone_strength(candles(rows)).observations
        if isinstance(o.origin, zs.VOrigin)
    ]
    assert bool(vs) == (low > 0)
    if vs:
        assert vs[0].reason == "v_atr_unavailable"


def test_detection_order_ids_base_then_both_v_sides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    injected_atr(monkeypatch, {5: 2.0, 9: 2.0})
    rows: list[Bar] = [(0, 1, -1, 0)] * 10
    rows.append((2, 2, 2, 2))
    rows[5] = (0, 3, -3, 0)
    at_close = [
        o
        for o in zs.detect_zone_strength(candles(rows)).observations
        if o.form_bar == 10
    ]
    assert [(o.setup_id, o.side, o.reason) for o in at_close] == [
        (40, "support", None),
        (42, "support", None),
        (43, "resistance", None),
    ]


@pytest.mark.parametrize("reflected", [False, True])
@pytest.mark.parametrize("close", neighbors(3.0))
def test_departure_net_move_boundary_uses_two_bodies_of_either_direction(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, close: float
) -> None:
    injected_atr(monkeypatch, {1: 2.0, 2: 4.0})
    rows: list[Bar] = [(0, 1, 0, 0)] * 2 + [
        (1, 2, 1, 2),
        (2, 2, 1, 1),
        (close, close, close, close),
    ]
    source = bid(rows, reflected)
    detection = zs.detect_zone_strength(source)
    grade = zs._departure(source, detection.observations[0])
    assert (grade.known_bar, grade.net_move, grade.body_bars) == (4, close, (2, 3))
    assert grade.strong == (close >= 3)


@pytest.mark.parametrize("body", neighbors(0.6))
def test_body_threshold_excludes_zero_range(
    monkeypatch: pytest.MonkeyPatch, body: float
) -> None:
    injected_atr(monkeypatch, {1: 1.0})
    rows: list[Bar] = [(0, 0.5, 0, 0)] * 2 + [
        (0, 1, 0, body),
        (1, 1, 1, 1),
        (1, 2, 1, 2),
    ]
    source = candles(rows)
    detection = zs.detect_zone_strength(source)
    grade = zs._departure(source, detection.observations[0])
    assert grade.body_bars == ((2, 4) if body >= 0.6 else (4,))
    assert grade.strong == (body >= 0.6)
    prefix = candles(rows[:-1])
    assert zs._departure(
        prefix, zs.detect_zone_strength(prefix).observations[0]
    ) == zs.ZoneDeparture(None, None, (), None)


def test_raw_inputs_require_first_valid_row_and_ignore_tick_column() -> None:
    rows: Sequence[Bar] = [(0, 1, 0, 0)] * 16 + [(2, 2, 2, 2)]
    source = candles(rows)
    baseline = zs.detect_zone_strength(source)
    changed = zs.detect_zone_strength(replace(source, volume=np.full(len(rows), nan)))
    assert changed.observations == baseline.observations
    np.testing.assert_array_equal(changed.atr_values, baseline.atr_values)
    with pytest.raises(ValueError, match=r"row 1: invalid OHLC"):
        zs.detect_zone_strength(
            replace(source, high=np.array([1, -1] + [1] * 15, dtype=float))
        )
    times = source.ts.copy()
    times[1] = np.datetime64("NaT", "m")
    with pytest.raises(ValueError, match=r"row 1: invalid or non-increasing time"):
        zs.detect_zone_strength(replace(source, ts=times))
    assert zs.detect_zone_strength(candles([])).observations == ()


def test_distance_floor_and_exact_grade_edges() -> None:
    distances = (*neighbors(2.0), *neighbors(4.0), -0.01)
    rows: list[Bar]
    for distance in distances:
        rows = [(-1, 0, -1, 0)] * 2 + [(-1, distance, -1, -1)] * 2
        source = candles(rows)
        span = zs.ZoneSpan(0, 1, 0, 0, -1, 0)
        origin = zs.BaseOrigin(-1, (span,), span)
        obs = zs.ZoneStrengthObservation(8, 2, "support", origin, 1, 1, None)
        witness = zs._RevisitWindow(source, obs, 1).witness(3)
        assert (witness.extreme_bar, witness.excursion, witness.distance_atr) == (
            2,
            distance,
            max(0, distance),
        )
        expected = "under_2" if distance < 2 else "over_4" if distance > 4 else "2_to_4"
        assert witness.distance_grade == expected
