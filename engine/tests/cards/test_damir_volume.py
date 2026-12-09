"""Volume predicates, episode life and evidence through the H1 run entry point."""

import pickle
from dataclasses import dataclass, replace
from math import inf, nextafter
from typing import Final, Literal

import numpy as np
import pytest
from engine.cards import _damir_volume, damir_box, damir_retest
from engine.cards._damir_retest_evidence import (
    DamirBreak,
    DamirRetestWindow,
    DamirVolumeRecord,
)
from engine.cards._swing import Pivot, SwingSeries
from engine.cards.damir_box import DamirBox, DamirBoxCandidate, DamirBoxDetection
from engine.cards.damir_retest import DamirVolumeRun, run_damir_retest
from engine.cards.inputs import PreparedVolumeSeries
from engine.cost_stress import stressed_costs
from engine.data import Candles
from engine.indicators import FloatArray
from engine.sim import CardIntent

from ._fixtures import Bar, candles
from .test_damir_retest import _config
from .test_damir_retest import _rows as _edge_rows

_V: Final = "H-055V@R12"
_PRICE: Final = "H-055@R12"
_PAD = 30
_A = 44
_F = 48
_K = 50
_ARM = 53
_T = _ARM + 1
_W = _K + 30
_ID = 7
_BOUNDARY = float(2**48 + 100)
_TOUCH: Bar = (9.25, 10, 9.25, 9.25)
_OPEN_TOUCH: Bar = (10.05, 10.10, 9.25, 9.25)
_MIDPOINT: Bar = (9.25, 11.01, 9.25, 11.01)


@dataclass(frozen=True, kw_only=True)
class _Geometry:
    pair: (
        Literal["opposing_arm", "opposing_touch", "same_side", "later_same_side"] | None
    ) = None
    a_bar: int = _A
    e: Pivot = Pivot(8, _K + 1, _ARM)
    leg_atr: float = 1
    gap_bar: int | None = None


@pytest.fixture(params=(False, True), ids=("sell", "buy"))
def reflected(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


def _rows(last: int = _W) -> list[Bar]:
    return [(11, 12, 10, 11)] * _PAD + _edge_rows(last - _PAD)


def _volumes() -> FloatArray:
    volume = np.full(_W + 2, 3.0)
    volume[: _A - 9] = 10
    volume[_A - 9 : _A + 1] = 20
    volume[_K] = 80
    return volume


def _box(
    a_bar: int, *, setup_id: int = _ID, bottom: float = 10, top: float = 12
) -> DamirBox:
    pivots = (
        Pivot(top, a_bar, _A + 1),
        Pivot(bottom, _A + 1, _A + 2),
        Pivot(top, _A + 2, _A + 3),
        Pivot(bottom, _A + 3, _F),
    )
    candidate = DamirBoxCandidate(setup_id, "rally", pivots, "admitted")
    return DamirBox(candidate, 1, bottom, top, _K, "down")


def _mirror_box(box: DamirBox, axis: float) -> DamirBox:
    a, b, c, d = (
        replace(pivot, price=axis - pivot.price) for pivot in box.candidate.pivots
    )
    down = box.end_side == "down"
    candidate = replace(
        box.candidate, orientation="drop" if down else "rally", pivots=(a, b, c, d)
    )
    return replace(
        box,
        candidate=candidate,
        bottom=axis - box.top,
        top=axis - box.bottom,
        end_side="up" if down else "down",
    )


def _input_boxes(case: _Geometry) -> tuple[DamirBox, ...]:
    first = _box(case.a_bar)
    if case.pair == "same_side":
        return first, _box(case.a_bar, setup_id=_ID + 1, bottom=12.5, top=14.5)
    if case.pair == "later_same_side":
        later = _box(case.a_bar, setup_id=_ID + 1, bottom=9)
        return first, replace(later, end_bar=_T)
    if case.pair is not None:
        return first, _mirror_box(_box(case.a_bar, setup_id=_ID + 1), 18.5)
    return (first,)


def _pivots(case: _Geometry) -> tuple[tuple[Pivot, ...], tuple[Pivot, ...]]:
    s_bar = _K - 3 if case.pair == "same_side" else _K - 1
    high = Pivot(12, s_bar, _K)
    if case.pair in ("opposing_arm", "opposing_touch"):
        up_arm = _ARM if case.pair == "opposing_arm" else _ARM + 1
        return (Pivot(6.5, s_bar, _K), case.e), (high, Pivot(10.5, _K + 1, up_arm))
    if case.pair == "later_same_side":
        later_start = Pivot(9.5, _ARM, _T)
        later_end = Pivot(7.5, _T + 1, _T + 2)
        return (case.e, later_end), (high, later_start)
    return (case.e,), (high,)


def _source(
    monkeypatch: pytest.MonkeyPatch,
    reflected: bool,
    rows: list[Bar],
    volume: FloatArray,
    case: _Geometry = _Geometry(),
) -> Candles:
    source = candles(rows, "short" if reflected else "long")
    times = source.ts.copy()
    if case.gap_bar is not None:
        times[case.gap_bar :] += np.timedelta64(7, "D")
    size = len(rows)
    prices = _input_boxes(case)
    lows, highs = _pivots(case)
    if reflected:
        prices = tuple(_mirror_box(box, 100) for box in prices)
        lows, highs = highs, lows
    swings = SwingSeries(
        np.zeros(size, np.int8),
        np.zeros(size, np.bool_),
        _visible(lows, size, reflected),
        _visible(highs, size, reflected),
    )
    atr = np.ones(size)
    atr[case.a_bar] = case.leg_atr
    detection = DamirBoxDetection(
        "first_break", prices, tuple(b.candidate for b in prices), len(highs), len(lows)
    )
    # Fix price recognition to isolate the predicates. Volume and the order
    # simulator always use production preparation and the normal run entry.
    monkeypatch.setattr(damir_box, "atr", lambda *_: atr)
    monkeypatch.setattr(damir_box, "swing_series", lambda *_: swings)
    monkeypatch.setattr(damir_retest, "detect_damir_boxes", lambda *_, **__: detection)
    return replace(source, ts=times, volume=volume[:size], volume_kind="tick")


def _visible(
    pivots: tuple[Pivot, ...], size: int, reflected: bool
) -> tuple[Pivot, ...]:
    return tuple(
        replace(pivot, price=100 - pivot.price) if reflected else pivot
        for pivot in pivots
        if pivot.confirm_index < size
    )


def _run(source: Candles) -> DamirVolumeRun:
    return run_damir_retest(source, hypothesis=_V, config=_config())


def _record(source: Candles) -> DamirVolumeRecord:
    (record,) = _run(source).records
    return record


def _boundary_volumes(predicate: str, delta: int) -> FloatArray:
    values = np.full(_W + 1, _BOUNDARY)
    # 20 * BOUNDARY fits exactly in binary64. One count changes its
    # correctly rounded MA20 by one ULP in either direction.
    if predicate == "leg_in":
        values[_A - 10] += delta
    elif predicate == "base":
        values[_A - 19] -= 200
        values[_F - 19] += delta
    else:
        values[_A - 19] -= 200
        values[_A - 1] += 100
        values[_F] -= 100
        if predicate == "break_bar":
            values[_K - 1] += delta
        else:
            values[_K] += 100
            values[_K + 1] += delta - 100
    return values


@pytest.mark.parametrize("predicate", ("leg_in", "base", "break_bar", "retest"))
@pytest.mark.parametrize("delta", (-1, 0, 1), ids=("ulp_below", "equal", "ulp_above"))
def test_r19_strict_binary64_volume_edges(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, predicate: str, delta: int
) -> None:
    source = _source(
        monkeypatch, reflected, _rows(), _boundary_volumes(predicate, delta)
    )
    record = _record(source)
    gates = {
        "leg_in": record.volume.leg_in,
        "base": record.volume.base,
        "break_bar": record.volume.break_bar,
        "retest": next(iter(record.retest_gates), None),
    }
    gate = gates[predicate]
    assert gate is not None
    ma20 = nextafter(_BOUNDARY, delta * inf) if delta else _BOUNDARY
    passed = delta == (-1 if predicate in ("leg_in", "break_bar") else 1)
    assert (gate.value, gate.ma20, gate.passed) == (_BOUNDARY, ma20, passed)


@pytest.mark.parametrize("tick", (59, 60, 61), ids=("below", "equal", "above"))
def test_r19_exact_spike_comparison_and_inclusive_ma20(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, tick: int
) -> None:
    volume = _volumes()
    volume[_K] += 340 - volume[_ARM - 19 : _ARM].sum()
    volume[_ARM] = tick
    case = _Geometry(e=Pivot(8, _ARM - 1, _ARM))
    record = _record(_source(monkeypatch, reflected, _rows(), volume, case))
    gate = record.retest_gates[0]
    assert (gate.first_bar, gate.close_bar) == (_ARM, _ARM)
    assert gate.ma20 == (340 + tick) / 20
    assert gate.value == (float(tick) if tick <= 60 else None)
    assert gate.status == ("comparison_failed" if tick <= 60 else "mean_unavailable")


@pytest.mark.parametrize("prior_delta", (-1, 0, 1))
def test_r19_spike_counts_stay_exact_beyond_binary64_sum_precision(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, prior_delta: int
) -> None:
    volume = _volumes()
    volume[_K] += 340 - volume[_ARM - 19 : _ARM].sum()
    volume[_ARM] = 60
    volume *= 2**46
    volume[_K + 1] += prior_delta
    case = _Geometry(e=Pivot(8, _ARM - 1, _ARM))
    record = _record(_source(monkeypatch, reflected, _rows(), volume, case))
    # The comparison at -1 has a three-count margin in the exact products.
    # A binary64 comparison to 3 * MA20 at this scale rounds it to equality.
    expected = None if prior_delta < 0 else volume[_ARM]
    assert record.retest_gates[0].value == expected


@pytest.mark.parametrize(
    ("a_bar", "status"), ((18, "ma20_unavailable"), (23, "mean_unavailable"))
)
def test_r19_warmup_ma20_and_unknown_spike_status(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, a_bar: int, status: str
) -> None:
    source = _source(
        monkeypatch, reflected, _rows(), _volumes(), _Geometry(a_bar=a_bar)
    )
    record = _record(source)
    assert record.volume.leg_in.status == status
    assert record.reason == "volume_static_failed"
    assert record.first_break is not None and record.first_break.bar == _K
    assert not record.leg_in_free_eligible
    assert not record.episodes


@pytest.mark.parametrize("empty", (True, False), ids=("empty", "all_spikes"))
def test_r19_mean_requires_at_least_one_retained_retest_row(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, empty: bool
) -> None:
    volume = _volumes()
    case = _Geometry(e=Pivot(9.8, _ARM, _ARM)) if empty else _Geometry()
    if not empty:
        volume[_K + 2 : _ARM + 1] = (1000, 4000)
    record = _record(_source(monkeypatch, reflected, _rows(), volume, case))
    gate = record.retest_gates[0]
    assert (gate.first_bar, gate.close_bar) == (_T if empty else _K + 2, _ARM)
    assert gate.status == "mean_unavailable" and gate.value is None
    assert gate.ma20 is not None
    assert all(episode.intent.bar > _ARM for episode in record.episodes)


@pytest.mark.parametrize("kind", ("real", "unknown"))
def test_r19_only_tick_volume_is_accepted(kind: Literal["real", "unknown"]) -> None:
    source = replace(candles([]), volume_kind=kind)
    with pytest.raises(ValueError, match=f"requires tick volume, got '{kind}'"):
        _run(source)
    assert run_damir_retest(source, hypothesis=_PRICE).records == ()


def test_r19_empty_tick_volume_can_run() -> None:
    run = run_damir_retest(replace(candles([]), volume_kind="tick"), hypothesis=_V)
    assert not run.records and not run.sim.events


@pytest.mark.parametrize("value", (np.nan, 2.5, -1, float(2**53 + 2)))
def test_r19_validates_the_entire_tick_series(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, value: float
) -> None:
    source = _source(monkeypatch, reflected, _rows(), _volumes())
    invalid = source.volume.copy()
    invalid[-1] = value
    with pytest.raises(ValueError, match=f"tick volume at row {_W}"):
        _run(replace(source, volume=invalid))
    assert (
        len(
            run_damir_retest(replace(source, volume=invalid), hypothesis=_PRICE).records
        )
        == 1
    )


@pytest.mark.parametrize("volume_passes", (True, False))
def test_r25_leg_in_free_flag_waives_only_the_price_leg(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, volume_passes: bool
) -> None:
    volume = _volumes() if volume_passes else np.full(_W + 1, 10.0)
    case = _Geometry(leg_atr=1.01)
    record = _record(_source(monkeypatch, reflected, _rows(), volume, case))
    assert record.leg_in.passed is False
    assert record.volume.passed is volume_passes
    assert record.leg_in_free_eligible is volume_passes
    assert record.window is not None and record.window.price_ready_bar == _T
    assert record.episodes == ()


def test_r19_raw_spike_break_and_formation_are_shared(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    source = _source(monkeypatch, reflected, _rows(), _volumes())
    run = _run(source)
    (record,) = run.records
    assert run.volume_label == "tick volume, single MT4 feed, broker unknown"
    assert run.detection is run.price_twin.detection
    assert record.volume.passed
    assert (record.volume.leg_in.first_bar, record.volume.leg_in.close_bar) == (
        _A - 9,
        _A,
    )
    assert record.volume.base.first_bar == _A
    assert record.volume.base.close_bar == _F
    k = record.volume.break_bar
    assert k is not None and k.first_bar == k.close_bar == _K
    assert k.value == 80 and k.ma20 == 16.75
    assert k.value > 3 * k.ma20 and k.passed


def test_r19_one_snapshot_for_volume_run_only(monkeypatch: pytest.MonkeyPatch) -> None:
    source = _source(monkeypatch, False, _rows(), _volumes())
    calls: list[FloatArray] = []

    def build(volume: FloatArray) -> PreparedVolumeSeries:
        calls.append(volume)
        return PreparedVolumeSeries(volume)

    monkeypatch.setattr(_damir_volume, "PreparedVolumeSeries", build)
    run_damir_retest(source, hypothesis=_PRICE, config=_config())
    assert not calls
    _run(source)
    assert len(calls) == 1 and calls[0] is source.volume


def test_r20_suspension_ignores_open_touch_and_rearms_as_a_new_episode(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    rows, volume = _rows(), _volumes()
    volume[_T] = 47
    rows[_T + 1] = _OPEN_TOUCH
    rows[_T + 2] = _TOUCH
    run = _run(_source(monkeypatch, reflected, rows, volume))
    (record,) = run.records
    old, new = record.episodes
    assert [gate.passed for gate in record.retest_gates[:3]] == [True, False, True]
    assert [touch.bar for touch in record.ineligible_touches] == [_T + 1]
    assert (
        old.logical_setup_id == new.logical_setup_id == record.logical_setup_id == _ID
    )
    assert (old.intent.bar, old.intent.pending_bars) == (_ARM, _W - _ARM)
    assert (new.intent.bar, new.intent.pending_bars) == (_T + 1, _W - _T - 1)
    assert old.order.setup_id != new.order.setup_id
    assert new.rearmed_after == old.order.setup_id
    assert (old.end_reason, old.order.outcome.bar) == ("volume_suspended", _T)
    assert (new.end_reason, new.order.outcome.bar) == ("filled", _T + 2)
    assert record.terminal is not None and record.terminal.reason == "filled"
    twin_order = run.price_twin.records[0].order
    assert twin_order is not None and twin_order.outcome.bar == _T + 1


def test_r20_resting_touch_wins_against_gate_failure_at_same_close(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    rows, volume = _rows(), _volumes()
    rows[_T] = _MIDPOINT
    volume[_T] = 47
    record = _record(_source(monkeypatch, reflected, rows, volume))
    (episode,) = record.episodes
    assert [gate.passed for gate in record.retest_gates[:3]] == [True, False, True]
    assert (episode.end_reason, episode.order.outcome.bar) == ("filled", _T)
    assert record.terminal is not None and record.terminal.bar == _T
    assert not record.ineligible_touches


def test_r20_early_t3_touch_is_terminal_even_with_later_volume_pass(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    rows = _rows()
    rows[_ARM] = _TOUCH
    record = _record(_source(monkeypatch, reflected, rows, _volumes()))
    assert record.volume.passed and record.retest_gates[0].passed
    assert record.reason == "early_touch" and record.early_touch_bar == _ARM
    assert record.terminal is not None and record.terminal.reason == "early_touch"
    assert not record.episodes and not record.ineligible_touches


def test_r20_first_price_ready_touch_can_precede_first_volume_arm(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    rows, volume = _rows(), _volumes()
    rows[_T] = rows[_T + 2] = _TOUCH
    volume[_K + 2 : _ARM + 1] = 18
    record = _record(_source(monkeypatch, reflected, rows, volume))
    (episode,) = record.episodes
    assert not record.retest_gates[0].passed and record.retest_gates[1].passed
    assert [touch.bar for touch in record.ineligible_touches] == [_T]
    assert record.early_touch_bar is None and episode.intent.bar == _T
    assert episode.rearmed_after is None
    assert (episode.end_reason, episode.order.outcome.bar) == ("filled", _T + 2)


def test_r20_continuous_pass_keeps_oldest_same_side_priority(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    rows = _rows()
    touch_bar = _T + 3
    rows[touch_bar] = (11.25, 12.5, 9.25, 9.25)
    case = _Geometry(pair="same_side")
    source = _source(monkeypatch, reflected, rows, _volumes(), case)
    run = _run(source)
    old, new = run.records
    (earliest,) = old.episodes
    (latest,) = new.episodes
    assert earliest.intent.bar == _ARM
    assert latest.intent.bar == touch_bar - 1
    assert earliest.end_reason == "filled"
    assert latest.end_reason == "skipped_busy"
    assert earliest.order.outcome.bar == latest.order.outcome.bar == touch_bar
    assert new.terminal is not None and new.terminal.reason == "skipped_busy"
    assert all(event.kind != "replaced" for event in run.sim.events)


def test_r20_rearmed_same_side_order_takes_new_priority(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    rows, volume = _rows(), _volumes()
    # The later break and pivot leave the volume burst outside its retest mean.
    volume[_T : _T + 2] = (47, 35)
    rows[_T] = (8.75, 9.25, 7.75, 8.25)
    rows[_T + 1] = (8.25, 8.5, 7.5, 8.25)
    rows[_T + 2] = rows[_T + 3] = (8.25, 8.5, 8, 8.25)
    touch_bar = _T + 4
    # Both resting edges are 0.5 price units from the open.
    rows[touch_bar] = (9.5, 10, 8.25, 8.25)
    case = _Geometry(pair="later_same_side")
    first, later = _run(_source(monkeypatch, reflected, rows, volume, case)).records
    original, rearmed = first.episodes
    (competitor,) = later.episodes
    assert (original.end_reason, original.order.outcome.bar) == ("volume_suspended", _T)
    assert (original.intent.bar, competitor.intent.bar, rearmed.intent.bar) == (
        _ARM,
        _T + 2,
        _T + 3,
    )
    assert rearmed.rearmed_after == original.order.setup_id
    assert (rearmed.end_reason, competitor.end_reason) == ("skipped_busy", "filled")
    assert rearmed.order.outcome.bar == competitor.order.outcome.bar == touch_bar


def test_r20_price_twin_matches_direct_run_at_stressed_costs(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    rows, volume = _rows(), _volumes()
    volume[_T] = 47
    price_fill = _T + 1
    rows[price_fill] = rows[price_fill + 1] = (10.45, 10.75, 9.25, 9.25)
    rows[price_fill + 2] = (12.25, 12.5, 12, 12.25)
    source = _source(monkeypatch, reflected, rows, volume)
    base = _config(spread=0.30)
    config = replace(base, costs=stressed_costs(base.costs))

    run = run_damir_retest(source, hypothesis=_V, config=config)
    direct = run_damir_retest(source, hypothesis=_PRICE, config=config)
    twin = run.price_twin
    (price_trade,) = direct.sim.trades
    (volume_trade,) = run.sim.trades
    assert (price_trade.fill_bar, volume_trade.fill_bar) == (price_fill, price_fill + 1)
    assert twin.sim == direct.sim
    assert (twin.hypothesis, twin.detection, twin.records) == (
        direct.hypothesis,
        direct.detection,
        direct.records,
    )


def test_r23_resting_gap_invalid_consumes_and_falls_through(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    rows = _rows()
    touch_bar = _T + 3
    rows[touch_bar] = (11.25, 12.5, 9.25, 9.25)
    source = _source(
        monkeypatch, reflected, rows, _volumes(), _Geometry(pair="same_side")
    )
    edge_intent = damir_retest._edge_intent

    def tighter_stop(
        first: DamirBreak | None,
        window: DamirRetestWindow | None,
        decision: damir_retest._Decision,
    ) -> CardIntent | None:
        intent = edge_intent(first, window, decision)
        entry = 90.0 if reflected else 10.0
        if intent is None or intent.entry_level != entry:
            return intent
        # Force a positive raw risk that rounds to zero on the R12 grid.
        return replace(intent, stop_level=nextafter(entry, -inf if reflected else inf))

    monkeypatch.setattr(damir_retest, "_edge_intent", tighter_stop)
    rejected, filled = _run(source).records
    (first_episode,) = rejected.episodes
    (second_episode,) = filled.episodes
    assert first_episode.order.outcome.kind == "rejected"
    assert first_episode.end_reason == "gap_invalid"
    assert second_episode.end_reason == "filled"
    assert rejected.terminal is not None and rejected.terminal.reason == "gap_invalid"
    assert (
        first_episode.order.outcome.bar == second_episode.order.outcome.bar == touch_bar
    )


def _opposing_rows() -> list[Bar]:
    rows = _rows()
    rows[_K] = (9.25, 10.5, 8, 9.25)
    return rows


def test_r20_submission_t1_consumes_with_gap_link_and_preserves_twin_bytes(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    rows, volume = _opposing_rows(), _volumes()
    volume[_T] = 47
    rows[_T + 2] = (9.25, 10, 8.5, 9.25)
    case = _Geometry(pair="opposing_arm", gap_bar=30)
    source = _source(monkeypatch, reflected, rows, volume, case)
    run = _run(source)
    for record in run.records:
        (episode,) = record.episodes
        assert record.volume.passed
        assert [gate.passed for gate in record.retest_gates[:3]] == [True, False, True]
        assert episode.order.placement is None
        assert episode.order.outcome.kind == "both_sides"
        assert episode.end_reason == "submission_t1"
        assert record.terminal is not None
        assert (record.terminal.reason, record.terminal.bar) == ("submission_t1", _ARM)
        assert record.gap_span and episode.order.order_gap_span
    assert not run.gap_excluded.orders
    assert not run.sim.trades
    direct = run_damir_retest(source, hypothesis=_PRICE, config=_config())
    assert pickle.dumps(run.price_twin, protocol=5) == pickle.dumps(direct, protocol=5)


def test_r20_executable_opposing_resting_touches_consume_both(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    rows = _opposing_rows()
    rows[_T + 1] = (9.25, 10, 8.5, 9.25)
    source = _source(
        monkeypatch, reflected, rows, _volumes(), _Geometry(pair="opposing_touch")
    )
    run = _run(source)
    for record in run.records:
        (episode,) = record.episodes
        assert episode.order.placement is not None
        assert episode.order.outcome.kind == "both_sides"
        assert episode.end_reason == "resting_both_sides"
        assert record.terminal is not None
        assert (record.terminal.reason, record.terminal.bar) == (
            "resting_both_sides",
            _T + 1,
        )


@pytest.mark.parametrize("midpoint", (True, False), ids=("midpoint", "w"))
def test_r20_midpoint_and_w_end_suspended_setups(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, midpoint: bool
) -> None:
    rows, volume = _rows(_W + 1), _volumes()
    volume[_T] = 47
    if midpoint:
        rows[_T + 1] = _MIDPOINT
    record = _record(_source(monkeypatch, reflected, rows, volume))
    assert record.episodes[-1].end_reason == "volume_suspended"
    assert record.terminal is not None
    if midpoint:
        assert (record.terminal.reason, record.terminal.bar) == ("midpoint", _T + 1)
        assert len(record.episodes) == 1
        assert [touch.bar for touch in record.ineligible_touches] == [_T + 1]
    else:
        assert (record.terminal.reason, record.terminal.bar) == ("window_end", _W)
        assert record.episodes[-1].order.outcome.bar < _W


@pytest.mark.parametrize("touch", (False, True), ids=("expiring", "touch_at_w"))
def test_r20_w_is_last_executable_row_for_resting_order(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, touch: bool
) -> None:
    rows, volume = _rows(_W + 1), _volumes()
    volume[_K + 2 :] = np.arange(1, len(volume) - _K - 1)
    volume[_T + 4] = 1000
    if touch:
        rows[_W] = rows[_W + 1] = _MIDPOINT
    else:
        rows[_W + 1] = _TOUCH
    record = _record(_source(monkeypatch, reflected, rows, volume))
    assert all(gate.passed for gate in record.retest_gates)
    (episode,) = record.episodes
    expected = "filled" if touch else "window_end"
    assert (episode.end_reason, episode.order.outcome.bar) == (expected, _W)
    assert record.terminal is not None and record.terminal.reason == expected


def test_r24_resting_at_horizon_ignores_final_close_volume_failure(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    volume = _volumes()
    volume[_T] = 47
    record = _record(_source(monkeypatch, reflected, _rows(_T), volume))
    (episode,) = record.episodes
    assert (
        record.retest_gates[-1].close_bar == _T and not record.retest_gates[-1].passed
    )
    assert (episode.end_reason, episode.order.outcome.kind) == ("horizon", "expired")
    assert episode.order.outcome.reason == "end_of_data"
    assert episode.order.logical_end_bar is None and record.terminal is None
    assert record.no_next_bar is None


@pytest.mark.parametrize("rearm", (False, True), ids=("first_arm", "rearm"))
def test_r24_final_close_no_next_bar(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, rearm: bool
) -> None:
    volume = _volumes()
    volume[_T] = 47
    last = _T + 1 if rearm else _ARM
    record = _record(_source(monkeypatch, reflected, _rows(last), volume))
    assert record.retest_gates[-1].passed
    assert record.no_next_bar == last and record.terminal is None
    if rearm:
        (episode,) = record.episodes
        assert episode.end_reason == "volume_suspended"
    else:
        assert record.reason == "no_next_bar" and record.episodes == ()


def test_r24_final_close_failed_volume_is_a_known_veto(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    volume = _volumes()
    volume[_K + 2 : _ARM + 1] = 18
    record = _record(_source(monkeypatch, reflected, _rows(_ARM), volume))
    assert not record.retest_gates[-1].passed
    assert record.reason == "unresolved" and record.no_next_bar is None
    assert not record.episodes


def test_r26_touch_evidence_includes_rows_after_fill(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    rows, volume = _rows(), _volumes()
    volume[_T] = 47
    rows[_T + 1] = _OPEN_TOUCH
    rows[_T + 2] = rows[_T + 4] = rows[_T + 6] = _TOUCH
    record = _record(_source(monkeypatch, reflected, rows, volume))
    assert record.terminal is not None
    assert (record.terminal.reason, record.terminal.bar) == ("filled", _T + 2)
    assert record.window is not None
    assert tuple(touch.bar for touch in record.window.touches) == (
        _T + 1,
        _T + 2,
        _T + 4,
        _T + 6,
    )
    assert tuple(touch.bar for touch in record.ineligible_touches) == (_T + 1,)


@pytest.mark.parametrize(("gap_hours", "flag"), ((73, True), (72, False)))
def test_r27_gap_in_earliest_volume_spike_lookback(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, gap_hours: int, flag: bool
) -> None:
    rows = _rows()
    rows[_T] = _TOUCH
    source = _source(monkeypatch, reflected, rows, _volumes())
    # The A−9 spike lookback spans a Friday-to-Monday gap with fixed UTC offsets.
    start = _A - 28
    gap_bar = start + 3
    hour = np.timedelta64(1, "h")
    times = np.datetime64("2024-12-06T03:00") + np.arange(len(rows)) * hour
    times[gap_bar:] += (gap_hours - 1) * hour

    run = _run(replace(source, ts=times))
    (record,) = run.records
    assert (record.gap_start_bar, record.volume.source_start_bar, record.gap_span) == (
        start,
        start,
        flag,
    )
    (episode,) = record.episodes
    assert episode.order.order_gap_span is flag
    (price,) = run.price_twin.records
    assert price.gap_start_bar == _A - 9 and not price.gap_span
