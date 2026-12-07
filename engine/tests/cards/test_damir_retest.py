"""D-140 H1 edge-retest predicates, causal decisions and simulator joins."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import inf, nan, nextafter

import numpy as np
import pytest
from engine.cards import card_sim_config, damir_box, damir_retest
from engine.cards._damir_retest_evidence import (
    DamirBreak,
    DamirBreakLeg,
    DamirRetestRecord,
)
from engine.cards._swing import Pivot, SwingSeries
from engine.cards.damir_box import (
    DamirBox,
    DamirBoxCandidate,
    DamirBoxDetection,
    DamirBoxOrientation,
)
from engine.cards.damir_retest import (
    DamirEdgeHypothesis,
    DamirRetestRun,
    run_damir_retest,
)
from engine.data import Candles
from engine.sim import (
    CardIntent,
    CostModel,
    Direction,
    SimConfig,
    SimResult,
    run_policy,
)
from engine.sim.simulator import _Bar

from ._fixtures import Bar, candles
from .test_damir_box import _REAL_ROWS

_REVERSAL: DamirEdgeHypothesis = "H-055@R12"
_CONTINUATION: DamirEdgeHypothesis = "H-055B@R12"
_BREAK = 20
_END = 50
_ARM = 23
_ACTIVE = _ARM + 1
_A = 14
_PAD: Bar = (9.25, 9.5, 9.25, 9.25)
_S = Pivot(12, 18, _BREAK)
_E = Pivot(8, 21, _ARM)
_BREAK_FACT = DamirBreak(_BREAK, "down", "short", 9.25, 1, _END, True)


def _config(spread: float = 0) -> SimConfig:
    return card_sim_config(CostModel(spread, 0, 0, 0, 0, None))


def _rows(last: int = _END) -> list[Bar]:
    rows = [_PAD] * (last + 1)
    rows[_A - 9 : _BREAK] = [(11, 12, 10, 11)] * (_BREAK - _A + 9)
    rows[_BREAK] = (9.25, 9.5, 8, 9.25)
    return rows


@dataclass(frozen=True, kw_only=True)
class _CaseInputs:
    hypothesis: DamirEdgeHypothesis = _REVERSAL
    reflected: bool = False
    config: SimConfig | None = None
    starts: tuple[Pivot, ...] = (_S,)
    ends: tuple[Pivot, ...] = (_E,)
    leg_atr: float = 1
    a_index: int = _A
    continuation: bool = False
    form_atr: float = 1
    gap_bar: int | None = None
    atr_overrides: tuple[tuple[int, float], ...] = ()


def _case_source(
    monkeypatch: pytest.MonkeyPatch,
    rows: Sequence[Bar],
    inputs: _CaseInputs = _CaseInputs(),
) -> Candles:
    reflected = inputs.reflected
    side: Direction = "short" if reflected else "long"
    source = candles(rows, side)
    if inputs.gap_bar is not None:
        timestamps = source.ts.copy()
        timestamps[inputs.gap_bar :] += np.timedelta64(7, "D")
        source = replace(source, ts=timestamps)
    first_pivots = (
        Pivot(12, inputs.a_index, 15),
        Pivot(10, 15, 16),
        Pivot(12, 16, 17),
        Pivot(10, 17, 18),
    )
    pivots = tuple(
        replace(pivot, price=100 - pivot.price) if reflected else pivot
        for pivot in first_pivots
    )
    a, b, c, d = pivots
    orientation: DamirBoxOrientation = (
        "drop" if reflected != inputs.continuation else "rally"
    )
    if inputs.continuation:
        a, b, c, d = (
            replace(p, price=q.price) for p, q in ((a, b), (b, a), (c, d), (d, c))
        )
    candidate = DamirBoxCandidate(7, orientation, (a, b, c, d), "admitted")
    box = (
        DamirBox(candidate, inputs.form_atr, 88, 90, _BREAK, "up")
        if reflected
        else DamirBox(candidate, inputs.form_atr, 10, 12, _BREAK, "down")
    )
    atr_values = np.ones(len(rows))
    atr_values[inputs.a_index] = inputs.leg_atr
    atr_values[box.form_bar] = inputs.form_atr
    for row, value in inputs.atr_overrides:
        atr_values[row] = value

    def visible(pivots: tuple[Pivot, ...]) -> tuple[Pivot, ...]:
        return tuple(
            replace(pivot, price=100 - pivot.price) if reflected else pivot
            for pivot in pivots
            if pivot.confirm_index < len(rows)
        )

    starts, ends = inputs.starts, inputs.ends
    highs, lows = (ends, starts) if reflected else (starts, ends)
    swings = SwingSeries(
        np.zeros(len(rows), dtype=np.int8),
        np.zeros(len(rows), dtype=np.bool_),
        visible(lows),
        visible(highs),
    )
    monkeypatch.setattr(damir_box, "atr", lambda *_: atr_values)
    monkeypatch.setattr(damir_box, "swing_series", lambda *_: swings)
    monkeypatch.setattr(
        damir_retest,
        "detect_damir_boxes",
        lambda *_, **__: DamirBoxDetection(
            "first_break", (box,), (candidate,), len(highs), len(lows)
        ),
    )
    return source


def _case(
    monkeypatch: pytest.MonkeyPatch,
    rows: Sequence[Bar],
    inputs: _CaseInputs = _CaseInputs(),
) -> DamirRetestRun:
    source = _case_source(monkeypatch, rows, inputs)
    return run_damir_retest(
        source, hypothesis=inputs.hypothesis, config=inputs.config or _config()
    )


def _only(run: DamirRetestRun) -> DamirRetestRecord:
    (record,) = run.records
    return record


@pytest.mark.parametrize("hypothesis", (_REVERSAL, _CONTINUATION))
@pytest.mark.parametrize("side", ("long", "short"))
def test_r01_r02_r10_real_detection_preserves_first_break_population(
    side: Direction,
    hypothesis: DamirEdgeHypothesis,
) -> None:
    run = run_damir_retest(candles(_REAL_ROWS, side), hypothesis=hypothesis)
    record = _only(run)
    first = record.first_break
    assert first is not None and first.bar == 23
    assert first.side == ("up" if side == "long" else "down")
    assert first.side_eligible is (hypothesis == _CONTINUATION)
    assert run.sim.config.costs.spread == 0.30
    assert run.sim.config.costs.slippage == 0.15
    assert run.sim.config.costs.rollover is not None


def test_r01_r02_empty_malformed_and_exact_config_contract() -> None:
    assert run_damir_retest(candles([]), hypothesis=_REVERSAL).records == ()
    source = candles(_REAL_ROWS)
    with pytest.raises(ValueError, match="row 0: invalid OHLC"):
        run_damir_retest(
            replace(source, low=np.full(len(source.ts), nan)), hypothesis=_REVERSAL
        )
    with pytest.raises(ValueError, match="start_balance"):
        run_damir_retest(
            source,
            hypothesis=_REVERSAL,
            config=replace(_config(), start_balance=10_000.0),
        )
    bad = replace(
        _config(), costs=CostModel(np.zeros(len(source.ts) - 1), 0, 0, 0, 0, None)
    )
    with pytest.raises(ValueError, match="spread shape"):
        run_damir_retest(source, hypothesis=_REVERSAL, config=bad)


def test_r02_bad_spread_vector_raises_before_touch_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad = card_sim_config(CostModel(np.zeros(1), 0, 0, 0, 0, None))
    with pytest.raises(ValueError, match="spread shape"):
        _case(monkeypatch, _rows(), _CaseInputs(config=bad))


@pytest.mark.parametrize("reflected", (False, True))
@pytest.mark.parametrize(
    "value,passed",
    ((1.0, True), (nextafter(1.0, inf), False), (nextafter(1.0, 0), True)),
)
def test_r09_leg_threshold_next_binary64_and_r25_leg_free_flag(
    monkeypatch: pytest.MonkeyPatch,
    reflected: bool,
    value: float,
    passed: bool,
) -> None:
    record = _only(
        _case(monkeypatch, _rows(), _CaseInputs(reflected=reflected, leg_atr=value))
    )
    assert record.leg_in.start_bar == _A - 9
    assert record.leg_in.distance == 2 and record.leg_in.passed is passed
    assert record.leg_in_free_eligible
    assert record.reason == ("armed" if passed else "leg_size")


@pytest.mark.parametrize("a_index,atr_value", ((8, 1), (_A, 0), (_A, nan)))
def test_r09_r25_leg_free_keeps_required_history(
    monkeypatch: pytest.MonkeyPatch,
    a_index: int,
    atr_value: float,
) -> None:
    record = _only(
        _case(monkeypatch, _rows(), _CaseInputs(a_index=a_index, leg_atr=atr_value))
    )
    assert record.reason == "leg_history" and not record.leg_in_free_eligible
    assert record.window is not None


@pytest.mark.parametrize("reflected", (False, True))
def test_r10_r14_rally_drop_mirror_exact_order_geometry(
    monkeypatch: pytest.MonkeyPatch,
    reflected: bool,
) -> None:
    for hypothesis, continuation in ((_REVERSAL, False), (_CONTINUATION, True)):
        record = _only(
            _case(
                monkeypatch,
                _rows(),
                _CaseInputs(
                    hypothesis=hypothesis,
                    reflected=reflected,
                    continuation=continuation,
                    form_atr=2,
                ),
            )
        )
        intent = record.intent
        assert intent is not None and intent.bar == _ARM
        assert (intent.entry_level, intent.stop_level) == (
            (90, 87.95) if reflected else (10, 12.05)
        )
        assert intent.pending_bars == _END - _ARM
        assert intent.risk_fraction == 0.01 and intent.target_multiple == 2


@pytest.mark.parametrize(
    "price,passes",
    ((9.0, True), (nextafter(9.0, inf), False), (nextafter(9.0, 0), True)),
)
def test_r10_depth_inclusive_next_binary64_and_all_three_rows(
    monkeypatch: pytest.MonkeyPatch,
    price: float,
    passes: bool,
) -> None:
    rows = _rows()
    rows[_BREAK] = (9.25, 9.5, price, 9.25)
    record = _only(_case(monkeypatch, rows))
    assert record.window is not None and record.window.initiative_passed is passes
    truncated = _only(_case(monkeypatch, rows[: _BREAK + 2]))
    assert truncated.window is not None and truncated.window.initiative_passed is None
    assert truncated.reason == "unresolved"


def test_r10_up_break_depth_passes_at_equality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows()
    rows[_BREAK] = (9.25, 9.5, 9, 9.25)
    record = _only(_case(monkeypatch, rows, _CaseInputs(reflected=True)))
    assert record.window is not None
    assert record.window.initiative_extreme == 91
    assert record.window.initiative_passed is True


def test_r11_latest_same_close_s_and_first_e_with_pre_break_extreme(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = Pivot(12, 16, _BREAK)
    end = Pivot(8, _BREAK - 1, _BREAK + 1)
    record = _only(
        _case(
            monkeypatch,
            _rows(),
            _CaseInputs(
                starts=(Pivot(13, 14, 18), start, Pivot(15, 20, 22)),
                ends=(Pivot(9, 17, _BREAK), end, _E),
            ),
        )
    )
    assert record.window is not None
    assert record.window.break_leg == DamirBreakLeg(start, end, 4 / 3)
    assert record.window.price_ready_bar == _BREAK + 3


@pytest.mark.parametrize(
    "price,valid",
    ((10.0, False), (nextafter(10.0, 0), True), (nextafter(10.0, inf), False)),
)
def test_r11_first_e_is_pinned_at_strict_edge(
    monkeypatch: pytest.MonkeyPatch,
    price: float,
    valid: bool,
) -> None:
    pinned = replace(_E, price=price)
    record = _only(
        _case(
            monkeypatch,
            _rows(),
            _CaseInputs(ends=(pinned, replace(_E, confirm_index=25))),
        )
    )
    assert record.window is not None and record.window.break_leg.end == pinned
    assert (record.window.break_leg.speed is not None) is valid
    assert record.reason == ("armed" if valid else "invalid_break_leg")


@pytest.mark.parametrize("span", (-1, 0, 1))
@pytest.mark.parametrize("price", (8.0, nextafter(8.0, inf), nextafter(8.0, 0)))
def test_r11_signed_speed_and_extreme_span_require_strict_positivity(
    span: int, price: float
) -> None:
    end = Pivot(8, 15 + span, 24)
    start = Pivot(price, 15, 20)
    result = damir_retest._break_speed(start, end, True, 10)
    assert (result is not None) is (span > 0 and price > 8)
    assert (
        damir_retest._break_speed(Pivot(1e308, 15, 20), Pivot(-1e308, 16, 23), True, 10)
        is None
    )


def test_r11_r12_r24_e_on_window_end_is_evidence_only_and_missing_requires_full_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    end = replace(_E, confirm_index=_END)
    record = _only(_case(monkeypatch, _rows(), _CaseInputs(ends=(end,))))
    assert record.window is not None and record.window.break_leg.end == end
    assert record.reason == "window_end" and record.window.price_ready_bar is None
    for last, reason in ((_END - 1, "unresolved"), (_END, "missing_break_leg")):
        assert (
            _only(_case(monkeypatch, _rows(last), _CaseInputs(ends=()))).reason
            == reason
        )


def test_r12_ratio_equality_fails_and_touch_inputs_do_not_change_activation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # At row 24, (10 - 8) / (24 - 19) / 0.5 is exactly 0.8.
    end = Pivot(8, 19, 23)
    exact = DamirBreakLeg(Pivot(10, 15, 20), end, 0.5)
    assert damir_retest._ratio(exact, _BREAK_FACT, 10, 24) == 0.8
    assert damir_retest._ratio(exact, _BREAK_FACT, 10, 19) is None
    assert damir_retest._price_ready(exact, _BREAK_FACT, 10, 24) == 25
    faster = replace(exact, speed=nextafter(0.5, inf))
    assert damir_retest._price_ready(faster, _BREAK_FACT, 10, 24) == 24
    slower = replace(exact, speed=nextafter(0.5, 0))
    assert damir_retest._price_ready(slower, _BREAK_FACT, 10, 24) == 25
    rows = _rows()
    cut = _only(_case(monkeypatch, rows[:_ACTIVE]))
    rows[_ACTIVE] = (10, 13, 5, 11.5)
    full = _only(_case(monkeypatch, rows))
    assert cut.window is not None and full.window is not None
    assert cut.window.price_ready_bar == full.window.price_ready_bar == _ACTIVE
    assert cut.reason == "no_next_bar" and full.reason == "armed"


@pytest.mark.parametrize(
    "price,result",
    ((11.0, False), (nextafter(11.0, inf), True), (nextafter(11.0, 0), False)),
)
def test_r13_strict_raw_midpoint_in_both_directions(price: float, result: bool) -> None:
    assert damir_retest._midpoint_close(price, 11, True) is result
    assert damir_retest._midpoint_close(11 - (price - 11), 11, False) is result


def test_r13_early_touch_precedes_same_close_midpoint_and_r26_keeps_future_touches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows(249)
    rows[_BREAK] = (9.25, 10, 8, 9.25)
    rows[_BREAK + 1] = (10, 12, 8, 11.5)
    rows[_ACTIVE] = (9.9, 10, 9, 9.5)
    rows[_END] = (10, 10, 9, 9)
    rows[_END + 1] = rows[_END]
    record = _only(_case(monkeypatch, rows, _CaseInputs(ends=(Pivot(8, 19, 23),))))
    assert record.reason == "early_touch"
    assert record.early_touch_bar == record.midpoint_veto_bar == _BREAK + 1
    assert not record.leg_in_free_eligible and record.intent is None
    assert record.window is not None
    early, active, last = record.window.touches
    assert (early.bar, active.bar, last.bar) == (_BREAK + 1, _ACTIVE, _END)
    assert early.ratio is not None and not early.ratio_known_before_bar
    assert not early.initiative_known_before_bar and active.initiative_passed_before_bar
    assert not active.midpoint_clear_at_open and active.ratio_known_before_bar
    assert last.race_fits
    assert [anchor.bar for anchor in record.window.control_anchors] == list(
        range(_BREAK + 1, _END + 1)
    )
    assert record.window.control_anchors[-1].next_bar == _END + 1


@pytest.mark.parametrize("reflected", (False, True))
def test_r25_control_anchors_keep_running_raw_extreme_and_earliest_tie(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    rows = _rows()
    improvement = 7.123456789
    rows[_BREAK + 2] = rows[_BREAK]
    rows[_BREAK + 4] = (9.25, 9.5, improvement, 9.25)
    rows[_BREAK + 6] = rows[_BREAK + 4]
    record = _only(_case(monkeypatch, rows, _CaseInputs(reflected=reflected)))
    assert record.window is not None
    anchors = record.window.control_anchors
    assert len(anchors) == _END - _BREAK
    expected = [
        (low if not reflected else 100 - low, _BREAK + offset)
        for low, offset in [(8, 0)] * 3 + [(improvement, 4)] * (len(anchors) - 3)
    ]
    assert [(a.break_extreme, a.break_extreme_bar) for a in anchors] == expected


@pytest.mark.parametrize("spread,expected", ((0.30, 89.99), (0.31, 90.0), (0.32, None)))
def test_r03_r13_t3_bid_then_ask_rounding_and_one_tick_miss(
    monkeypatch: pytest.MonkeyPatch,
    spread: float,
    expected: float | None,
) -> None:
    rows = _rows()
    # Reflection gives raw low 89.694, rounded bid 89.69 before spread.
    rows[_ACTIVE] = (9.5, 10.306, 9, 9.5)
    record = _only(
        _case(monkeypatch, rows, _CaseInputs(reflected=True, config=_config(spread)))
    )
    assert record.window is not None
    touches = record.window.touches
    assert (touches[0].quote if touches else None) == expected


def test_r03_r13_t3_inclusive_epsilon_on_executable_comparison() -> None:
    digits = 2
    epsilon = 1e-9
    inside = nextafter(-epsilon, 0)
    outside = nextafter(-epsilon, -inf)
    for quote, expected in (
        (inside, True),
        (-epsilon, True),
        (outside, False),
        (-0.01, False),
    ):
        assert (
            _Bar(0, quote, quote, quote, quote, 0, 0).adverse_touch("short", 0, digits)
            is expected
        )
        assert (
            _Bar(0, -quote, -quote, -quote, -quote, 0, 0).adverse_touch(
                "long", 0, digits
            )
            is expected
        )


@pytest.mark.parametrize(
    "ratio,band",
    (
        (None, None),
        (nextafter(0.5, 0), "slow"),
        (0.5, "middle"),
        (nextafter(0.5, inf), "middle"),
        (nextafter(0.8, 0), "middle"),
        (0.8, "fast"),
        (nextafter(0.8, inf), "fast"),
    ),
)
def test_r26_ratio_bands_at_adjacent_binary64_values(
    ratio: float | None, band: str | None
) -> None:
    assert damir_retest._band(ratio) == band


@pytest.mark.parametrize(
    "last,kind,reason",
    (
        (_END, "expired", None),
        (_END - 1, "expired", "end_of_data"),
        (_ACTIVE - 1, None, None),
    ),
)
def test_r14_r24_nominal_expiry_horizon_and_no_next_bar(
    monkeypatch: pytest.MonkeyPatch,
    last: int,
    kind: str | None,
    reason: str | None,
) -> None:
    record = _only(_case(monkeypatch, _rows(last)))
    if kind is None:
        assert record.order is None and record.reason == "no_next_bar"
        return
    order = record.order
    assert order is not None
    assert (order.outcome.kind, order.outcome.reason) == (kind, reason)
    assert order.logical_end_bar == (_END if reason is None else None)


def test_r14_r23_last_row_touch_and_stop_first_beat_midpoint_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows()
    rows[_END] = (10, 13, 5, 11.5)
    record = _only(_case(monkeypatch, rows))
    order = record.order
    assert order is not None and order.exit is not None and order.fill_date is not None
    assert order.outcome.kind == "filled" and order.outcome.price == 10
    assert order.outcome.bar == order.logical_end_bar == order.exit.bar == _END
    assert order.exit.reason == "sl" and order.exit.price == 12.05


def test_r12_r14_r24_arm_on_penultimate_close_includes_last_window_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _CaseInputs(ends=(replace(_E, confirm_index=_END - 1),))
    cut = _only(_case(monkeypatch, _rows(_END - 1), inputs))
    assert cut.reason == "no_next_bar" and cut.decision_bar == _END - 1
    rows = _rows()
    rows[_END] = (10, 10, 9, 9)
    full = _only(_case(monkeypatch, rows, inputs))
    assert full.intent is not None and full.intent.pending_bars == 1
    assert full.order is not None and full.order.outcome.kind == "filled"
    assert full.order.outcome.bar == _END


def test_r13_r23_buy_midpoint_cancel_acts_after_the_touch_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows()
    rows[_ACTIVE] = (9.5, 12, 9, 11.5)
    rows[_ACTIVE + 1] = (9.5, 14, 9, 9.5)
    record = _only(
        _case(monkeypatch, rows, _CaseInputs(reflected=True, config=_config(3)))
    )
    assert record.order is not None and record.order.outcome.kind == "cancelled"
    assert record.order.logical_end_bar == _ACTIVE
    assert record.window is not None and [
        touch.bar for touch in record.window.touches
    ] == [_ACTIVE + 1]


def test_r14_r23_nominal_expiry_beats_a_last_row_midpoint_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows()
    rows[_END] = (9.5, 12, 9, 11.5)
    inputs = _CaseInputs(reflected=True, config=_config(3))
    record = _only(_case(monkeypatch, rows, inputs))
    assert record.window is not None and record.window.first_midpoint_bar == _END
    assert record.order is not None and record.order.outcome.kind == "expired"
    assert record.order.logical_end_bar == _END and record.order.outcome.reason is None


def _exercise_policy(
    records: tuple[DamirRetestRecord, ...], rows: list[Bar]
) -> SimResult[CardIntent]:
    return run_policy(
        candles(rows),
        damir_retest._RetestPolicy(records),
        np.ones(len(rows)),
        _config(),
    )


def test_r23_t1_opposing_new_arms_preserve_simulator_setup_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    short = _only(_case(monkeypatch, _rows()))
    long = _only(_case(monkeypatch, _rows(), _CaseInputs(reflected=True)))
    records = (short, long)
    source = candles(_rows())
    timestamps = source.ts.copy()
    timestamps[_BREAK:] += np.timedelta64(7, "D")
    source = replace(source, ts=timestamps)
    policy = damir_retest._RetestPolicy(records)
    sim = run_policy(source, policy, np.ones(len(source.ts)), _config())
    assert [(event.kind, event.setup_id, event.bar) for event in sim.events] == [
        ("both_sides", 0, _ARM),
        ("both_sides", 1, _ARM),
    ]
    joined = damir_retest._join_orders(
        records, policy, sim, damir_retest._timeline(source)
    )
    for record in joined:
        assert record.order is not None and record.order.placement is None
        assert record.order.order_gap_span is True
        assert record.order.trade_gap_span is None


@pytest.mark.parametrize(
    "gap_bar,keep_order,keep_trade",
    ((None, True, True), (_BREAK, False, False), (_ACTIVE + 1, True, False)),
)
@pytest.mark.parametrize("closed", (False, True))
def test_r27_gap_excluded_view_filters_setup_order_and_trade_lifetimes(
    monkeypatch: pytest.MonkeyPatch,
    gap_bar: int | None,
    keep_order: bool,
    keep_trade: bool,
    closed: bool,
) -> None:
    rows = _rows()
    rows[_ACTIVE] = (9.5, 10, 9, 9.5)
    if closed:
        rows[_ACTIVE + 1] = (10, 13, 9, 10)
    run = _case(monkeypatch, rows, _CaseInputs(gap_bar=gap_bar))
    record = _only(run)
    assert record.order is not None
    trades = (*run.sim.trades, *run.sim.open_at_end)
    assert len(trades) == 1
    view = run.gap_excluded
    assert view.setups == ((record,) if keep_order else ())
    assert view.orders == ((record.order,) if keep_order else ())
    assert view.trades == (trades if keep_trade else ())


def test_r23_busy_is_frozen_before_same_row_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows()
    record = _only(_case(monkeypatch, rows))
    assert record.intent is not None
    second = replace(record, intent=replace(record.intent, bar=_ACTIVE))
    rows[_ACTIVE] = (9.5, 10, 9, 9.5)
    rows[_ACTIVE + 1] = (10, 13, 9, 10)
    sim = _exercise_policy((record, second), rows)
    assert [
        (event.kind, event.setup_id) for event in sim.events if event.bar == _ACTIVE + 1
    ] == [("skipped_busy", 1), ("closed", 0)]


def test_r23_resting_opposite_touches_consume_both_orders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows()
    short = _only(_case(monkeypatch, rows))
    long = _only(_case(monkeypatch, rows, _CaseInputs(reflected=True)))
    assert long.intent is not None
    earlier = replace(long, intent=replace(long.intent, bar=_ARM - 1))
    rows[_ARM] = (95, 95, 95, 95)
    rows[_ACTIVE] = (10, 10, 9, 10)
    sim = _exercise_policy((short, earlier), rows)
    assert [(event.kind, event.setup_id) for event in sim.setup_outcomes] == [
        ("both_sides", 0),
        ("both_sides", 1),
    ]


def test_r23_gap_invalid_falls_through_to_next_same_side_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows()
    record = _only(_case(monkeypatch, rows))
    assert record.intent is not None
    rejected = replace(
        record, intent=replace(record.intent, stop_level=nextafter(10.0, inf))
    )
    farther = replace(record, intent=replace(record.intent, entry_level=10.01))
    rows[_ACTIVE] = (10, 10.01, 9, 9.5)
    sim = _exercise_policy((farther, rejected), rows)
    assert [
        (event.kind, event.setup_id, event.reason)
        for event in sim.events
        if event.bar == _ACTIVE
    ] == [
        ("rejected", 1, "gap_invalid"),
        ("filled", 0, None),
    ]
    assert len(sim.open_at_end) == 1


@pytest.mark.parametrize("hours,flag", ((71, False), (72, False), (73, True)))
def test_r27_gap_is_strictly_longer_than_72_elapsed_hours(
    hours: int, flag: bool
) -> None:
    # 2024-11-01 crosses the US DST change but not the Athens DST change.
    first = np.datetime64("2024-11-01T22:00", "m")
    ts = np.array([first, first + np.timedelta64(hours, "h")])
    source = replace(candles([_PAD, _PAD]), ts=ts)
    time = damir_retest._timeline(source)
    assert time.spans_gap(0, 1) is flag
    assert not time.spans_gap(1, 1)


def test_r24_r26_prefix_decision_matches_when_order_ends_before_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows(250)
    rows[_ACTIVE] = (10, 13, 5, 11.5)
    full = _only(_case(monkeypatch, rows))
    cut = _only(_case(monkeypatch, rows[: _END + 2]))
    assert cut.order == full.order and cut.intent == full.intent
    assert cut.window is not None and full.window is not None
    assert replace(cut.window, touches=()) == replace(full.window, touches=())
    assert (
        tuple(replace(touch, race_fits=True) for touch in cut.window.touches)
        == full.window.touches
    )
