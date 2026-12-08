"""H-055C and H-055R rule boundaries and simulator integration."""

from collections.abc import Sequence
from dataclasses import replace
from math import inf, nan, nextafter
from unittest.mock import patch

import numpy as np
import pytest
from engine.cards import damir_box, damir_retest
from engine.cards._damir_break_variants import _OrderPlan, _VariantPolicy
from engine.cards._damir_retest_evidence import DamirVariantLevel, DamirVariantRecord
from engine.cards._run import card_costs
from engine.cards._swing import Pivot, SwingSeries, swing_series
from engine.cards.damir_box import DamirBox, DamirBoxCandidate, DamirBoxDetection
from engine.cards.damir_retest import DamirVariantHypothesis, DamirVariantRun
from engine.indicators import FloatArray, atr
from engine.sim import run_policy
from engine.sim.simulator import _Bar

from ._fixtures import Bar, candles
from .test_damir_box import _REAL_ROWS
from .test_damir_retest import (
    _BREAK_FACT,
    _E,
    _END,
    _case_source,
    _CaseInputs,
    _config,
    _rows,
)

_C: DamirVariantHypothesis = "H-055C@R12"
_R: DamirVariantHypothesis = "H-055R@R12"
_BREAK = _BREAK_FACT.bar
_C_CONFIRM = 26
_TERMINAL = _C_CONFIRM + 1
_DOWN_TERMINAL: Bar = (9.22, 9.24, 9.21, 9.22)
_RETURN: Bar = (9.25, 11.25, 9.25, 11)


def _run(
    monkeypatch: pytest.MonkeyPatch,
    rows: Sequence[Bar],
    hypothesis: DamirVariantHypothesis,
    inputs: _CaseInputs = _CaseInputs(),
) -> DamirVariantRun:
    source = _case_source(monkeypatch, rows, inputs)
    return damir_retest.run_damir_retest(
        source, hypothesis=hypothesis, config=inputs.config or _config()
    )


def _record(run: DamirVariantRun) -> DamirVariantRecord:
    (record,) = run.records
    return record


@pytest.mark.parametrize("hypothesis", (_C, _R))
def test_real_population_and_single_builds(hypothesis: DamirVariantHypothesis) -> None:
    source = candles(_REAL_ROWS)
    expected = damir_box.detect_damir_boxes(source, profile="first_break")
    with (
        patch.object(damir_box, "atr", wraps=atr) as atr_build,
        patch.object(damir_box, "swing_series", wraps=swing_series) as swing,
        patch.object(
            damir_retest, "detect_damir_boxes", wraps=damir_box.detect_damir_boxes
        ) as detect,
        patch.object(damir_retest, "card_costs", wraps=card_costs) as costs,
    ):
        run = damir_retest.run_damir_retest(source, hypothesis=hypothesis)
    assert run.detection == expected
    assert (
        atr_build.call_count,
        swing.call_count,
        detect.call_count,
        costs.call_count,
    ) == (
        1,
        1,
        1,
        1,
    )
    assert detect.call_args.args[0] is detect.call_args.kwargs["prepared"].candles
    assert all(
        record.first_break is None or record.first_break.side_eligible
        for record in run.records
    )


@pytest.mark.parametrize(
    ("high", "expected", "armed"),
    [(2.0, 0.5, False), (nextafter(2, -inf), nextafter(0.5, -inf), True)],
    ids=("equal_fails", "adjacent_below_passes"),
)
def test_c_ratio_once_at_third_inside(
    monkeypatch: pytest.MonkeyPatch, high: float, expected: float, armed: bool
) -> None:
    rows = _rows()
    rows[22:24] = [(1, high, 0, 1)] * 2
    rows[24:27] = [(1, 1.75, 0, 1)] * 3
    rows[27] = (1, 2.25, 0.5, 1)
    run = _run(
        monkeypatch,
        rows,
        _C,
        _CaseInputs(starts=(Pivot(4, 18, 20),), ends=(Pivot(0, 22, 23),)),
    )
    congestion = _record(run).congestions[0]
    assert (
        congestion.first_inside_bar,
        congestion.confirmation_bar,
        congestion.ratio,
    ) == (24, 26, expected)
    assert (congestion.intent is not None) is armed
    assert (congestion.reason == "ratio_failed") is not armed


@pytest.mark.parametrize(
    "continuation", (False, True), ids=("reversal", "continuation")
)
@pytest.mark.parametrize("reflected", (False, True), ids=("down", "up"))
def test_c_inside_close_is_inclusive(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, continuation: bool
) -> None:
    rows = _rows()
    # This wick would consume an Edge setup before it could arm.
    rows[22] = (9.25, 10.75, 9.25, 9.25)
    rows[24] = (9.25, 9.5, 9.25, 9.25)
    rows[25] = (9.25, 9.5, 9.25, 9.5)
    rows[26] = (9.25, 9.5, 9.25, 9.25)
    run = _run(
        monkeypatch,
        rows,
        _C,
        _CaseInputs(reflected=reflected, continuation=continuation),
    )
    congestion = _record(run).congestions[0]
    assert congestion.first_inside_bar == 24
    assert congestion.confirmation_bar == 26
    assert congestion.intent is not None
    assert congestion.intent.direction == ("long" if reflected else "short")
    assert congestion.intent.entry_level == (90.8 if reflected else 9.2)
    assert congestion.intent.stop_level == (87.95 if reflected else 12.05)


def test_c_entry_excludes_reference_wick(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows()
    rows[23] = (9.25, 9.5, 8.5, 9.25)
    (congestion,) = _record(_run(monkeypatch, rows, _C)).congestions
    assert congestion.first_inside_bar == 24
    assert congestion.levels[0].rounded_entry == 9.2


def test_c_ratio_includes_wick_before_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows()
    rows[22] = (9.25, 10.5, 9.25, 9.25)
    (congestion,) = _record(_run(monkeypatch, rows, _C)).congestions
    # The maximum high is on row 22, between E on 21 and confirmation on 23.
    assert congestion.ratio == pytest.approx((10.5 - 8) / (26 - 21) / (4 / 3))


def test_c_depth_failure_prevents_congestion_orders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _CaseInputs(atr_overrides=((_BREAK, 3),))
    run = _run(monkeypatch, _rows(), _C, case)
    record = _record(run)
    assert record.window is not None and record.window.initiative_passed is False
    assert record.congestions == ()
    assert run.sim.events == ()


def test_c_protective_stop_keeps_break_atr_on_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _CaseInputs(
        atr_overrides=((_BREAK, 1.25), (_C_CONFIRM, 1.5), (_TERMINAL, 1.75))
    )
    (congestion,) = _record(_run(monkeypatch, _rows(), _C, inputs)).congestions
    arm, replacement = congestion.levels[:2]
    assert (arm.bar, replacement.bar) == (_C_CONFIRM, _TERMINAL)
    assert arm.stop == replacement.stop == 12 + 0.05 * 1.25
    assert arm.entry == 9.25 - 0.05 * 1.5
    assert replacement.entry == 9.25 - 0.05 * 1.75


@pytest.mark.parametrize("reflected", (False, True), ids=("down", "up"))
@pytest.mark.parametrize(
    "return_close", (10, 13), ids=("edge_equality", "far_edge_gap")
)
def test_c_box_edge_ends_eligibility(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, return_close: float
) -> None:
    rows = _rows()
    rows[_C_CONFIRM] = (9.25, 10, 9.25, 9.25)
    rows[_TERMINAL] = (return_close, return_close, return_close, return_close)
    record = _record(_run(monkeypatch, rows, _C, _CaseInputs(reflected=reflected)))
    (congestion,) = record.congestions
    assert record.eligibility_end_bar == _TERMINAL
    assert congestion.order is not None
    assert congestion.order.outcome.kind == "cancelled"
    assert (congestion.terminal_bar, congestion.cancel_reason) == (
        _TERMINAL,
        "eligibility",
    )


@pytest.mark.parametrize("reflected", (False, True), ids=("down", "up"))
def test_c_terminal_touch_wins_and_exhausts(
    monkeypatch: pytest.MonkeyPatch, reflected: bool
) -> None:
    rows = _rows()
    rows[_TERMINAL] = (9.26, 9.4, 9.2, 9.22)
    record = _record(_run(monkeypatch, rows, _C, _CaseInputs(reflected=reflected)))
    first, second = record.congestions
    assert first.terminal_bar == _TERMINAL
    assert first.cancel_reason is None and len(first.levels) == 1
    assert first.order is not None
    assert first.order.outcome.kind == "filled" and first.order.outcome.bar == _TERMINAL
    assert first.order.outcome.price == (90.8 if reflected else 9.2)
    assert second.reason == "break_exhausted"
    assert second.intent is None and second.order is None


@pytest.mark.parametrize("reflected", (False, True), ids=("down", "up"))
@pytest.mark.parametrize(
    ("terminal", "reason"),
    [
        (_DOWN_TERMINAL, "terminal"),
        ((9.75, 9.8, 9.7, 9.75), "terminal"),
        ((9.8, 9.9, 9.75, 9.8), "adverse_terminal"),
    ],
    ids=("break_direction", "adverse_equality", "strict_adverse"),
)
def test_c_untouched_terminal_and_distinct_rearm(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, terminal: Bar, reason: str
) -> None:
    rows = _rows()
    rows[24] = (9.25, 9.75, 9.25, 9.25)
    rows[_TERMINAL] = terminal
    run = _run(monkeypatch, rows, _C, _CaseInputs(reflected=reflected))
    first, second = _record(run).congestions
    assert first.cancel_reason == reason
    assert first.adverse_crossing is (reason == "adverse_terminal")
    assert first.order is not None and first.order.outcome.kind == "cancelled"
    assert first.order.outcome.bar == _TERMINAL
    assert second.order is not None and second.order.setup_id != first.order.setup_id
    assert [event.kind for event in run.sim.events if event.bar == _TERMINAL] == [
        "cancelled"
    ]


def test_c_arm_and_replace_require_life(monkeypatch: pytest.MonkeyPatch) -> None:
    late = _CaseInputs(ends=(replace(_E, confirm_index=_END - 3),))
    (at_window_end,) = _record(_run(monkeypatch, _rows(), _C, late)).congestions
    assert (at_window_end.confirmation_bar, at_window_end.reason) == (
        _END,
        "window_end",
    )
    assert at_window_end.intent is None
    (truncated,) = _record(_run(monkeypatch, _rows(_C_CONFIRM), _C)).congestions
    assert truncated.reason == "no_next_bar" and truncated.intent is None
    run = _run(monkeypatch, _rows(), _C)
    (working,) = _record(run).congestions
    assert [(level.bar, level.life) for level in working.levels] == [
        (bar, _END - bar) for bar in range(_C_CONFIRM, _END)
    ]
    assert working.order is not None
    assert (working.order.outcome.kind, working.order.logical_end_bar) == (
        "expired",
        _END,
    )
    (shortened,) = _record(_run(monkeypatch, _rows(_C_CONFIRM + 2), _C)).congestions
    assert shortened.levels[-1].bar == _C_CONFIRM + 1
    assert shortened.order is not None and shortened.order.logical_end_bar is None
    assert shortened.order.outcome.reason == "end_of_data"


def test_c_missing_update_atr_cancels(monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = _CaseInputs(atr_overrides=((_TERMINAL, nan),))
    (congestion,) = _record(_run(monkeypatch, _rows(), _C, inputs)).congestions
    assert congestion.cancel_reason == "atr_unavailable"
    assert [level.bar for level in congestion.levels] == [_C_CONFIRM]
    assert congestion.order is not None
    assert (congestion.order.outcome.kind, congestion.order.outcome.bar) == (
        "cancelled",
        _TERMINAL,
    )


@pytest.mark.parametrize(
    "touched", (True, False), ids=("touch_wins", "ordinary_expiry")
)
def test_c_last_window_row_touch_or_expiry_precedes_close(
    monkeypatch: pytest.MonkeyPatch, touched: bool
) -> None:
    rows = _rows()
    rows[_END] = (9.25, 10.1, 9.2 if touched else 9.21, 10)
    (first,) = _record(_run(monkeypatch, rows, _C)).congestions
    assert first.order is not None and first.order.outcome.bar == _END
    assert first.order.outcome.kind == ("filled" if touched else "expired")
    assert first.terminal_reason == "eligibility" and first.cancel_reason is None


def test_c_same_tick_replace_resets_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    case = _CaseInputs(atr_overrides=((_TERMINAL, 0.9),))
    (congestion,) = _record(_run(monkeypatch, _rows(), _C, case)).congestions
    arm, replacement = congestion.levels[:2]
    assert arm.entry != replacement.entry
    assert arm.rounded_entry == replacement.rounded_entry == 9.2
    policy = _VariantPolicy()
    policy.add((0, 0), _BREAK_FACT, _OrderPlan((arm, replacement)))
    policy.add((1, 0), _BREAK_FACT, _OrderPlan((arm,)))
    rows = _rows()
    rows[_TERMINAL + 1] = (9.25, 9.5, 9.2, 9.25)
    result = run_policy(candles(rows), policy, _atr(rows), _config())
    assert [(event.setup_id, event.kind) for event in result.setup_outcomes] == [
        (0, "skipped_busy"),
        (1, "filled"),
    ]


@pytest.mark.parametrize(
    ("close", "ratio", "armed"),
    [(11.0, 0.8, True), (nextafter(11, -inf), nextafter(0.8, -inf), False)],
    ids=("equal_passes", "adjacent_below_exhausts"),
)
def test_r_ratio_threshold_exhaustion(
    monkeypatch: pytest.MonkeyPatch, close: float, ratio: float, armed: bool
) -> None:
    rows = _rows()
    rows[27] = (10, 12, 10, close)
    rows[28] = (11, 14, 11, 12)
    case = _CaseInputs(starts=(Pivot(11, 18, 20),), ends=(Pivot(0, 22, 23),))
    record = _record(_run(monkeypatch, rows, _R, case))
    returned = record.first_return
    assert returned is not None and returned.bar == 27 and returned.ratio == ratio
    assert (returned.intent is not None) is armed
    assert (returned.reason == "ratio_failed") is not armed


@pytest.mark.parametrize(
    "continuation", (False, True), ids=("reversal", "continuation")
)
@pytest.mark.parametrize("reflected", (False, True), ids=("down", "up"))
def test_r_first_return_uses_closed_edge_and_same_close_confirmation(
    monkeypatch: pytest.MonkeyPatch, reflected: bool, continuation: bool
) -> None:
    rows = _rows()
    rows[22] = (13, 13, 13, 13)
    rows[23] = (10, 10, 10, 10)
    case = _CaseInputs(
        reflected=reflected, continuation=continuation, starts=(Pivot(11, 18, 20),)
    )
    record = _record(_run(monkeypatch, rows, _R, case))
    assert record.window is not None and record.window.first_inside_bar == 23
    returned = record.first_return
    assert returned is not None and returned.bar == 23
    assert returned.intent is not None and returned.intent.kind == "market"
    assert returned.intent.direction == ("short" if reflected else "long")
    assert returned.intent.stop_level == (92.05 if reflected else 7.95)
    assert returned.order is not None and returned.order.outcome.bar == 24


@pytest.mark.parametrize(
    ("r", "e", "g"),
    [(21, 20, 21), (22, 21, 23), (23, 23, 23)],
    ids=("before_depth", "before_confirmation", "not_after_e"),
)
def test_r_first_return_before_readiness_exhausts(
    monkeypatch: pytest.MonkeyPatch, r: int, e: int, g: int
) -> None:
    rows = _rows()
    rows[r] = _RETURN
    rows[24] = _RETURN
    case = _CaseInputs(ends=(replace(_E, extreme_index=e, confirm_index=g),))
    returned = _record(_run(monkeypatch, rows, _R, case)).first_return
    assert returned is not None
    assert (returned.bar, returned.reason, returned.intent) == (r, "early_return", None)


def test_r_failed_first_return_exhausts_even_when_later_ratio_would_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows()
    rows[23:25] = [(10, 10, 10, 10), (12, 12, 12, 12)]
    run = _run(monkeypatch, rows, _R)
    returned = _record(run).first_return
    assert returned is not None
    assert (returned.bar, returned.ratio, returned.reason) == (23, 0.75, "ratio_failed")
    assert run.sim.events == ()


def test_r_protective_stop_uses_return_atr(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows()
    rows[23] = _RETURN
    case = _CaseInputs(atr_overrides=((_BREAK, 1.25), (23, 2)))
    returned = _record(_run(monkeypatch, rows, _R, case)).first_return
    assert returned is not None and returned.level is not None
    assert returned.level.stop == 8 - 0.05 * 2


@pytest.mark.parametrize(
    "case", ("fills", "no_next_bar", "gap_invalid", "atr_unavailable")
)
def test_r_window_end_next_open_and_gap_invalid(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    rows = _rows(_END if case == "no_next_bar" else _END + 1)
    rows[_END] = _RETURN
    if case == "gap_invalid":
        rows[_END + 1] = (7.95, 8, 7, 8)
    unavailable = ((_END, nan),) if case == "atr_unavailable" else ()
    inputs = _CaseInputs(starts=(Pivot(8.25, 18, 20),), atr_overrides=unavailable)
    returned = _record(_run(monkeypatch, rows, _R, inputs)).first_return
    assert returned is not None and returned.bar == _END
    if case in ("no_next_bar", "atr_unavailable"):
        assert returned.reason == case and returned.order is None
        return
    assert returned.order is not None
    outcome = returned.order.outcome
    assert outcome.bar == _END + 1
    if case == "fills":
        assert (outcome.kind, outcome.price) == ("filled", 9.25)
    else:
        assert (outcome.kind, outcome.reason) == ("rejected", "gap_invalid")


def _atr(rows: Sequence[Bar]) -> FloatArray:
    return np.ones(len(rows))


@pytest.mark.parametrize("busy", (False, True), ids=("t1", "busy_at_row_start"))
def test_variants_t1_and_busy(busy: bool) -> None:
    rows = _rows()
    policy = _VariantPolicy()
    first = replace(_BREAK_FACT, direction="long")
    policy.add(
        (0, None), first, _OrderPlan((DamirVariantLevel(23, None, 8, None, 8, None),))
    )
    if busy:
        level = DamirVariantLevel(24, 9.2, 12.05, 9.2, 12.05, 5)
        rows[25] = (9.25, 9.5, 7.5, 9.25)
    else:
        level = DamirVariantLevel(23, None, 12.05, None, 12.05, None)
    policy.add((1, 0), _BREAK_FACT, _OrderPlan((level,)))
    policy.add(
        (1, 1), _BREAK_FACT, _OrderPlan((DamirVariantLevel(28, 9.2, 12, 9.2, 12, 5),))
    )
    rows[29] = (9.25, 9.5, 9.2, 9.25)
    result = run_policy(candles(rows), policy, _atr(rows), _config())
    expected_submissions = [(0, None), (1, 0)]
    if not busy:
        expected_submissions.append((1, 1))
    assert policy.submissions == expected_submissions
    kinds = [event.kind for event in result.setup_outcomes]
    assert kinds == (
        ["filled", "skipped_busy"] if busy else ["both_sides", "both_sides", "filled"]
    )


def test_c_t1_suppression_allows_later_distinct_congestion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows()
    rows[5:19] = [(9, 12, 6, 9)] * 14
    rows[19] = (9.25, 9.5, 9.25, 9.25)
    rows[21] = (9.25, 9.5, 8, 9.25)
    rows[22] = (9.25, 10, 9.25, 9.25)
    rows[23] = (9.1, 9.1, 9, 9.1)
    rows[28] = (9.55, 9.65, 9.3, 9.6)
    rows[29] = (9.25, 9.6, 8, 8)
    rows[33] = (9.25, 9.5, 9.2, 9.25)
    down = DamirBoxCandidate(
        7,
        "rally",
        (Pivot(12, 14, 15), Pivot(10, 15, 16), Pivot(12, 16, 17), Pivot(10, 17, 18)),
        "admitted",
    )
    up = DamirBoxCandidate(
        8,
        "drop",
        (Pivot(6, 14, 15), Pivot(8, 15, 16), Pivot(6, 16, 17), Pivot(8, 17, 18)),
        "admitted",
    )
    boxes = (DamirBox(down, 1, 10, 12, 20, "down"), DamirBox(up, 1, 6, 8, 19, "up"))
    swings = SwingSeries(
        np.zeros(len(rows), dtype=np.int8),
        np.zeros(len(rows), dtype=np.bool_),
        (Pivot(6, 16, 18), Pivot(8, 21, 23)),
        (Pivot(12, 18, 20), Pivot(10, 22, 24)),
    )
    monkeypatch.setattr(damir_box, "atr", lambda *_: _atr(rows))
    monkeypatch.setattr(damir_box, "swing_series", lambda *_: swings)
    detection = DamirBoxDetection("first_break", boxes, (down, up), 2, 2)
    monkeypatch.setattr(damir_retest, "detect_damir_boxes", lambda *_, **__: detection)
    run = damir_retest.run_damir_retest(candles(rows), hypothesis=_C, config=_config())
    down_record, up_record = run.records
    suppressed, later = down_record.congestions
    for congestion in (suppressed, up_record.congestions[-1]):
        assert congestion.order is not None and congestion.order.placement is None
        outcome = congestion.order.outcome
        assert (outcome.kind, outcome.bar) == ("both_sides", 27)
        assert [level.bar for level in congestion.levels] == [27]
    assert later.order is not None and later.order.placement is not None
    assert (later.order.placement.bar, later.levels[0].rounded_entry) == (32, 9.2)
    outcome = later.order.outcome
    assert (outcome.kind, outcome.bar, outcome.price) == ("filled", 33, 9.2)
    assert down_record.gap_end_bar == 33
    assert up_record.gap_end_bar > 27


def test_c_stop_touch_q_epsilon_and_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    quote = _Bar(27, 9.25, 9.5, 9.2, 9.22, 1, 0).card_quote(2, ask=False)
    assert quote.favorable_touch("short", 9.2 - 5e-10, 2)
    assert not quote.favorable_touch("short", 9.2 - 2e-9, 2)
    rows = _rows()
    rows[_TERMINAL] = _DOWN_TERMINAL
    (first, _) = _record(_run(monkeypatch, rows, _C)).congestions
    assert first.order is not None and first.order.outcome.kind == "cancelled"


def test_variant_control_and_order_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows()
    rows[_TERMINAL] = (9.25, 9.5, 9.249, 9.25)
    run = _run(monkeypatch, rows, _C, _CaseInputs(leg_atr=nextafter(1, inf)))
    record = _record(run)
    assert record.reason == "leg_size" and record.leg_in_free_eligible
    assert record.window is not None
    anchor = record.window.control_anchors[0]
    assert (anchor.bar, anchor.next_bar, anchor.atr, anchor.break_extreme_bar) == (
        21,
        22,
        1,
        20,
    )
    assert (record.window.raw_high_bar, record.window.raw_low_bar) == (21, 27)
    assert record.congestions[0].order is None
    eligible = _record(_run(monkeypatch, rows, _C))
    congestion = eligible.congestions[0]
    assert congestion.levels[1].entry == 9.249 - 0.05
    assert congestion.levels[1].rounded_entry == 9.19
    assert congestion.order is not None and congestion.order.placement is not None
    assert (
        congestion.order.setup_id
        == congestion.order.placement.setup_id
        == congestion.order.outcome.setup_id
    )


def test_variant_gap_view(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows()
    rows[23] = _RETURN
    rows[26] = (9.25, 13, 9.25, 12)
    run = _run(monkeypatch, rows, _R, _CaseInputs(gap_bar=25))
    record = _record(run)
    (order,) = record.orders
    assert order.exit is not None and order.exit.bar == 26
    assert order.exit.setup_id == order.setup_id
    assert order.fill_date is not None and order.fill_date.year == 2024
    assert not record.gap_span and not order.order_gap_span and order.trade_gap_span
    assert run.gap_excluded.setups == (record,)
    assert run.gap_excluded.orders == (order,)
    assert run.gap_excluded.trades == ()
    earlier = _run(
        monkeypatch, rows, _R, _CaseInputs(gap_bar=4, starts=(Pivot(12, 2, 20),))
    )
    assert _record(earlier).gap_start_bar == 2 and _record(earlier).gap_span
    assert earlier.gap_excluded.setups == ()
    assert earlier.gap_excluded.orders == ()


@pytest.mark.parametrize(("hypothesis", "submit"), ((_C, 26), (_R, 23)))
def test_variant_order_gap_includes_outage_after_submission(
    monkeypatch: pytest.MonkeyPatch, hypothesis: DamirVariantHypothesis, submit: int
) -> None:
    rows = _rows()
    if hypothesis == _C:
        rows[27] = (9.25, 9.5, 9.2, 9.25)
    else:
        rows[23] = _RETURN
    run = _run(monkeypatch, rows, hypothesis, _CaseInputs(gap_bar=submit + 1))
    (order,) = _record(run).orders
    assert order.placement is not None and order.placement.bar == submit
    assert (order.outcome.kind, order.outcome.bar) == ("filled", submit + 1)
    assert order.order_gap_span and order.trade_gap_span
    assert run.gap_excluded.orders == ()


@pytest.mark.parametrize("hypothesis", (_C, _R))
def test_variant_prefix_invariance(
    monkeypatch: pytest.MonkeyPatch, hypothesis: DamirVariantHypothesis
) -> None:
    rows = _rows(_END + 25)
    rows[29] = _RETURN
    full = _record(_run(monkeypatch, rows, hypothesis))
    for cut in range(_END + 2, len(rows)):
        assert _record(_run(monkeypatch, rows[:cut], hypothesis)) == full
