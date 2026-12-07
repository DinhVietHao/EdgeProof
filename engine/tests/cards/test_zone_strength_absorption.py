"""Independent H-001 and B touch fixtures with real R12 policy execution."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import inf, nextafter
from random import Random

import numpy as np
import pytest
from engine.cards import card_sim_config
from engine.cards import zone_strength as zs
from engine.cards._swing import Pivot
from engine.cards._zone_strength_absorption import RejectionLine, _Absorption
from engine.data import Candles
from engine.sim import CancelOrder, CardIntent, CostModel

from ._fixtures import Bar, candles
from .test_zone_strength import bid

B = "H-054B@R12"
FORM = 6
ARM = 20
END = FORM + 100
FLAT: Bar = (8, 8, 8, 8)
ZONE = (9.0, 12.0)
ZERO = card_sim_config(CostModel(0, 0, 0, 0, 0, None))


def pattern() -> list[Bar]:
    """Return three decreasing rejections with unequal p-to-q delays."""
    return [
        *([FLAT] * 7),
        (8, 9, 7, 8),
        (7, 8, 2, 7),
        (8, 10, 8, 9),
        *([FLAT] * 3),
        (8, 9, 3, 7),
        (7, 8, 7, 8),
        (8, 10, 8, 9),
        *([FLAT] * 3),
        (8, 9, 5, 7),
        (8, 10, 8, 9),
    ]


def observation(
    form: int, *, reflected: bool = False, bounds: tuple[float, float] = ZONE
) -> zs.ZoneStrengthObservation:
    """Inject formation while letting real H-001 and R12 execution run."""
    bottom, top = (-bounds[1], -bounds[0]) if reflected else bounds
    span = zs.ZoneSpan(form - 2, form - 1, form - 2, form - 1, bottom, top)
    return zs.ZoneStrengthObservation(
        4 * form + (not reflected),
        form,
        "support" if reflected else "resistance",
        zs.BaseOrigin(-8 if reflected else 8, (span,), span),
        form - 1,
        1.0,
        None,
    )


def execute(
    source: Candles,
    observations: tuple[zs.ZoneStrengthObservation, ...],
    *,
    values: dict[int, float] | None = None,
    spread: float = 0,
) -> zs.ZoneStrengthRun:
    """Run with injected ATR in raw bid units and real simulator quotes."""
    values = values or {}
    atr = np.array([values.get(row, 2.0) for row in range(len(source.ts))])
    detection = zs.ZoneStrengthDetection(source, atr, observations)
    config = replace(ZERO, costs=replace(ZERO.costs, spread=spread))
    return zs.run_zone_strength(source, detection, hypothesis=B, config=config)


def record(
    rows: Sequence[Bar], *, mirrored: bool = False, form: int = FORM
) -> zs.ZoneStrengthAbsorptionRecord:
    """Return the B record for the fixture's one injected formation."""
    (result,) = execute(
        bid(rows, mirrored), (observation(form, reflected=mirrored),)
    ).records
    assert isinstance(result, zs.ZoneStrengthAbsorptionRecord)
    return result


def _oracle_turns(rows: Sequence[Bar]) -> list[tuple[int, int, int]]:
    # Recompute each DOWN leg's minimum at its UP turn by exhaustive scan.
    state, start = 0, 0
    lows = []
    for q in range(3, len(rows)):
        _, high, low, close = rows[q]
        up = all(high > rows[i][1] for i in range(q - 3, q))
        down = all(low < rows[i][2] for i in range(q - 3, q))
        if up and down:
            change = (close > rows[q - 1][3]) - (close < rows[q - 1][3])
            next_state = change or state
        else:
            next_state = 1 if up else -1 if down else state
        if state == -1 and next_state == 1:
            p = min(range(start, q + 1), key=lambda i: rows[i][2])
            lows.append((p, q, start))
        if next_state != state:
            state, start = next_state, q
    return lows


@dataclass(frozen=True)
class _Expected:
    rejections: tuple[tuple[int, int, int, int, float], ...]
    touch: int | None
    absorbed: bool | None
    arm: int | None
    cancel: int | None


def _oracle(rows: Sequence[Bar]) -> _Expected:
    # Find successive touches with separate brute-force searches. This fixture
    # caps highs below the executable stop, so no simulator touch can preempt a cancel.
    end = min(END, len(rows) - 1)
    break_row = next((i for i in range(FORM + 1, end + 1) if rows[i][3] > 12), end + 1)
    eligible = range(FORM + 1, break_row)
    pivots = _oracle_turns(rows)
    answers: list[tuple[int, int, int, int, float]] = []
    start = FORM + 1
    for _ in range(3):
        touch = next((t for t in eligible if t >= start and rows[t][1] >= 9), None)
        if touch is None:
            return _Expected(tuple(answers), None, None, None, None)
        pivot = next(
            (
                (p, q, leg)
                for p, q, leg in pivots
                if touch <= p and touch < q < break_row
            ),
            None,
        )
        if pivot is None:
            return _Expected(tuple(answers), touch, None, None, None)
        p, q, leg = pivot
        answers.append((touch, p, q, leg, 9 - rows[p][2]))
        start = q + 1
    first, second, third = answers
    if not first[-1] > second[-1] > third[-1]:
        return _Expected(tuple(answers), None, False, None, None)
    p2, p3, arm = second[1], third[1], third[2]
    y2, y3 = rows[p2][2], rows[p3][2]
    # With no executable touch, ordinary expiry on e precedes line checks.
    cancel = next(
        (
            t
            for t in range(arm, min(end + 1, END))
            if rows[t][3] < y2 + (y3 - y2) * ((t - p2) / (p3 - p2))
        ),
        None,
    )
    return _Expected(tuple(answers), None, True, arm, cancel)


def _compare(rows: Sequence[Bar], *, mirrored: bool = False) -> None:
    expected = _oracle(rows)
    actual = record(rows, mirrored=mirrored)
    state = actual.absorption
    assert state is not None
    witnesses = tuple(
        (
            r.touch_bar,
            r.pivot.extreme_index,
            r.pivot.confirm_index,
            r.leg_start,
            r.distance,
        )
        for r in state.rejections
    )
    assert witnesses == expected.rejections
    assert all(r.history_start == r.leg_start - 3 for r in state.rejections)
    assert (state.open_touch_bar, state.absorbed, actual.arm_bar) == (
        expected.touch,
        expected.absorbed,
        expected.arm,
    )
    if expected.cancel is not None and expected.cancel == expected.arm:
        assert actual.reason == "line_broken_at_arm" and actual.placement is None
        assert state.arm_check is not None and state.arm_check.bar == expected.arm
    else:
        assert (actual.cancel.bar if actual.cancel else None) == expected.cancel


@pytest.mark.parametrize("mirrored", [False, True])
def test_oracle_and_prefixes_at_confirm_arm_and_cancel(mirrored: bool) -> None:
    rows = [*pattern(), (5, 8, 4, 5), FLAT]
    full = record(rows, mirrored=mirrored)
    for last in (7, 8, 9, 12, 14, 15, 19, ARM, ARM + 1, len(rows) - 1):
        prefix = rows[: last + 1]
        _compare(prefix, mirrored=mirrored)
        cut = record(prefix, mirrored=mirrored)
        assert full.absorption is not None and cut.absorption is not None
        assert cut.absorption.rejections == tuple(
            r for r in full.absorption.rejections if r.pivot.confirm_index <= last
        )
        if last == ARM:
            assert cut.reason == "no_next_bar" and cut.end_bar is None
            assert (
                cut.intent == full.intent
                and cut.absorption.arm_check == full.absorption.arm_check
            )
        elif last > ARM:
            assert cut.cancel == full.cancel
            assert cut.events == full.events
    assert full.cancel == CancelOrder(ARM + 1, 0)
    assert full.end_bar == ARM + 1


def test_brute_force_oracle_with_seeded_irregular_series() -> None:
    rng = Random(54)
    for _ in range(64):
        rows = pattern()[: FORM + 1]
        for _ in range(34):
            low = rng.randint(1, 10)
            high = rng.randint(low, 12)
            rows.append((rng.randint(low, high), high, low, rng.randint(low, high)))
        _compare(rows)


def _around(price: float) -> tuple[float, ...]:
    return (
        price - 0.01,
        nextafter(price, -inf),
        price,
        nextafter(price, inf),
        price + 0.01,
    )


@pytest.mark.parametrize("high", _around(9))
def test_touch_raw_high_threshold(high: float) -> None:
    rows = pattern()[: FORM + 1] + [(8, high, 7, 8)]
    state = record(rows).absorption
    assert state is not None and state.open_touch_bar == (7 if high >= 9 else None)


@pytest.mark.parametrize("close", _around(12))
def test_raw_break_precedes_third_confirmation(close: float) -> None:
    rows = pattern()
    rows[ARM] = (8, max(close, 12), 8, close)
    result = record(rows)
    state = result.absorption
    assert state is not None
    if close > 12:
        assert result.reason == "broken_before_arm" and result.end_bar == ARM
        assert result.arm_bar is None and len(state.rejections) == 2
    else:
        assert result.arm_bar == ARM and len(state.rejections) == 3


@pytest.mark.parametrize("p", [13, 19])
@pytest.mark.parametrize("price", _around(5))
def test_strict_rejection_order_on_actual_binary64_differences(
    p: int, price: float
) -> None:
    rows = pattern()
    if p == 13:
        rows[8] = (7, 8, 5, 7)
        rows[13] = (8, 9, price, 7)
        rows[19] = (8, 9, 6, 7)
    else:
        rows[13] = (8, 9, 5, 7)
        rows[19] = (8, 9, price, 7)
    _compare(rows)
    result = record(rows)
    r1, r2, r3 = (9 - rows[index][2] for index in (8, 13, 19))
    left, right = (r1, r2) if p == 13 else (r2, r3)
    assert ((left > right) - (left < right)) == ((price > 5) - (price < 5))
    assert result.absorption is not None and result.absorption.absorbed == (
        r1 > r2 > r3
    )


def test_first_three_rule_keeps_failed_zone_live_without_sliding() -> None:
    rows = pattern()
    rows[8] = (7, 8, 3, 7)
    rows += [FLAT] * 3 + [(8, 9, 6, 7), (8, 10, 8, 9), (13, 13, 13, 13)]
    source = candles(rows)
    formed = observation(FORM)
    blocked = observation(24)
    at_break = observation(26)
    first, second, third = execute(source, (formed, blocked, at_break)).records
    assert isinstance(first, zs.ZoneStrengthAbsorptionRecord)
    assert first.reason == "failed_absorption" and first.decision_bar == ARM
    assert first.end_bar == 26 and first.end_reason == "broken_before_arm"
    assert first.arm_bar is None and first.absorption is not None
    assert len(first.absorption.rejections) == 3
    assert second.reason == "live_overlap" and second.blocking_ids == (formed.setup_id,)
    assert third.form_bar == 26


def test_pivot_from_before_touch_is_ignored() -> None:
    rows = [
        *pattern()[:FORM],
        (8, 9, 8, 8),
        (7, 8, 2, 7),
        (8, 9, 7, 8),
        (8, 10, 8, 9),
        *pattern()[10:],
    ]
    _compare(rows)
    state = record(rows).absorption
    assert state is not None
    first, second = state.rejections
    assert (first.touch_bar, first.pivot.extreme_index, first.pivot.confirm_index) == (
        8,
        13,
        15,
    )
    assert second.touch_bar == 19 and state.absorbed is None


def test_same_row_pivot_cannot_finish_new_touch_and_rejections_can_be_signed() -> None:
    state = _Absorption(True, 9, 12)
    state.observe(7, 9, (Pivot(8, 7, 7), 6))
    assert state.touch_bar == 7 and state.rejections == []
    state.observe(8, 10, (Pivot(8, 7, 8), 7))
    state.observe(9, 10, None)
    state.observe(10, 11, (Pivot(9, 9, 10), 9))
    state.observe(11, 11, None)
    state.observe(12, 11, (Pivot(9.5, 11, 12), 11))
    assert state.absorbed and state.arm_bar == 12
    assert [r.distance for r in state.rejections] == [1, 0, -0.5]


@pytest.mark.parametrize("bar", [ARM, ARM + 1])
@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("offset_index", range(5))
def test_line_uses_extreme_rows_and_strict_raw_close(
    bar: int, mirrored: bool, offset_index: int
) -> None:
    rows = [*pattern(), FLAT, FLAT]
    line = 3 + (5 - 3) * ((bar - 13) / (19 - 13))
    close = _around(line)[offset_index]
    rows[bar] = (8, 10, close, close)
    result = record(rows, mirrored=mirrored)
    assert result.absorption is not None and result.absorption.arm_check is not None
    if close >= line:
        assert result.placement is not None and result.cancel is None
    elif bar == ARM:
        assert result.reason == "line_broken_at_arm" and result.cancel is None
    else:
        assert result.cancel == CancelOrder(bar, 0)
        assert result.absorption.cancel_check is not None
        assert result.absorption.cancel_check.price == (-line if mirrored else line)


def test_equal_or_nonfinite_line_anchors_are_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert RejectionLine(Pivot(3, 13, 15), Pivot(5, 13, 20)).at(20) is None
    assert RejectionLine(Pivot(-1e308, 13, 15), Pivot(1e308, 19, 20)).at(20) is None
    # Identical extreme rows cannot pass real sequential touches. Inject invalid
    # geometry at the line boundary to test its no-placement record.
    monkeypatch.setattr(RejectionLine, "at", lambda self, bar: None)
    result = record([*pattern(), FLAT])
    assert result.reason == "invalid_rejection_line" and result.end_bar == ARM
    assert result.placement is None and result.cancel is None


def test_nonfinite_live_line_names_row_and_zone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    at = RejectionLine.at
    monkeypatch.setattr(
        RejectionLine, "at", lambda line, bar: at(line, bar) if bar == ARM else None
    )
    with pytest.raises(ValueError, match=rf"row {ARM + 1} for zone {4 * FORM + 1}"):
        record([*pattern(), FLAT])


@pytest.mark.parametrize("shift", [END - ARM - 1, END - ARM])
def test_life_stays_anchored_at_formation_through_last_executable_row(
    shift: int,
) -> None:
    rows = [*([FLAT] * shift), *pattern(), (13, 13, 10, 12), (13, 13, 10, 12)]
    result = record(rows)
    assert result.arm_bar == ARM + shift
    if result.arm_bar == END:
        assert result.reason == "no_remaining_life" and result.end_bar == END
        assert result.intent is None
    else:
        assert result.intent is not None and result.intent.pending_bars == 1
        assert result.outcome is not None
        assert (result.outcome.kind, result.outcome.bar, result.outcome.price) == (
            "filled",
            END,
            13,
        )


def test_ordinary_expiry_precedes_last_row_cancel() -> None:
    shift = END - ARM - 1
    rows = [*([FLAT] * shift), *pattern(), (5, 8, 4, 5), (13, 13, 10, 12)]
    result = record(rows)
    assert result.outcome is not None and result.outcome.kind == "expired"
    assert result.outcome.reason is None and result.end_bar == END
    assert result.cancel is None


def test_unarmed_and_resting_horizon_labels_preserve_nominal_life() -> None:
    waiting = record(pattern()[:ARM])
    assert (waiting.reason, waiting.end_bar) == ("awaiting_at_horizon", None)
    expired = record([FLAT] * (END + 1))
    assert (expired.reason, expired.end_bar) == ("expired_before_three_rejections", END)
    resting = record([*pattern(), FLAT])
    assert resting.outcome is not None and resting.outcome.reason == "end_of_data"
    assert resting.end_bar is None


@pytest.mark.parametrize("atr", _around(2))
@pytest.mark.parametrize("mirrored", [False, True])
def test_stop_buffer_uses_exact_arm_atr_on_both_levels(
    atr: float, mirrored: bool
) -> None:
    rows = [*pattern(), FLAT]
    case = observation(FORM, reflected=mirrored)
    (result,) = execute(
        bid(rows, mirrored), (case,), values={FORM: 30, ARM: atr}
    ).records
    sign = -1 if mirrored else 1
    assert result.intent == CardIntent(
        ARM,
        "short" if mirrored else "long",
        "stop",
        sign * (12 + 0.05 * atr),
        sign * (9 - 0.05 * atr),
        0.01,
        target_multiple=2,
        pending_bars=END - ARM,
    )


@pytest.mark.parametrize("mirrored", [False, True])
def test_executable_stop_quote_and_gap_beat_same_row_line_break(mirrored: bool) -> None:
    # Long ask starts through the stop while short bid needs the raw low at the
    # trigger. Each gap opens above the oriented trigger and breaches the line
    # by the close on the same candle. The fill takes precedence.
    rows = [*pattern(), (13, 13, 4, 5)]
    result = execute(
        bid(rows, mirrored), (observation(FORM, reflected=mirrored),), spread=0.30
    )
    (entry,) = result.records
    assert isinstance(entry, zs.ZoneStrengthAbsorptionRecord) and entry.cancel is None
    assert entry.outcome is not None and entry.outcome.kind == "filled"
    assert (entry.outcome.bar, entry.outcome.price) == (
        ARM + 1,
        -13 if mirrored else 13.30,
    )


def test_real_detection_and_wilder_atr_reach_b_stop() -> None:
    rows = [FLAT] * 17 + [(9, 12, 9, 9)] + [FLAT] * 5 + pattern()[FORM + 1 :] + [FLAT]
    source = candles(rows)
    detection = zs.detect_zone_strength(source)
    run = zs.run_zone_strength(source, detection, hypothesis=B, config=ZERO)
    entry = next(
        r
        for r in run.records
        if r.form_bar == 22 and isinstance(r.observation.origin, zs.VOrigin)
    )
    assert entry.arm_bar == 36 and entry.intent is not None
    assert entry.intent.entry_level == 12 + 0.05 * detection.atr_values[36]
