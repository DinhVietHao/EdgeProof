"""Exercise the mirrored D and E rules through the public card run."""

from collections.abc import Sequence
from dataclasses import replace
from math import inf, nan

import numpy as np
import pytest
from engine.cards import quasimodo as qm
from engine.cards._swing import Pivot
from engine.cards._types import FloatArray
from engine.sim import Direction

from ._fixtures import SIDES, Bar
from .test_engulfing import bid_candles, neighbors
from .test_quasimodo import QUIET, ROWS, PivotRows, injected_detection
from .test_quasimodo_run import _schedule

D, E = "H-045D@R12", "H-045E@R12"
VARIANTS = (D, E)
_PAD = 60
_J, _K = _PAD + 5, _PAD + 10
_C2, _F, _B = _PAD + 7, _PAD + 8, _PAD + 9
_P, _D_ARM, _E_ARM = _PAD + 11, _PAD + 12, _PAD + 13
_END, _LOOKBACK = _B + 50, _J - 50
_ENTRY = ROWS[6][2]
_PIVOTS: tuple[PivotRows, ...] = (
    ("short", _LOOKBACK, _LOOKBACK + 1),
    ("long", _PAD - 2, _PAD - 1),
    ("short", _PAD + 1, _PAD + 2),
    ("long", _PAD + 3, _PAD + 4),
    ("short", _J, _K),
    ("long", _B, _P),
    ("short", _P, _D_ARM),
)
_SECOND_FAKEOUT: tuple[PivotRows, ...] = (
    ("long", _D_ARM, _E_ARM),
    ("short", _E_ARM, _E_ARM + 1),
)
_TOUCH: Bar = (101, 102.25, 99.5, 101)


def _sign(side: Direction) -> int:
    return 1 if side == "short" else -1


def _bullish(close: float) -> Bar:
    return 98.25, close, 98.25, close


def _rows() -> list[Bar]:
    rows = [QUIET] * _PAD + list(ROWS) + [QUIET] * (_END + 2 - _PAD - len(ROWS))
    rows[_LOOKBACK] = ROWS[1]
    rows[_E_ARM] = _bullish(100.5)
    return rows


def _atr(rows: Sequence[Bar]) -> FloatArray:
    values = np.ones(len(rows))
    values[_K] = 2.0
    return values


def _prepare(
    patch: pytest.MonkeyPatch,
    rows: Sequence[Bar],
    side: Direction,
    values: FloatArray | None = None,
    pivots: Sequence[PivotRows] = _PIVOTS,
) -> qm.QuasimodoDetection:
    _, detection = injected_detection(
        patch,
        rows,
        side,
        pivots=pivots,
        atr_values=_atr(rows) if values is None else values,
    )
    return replace(
        detection, patterns=tuple(p for p in detection.patterns if p.card_id == _K)
    )


def _run(detection: qm.QuasimodoDetection, hypothesis: str) -> qm.QuasimodoRun:
    return qm.run_quasimodo(detection.candles, detection, hypothesis=hypothesis)


def _d(detection: qm.QuasimodoDetection) -> qm.QuasimodoPriorHighRecord:
    (record,) = _run(detection, D).records
    assert isinstance(record, qm.QuasimodoPriorHighRecord)
    return record


def _e(detection: qm.QuasimodoDetection) -> qm.QuasimodoFakeoutBreakRecord:
    (record,) = _run(detection, E).records
    assert isinstance(record, qm.QuasimodoFakeoutBreakRecord)
    return record


@pytest.mark.parametrize("side", SIDES)
def test_variants_run_with_production_wilder_and_h001(side: Direction) -> None:
    pad: Bar = (102, 102.125, 101.75, 102)
    rows = [pad] * 26 + [(102, 103, 101.8, 102.8), (101, 102, 100, 101)] + [pad] * 32
    rows += [
        (102, 103, 101.8, 102.8),
        (101, 102, 100, 101),
        (102, 103.5, 100.75, 102.5),
        (108, 110, 102, 109),
        (102.75, 103, 102.5, 102.625),
        (103, 103.2, 101.5, 101.625),
        (102.3, 102.3, 100.5, 100.5),
        (101, 101, 98.75, 99),
        (99, 99.5, 98.25, 98.7),
        (99, 99.5, 98.4, 99.2),
        (99, 99.75, 98.5, 99.2),
        (99, 100.02, 98.5, 99.8),
        (99, 99.75, 97.75, 98),
        (98.0, 100.5, 98.0, 100.5),
        (101, 103, 99.5, 101),
        (99, 99.5, 97, 99),
    ]
    detection = qm.detect_quasimodo(bid_candles(rows, side))
    assert np.isnan(detection.atr_values[13]) and detection.atr_values[14] > 0
    detection = replace(
        detection, patterns=tuple(p for p in detection.patterns if p.card_id == 66)
    )
    d, e = _d(detection), _e(detection)
    assert d.evidence.atr_bar == d.pattern.card_id == 66
    assert d.evidence.atr_value == detection.atr_values[66]
    assert d.evidence.matches is not None
    assert [pivot.extreme_index for pivot in d.evidence.matches] == [26, 60]
    assert d.evidence.gap_start_bar == 13 and d.pattern.earliest_bar == 60
    trigger = e.evidence.trigger
    assert trigger is not None and trigger.anchor is not None
    assert (trigger.anchor.pivot.extreme_index, trigger.anchor.pivot.confirm_index) == (
        71,
        72,
    )
    assert (trigger.bar, trigger.atr_value, trigger.close) == (
        73,
        detection.atr_values[73],
        _sign(side) * 100.5,
    )
    for record, a in ((d, 72), (e, 73)):
        assert record.arm_bar == a and record.intent is not None
        assert record.intent.entry_level == _sign(side) * 102.5
        assert record.intent.stop_level == _sign(side) * (
            110 + 0.05 * detection.atr_values[a]
        )
        assert record.intent.target_price == _sign(side) * 97.75
        assert record.intent.pending_bars == 67 + 50 - a
        assert [(event.kind, event.bar) for event in record.events] == [
            ("placed", a),
            ("filled", 74),
            ("closed", 75),
        ]
        assert record.terminal is record.events[1]
    assert e.evidence.use_up is e.terminal


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("price", (*neighbors(101.5), *neighbors(102.5)))
def test_d_closed_band_uses_head_confirmation_atr(
    monkeypatch: pytest.MonkeyPatch, side: Direction, price: float
) -> None:
    rows = _rows()
    rows[_LOOKBACK] = (101, price, 100.5, 101)
    values = _atr(rows)
    values[_J], values[_LOOKBACK] = 4.0, 0.5
    record = _d(_prepare(monkeypatch, rows, side, values))
    ok = 101.5 <= price <= 102.5
    assert record.eligible is ok
    assert record.reason == (None if ok else "insufficient_prior_highs")
    evidence = record.evidence
    assert (evidence.window_start, evidence.window_end, evidence.gap_start_bar) == (
        _LOOKBACK,
        _J - 1,
        _LOOKBACK,
    )
    assert evidence.full_window and (evidence.atr_bar, evidence.atr_value) == (_K, 2.0)
    assert [pivot.extreme_index for pivot in evidence.candidates] == [
        _LOOKBACK,
        _PAD + 1,
    ]
    assert evidence.matches is not None
    assert len(evidence.matches) == (2 if ok else 1)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "p", [_LOOKBACK - 1, _LOOKBACK, _LOOKBACK + 1, _J - 1, _J, _J + 1]
)
@pytest.mark.parametrize("confirm_offset", [-1, 0, 1])
def test_d_filters_extreme_rows_and_confirmation_independently(
    monkeypatch: pytest.MonkeyPatch, side: Direction, p: int, confirm_offset: int
) -> None:
    detection = _prepare(monkeypatch, _rows(), side)
    # The actual H-001 stream is exercised above. Directed witnesses can
    # share the head's confirmation to isolate the window predicates.
    candidate = Pivot(_sign(side) * 102, p, _K + confirm_offset)
    pivots = tuple(
        item for item in detection.pivots if item[1].extreme_index != _LOOKBACK
    )
    detection = replace(
        detection,
        pivots=tuple(
            sorted((*pivots, (side, candidate)), key=lambda item: item[1].confirm_index)
        ),
    )
    record = _d(detection)
    ok = _LOOKBACK <= p < _J and confirm_offset <= 0
    assert record.eligible is ok and (candidate in record.evidence.candidates) is ok


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("j", [49, 50, 51])
def test_d_requires_full_history_even_with_two_pivots(
    monkeypatch: pytest.MonkeyPatch, side: Direction, j: int
) -> None:
    detection = _prepare(monkeypatch, _rows(), side)
    (pattern,) = detection.patterns
    shoulder = replace(pattern.shoulder, extreme_index=40, confirm_index=41)
    head = replace(pattern.head, extreme_index=j)
    detection = replace(
        detection,
        patterns=(replace(pattern, shoulder=shoulder, head=head),),
        pivots=((side, Pivot(shoulder.price, 15, 16)), (side, shoulder), (side, head)),
    )
    record = _d(detection)
    assert record.eligible is (j >= 50)
    assert record.evidence.full_window is (j >= 50)
    assert record.evidence.gap_start_bar == (j - 50 if j >= 50 else 40)
    assert record.reason == ("insufficient_prior_high_history" if j == 49 else None)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "case", ["shoulder_outside", "wrong_kind", "duplicate", "unknown_at_k"]
)
def test_d_qualifying_events_and_required_atr(
    monkeypatch: pytest.MonkeyPatch, side: Direction, case: str
) -> None:
    rows = _rows()
    values = _atr(rows)
    if case == "unknown_at_k":
        values[_K] = nan
    detection = _prepare(monkeypatch, rows, side, values)
    (pattern,) = detection.patterns
    prior, shoulder = detection.pivots[0], (side, pattern.shoulder)
    other: Direction = "long" if side == "short" else "short"
    match case:
        case "shoulder_outside":
            outside = replace(pattern.shoulder, extreme_index=_LOOKBACK - 1)
            detection = replace(
                detection, patterns=(replace(pattern, shoulder=outside),)
            )
            pivots = ((side, outside), prior)
        case "wrong_kind":
            pivots = ((other, prior[1]), shoulder)
        case "duplicate":
            pivots = (shoulder, shoulder)
        case _:
            pivots = (prior, shoulder)
    record = _d(replace(detection, pivots=pivots))
    assert record.decision_bar == _K and record.intent is None
    assert record.evidence.atr_value is None and record.evidence.matches is None
    assert len(record.evidence.candidates) == (2 if case == "unknown_at_k" else 1)
    assert record.reason == (
        "atr_unavailable_prior_highs"
        if case == "unknown_at_k"
        else "insufficient_prior_highs"
    )


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "case",
    [
        "unclean_break",
        "atr_unavailable_clean_break",
        "missing_ftr",
        "atr_unavailable_ftr",
    ],
)
def test_d_keeps_primary_completion_gates_and_e_skips_them(
    monkeypatch: pytest.MonkeyPatch, side: Direction, case: str
) -> None:
    rows = _rows()
    values = _atr(rows)
    if case == "unclean_break":
        rows[_B] = (101.5, 101.5, 99.95, 100)
    elif case == "atr_unavailable_clean_break":
        values[_B] = nan
    elif case == "missing_ftr":
        rows[_C2 - 1] = (101.9, 102.25, _ENTRY, 102.125)
    else:
        values[_C2 - 1] = nan
    detection = _prepare(monkeypatch, rows, side, values)
    record = _d(detection)
    assert (record.reason, record.decision_bar) == (case, _K)
    assert _e(detection).eligible


@pytest.mark.parametrize("side", SIDES)
def test_d_first_unknown_fakeout_vetoes_before_a_later_known_one(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = _rows()
    rows[_E_ARM] = ROWS[11]
    values = _atr(rows)
    values[_P] = nan
    record = _d(_prepare(monkeypatch, rows, side, values, (*_PIVOTS, *_SECOND_FAKEOUT)))
    assert (record.reason, record.decision_bar, record.arm_bar) == (
        "atr_unavailable_fakeout",
        _D_ARM,
        _D_ARM,
    )
    assert (
        record.pattern.fakeout is not None and not record.pattern.fakeout.atr_available
    )
    assert (
        record.fakeouts_at_arm
        == record.fakeouts_before_touch
        == (record.pattern.fakeout,)
    )
    assert record.events == ()


@pytest.mark.parametrize("side", SIDES)
def test_d_known_ftr_wins_over_an_earlier_unknown(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    first = _J + 1
    wick: Bar = (101, 102, 100.25, 101)
    rows = _rows()
    rows[first:first] = [wick, wick]
    pivots = tuple(
        (kind, p + 2 * (p >= first), confirm + 2 * (confirm >= first))
        for kind, p, confirm in _PIVOTS
    )
    values = np.ones(len(rows))
    values[first], values[_K + 2] = nan, 2.0
    _, detection = injected_detection(
        monkeypatch, rows, side, pivots=pivots, atr_values=values
    )
    detection = replace(
        detection, patterns=tuple(p for p in detection.patterns if p.card_id == _K + 2)
    )
    record = _d(detection)
    assert record.eligible and record.pattern.completion is not None
    assert (
        record.pattern.completion.ftr_bar,
        record.pattern.completion.ftr_missing_atr_bar,
    ) == (first + 1, None)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("close", neighbors(100.1))
def test_e_strict_close_break_uses_unrounded_pivot_high(
    monkeypatch: pytest.MonkeyPatch, side: Direction, close: float
) -> None:
    rows = _rows()
    rows[_E_ARM] = _bullish(close)
    rows[_E_ARM + 1] = _bullish(100.5)
    record = _e(_prepare(monkeypatch, rows, side))
    assert record.eligible and record.evidence.trigger is not None
    assert record.evidence.trigger.bar == (_E_ARM if close > 100.1 else _E_ARM + 1)
    assert sum(event.kind == "placed" for event in record.events) == 1


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("value", neighbors(94.25))
def test_e_bullish_body_threshold(
    monkeypatch: pytest.MonkeyPatch, side: Direction, value: float
) -> None:
    rows = _rows()
    rows[_E_ARM] = (value, 101.25, 91.25, 101.25)
    rows[_E_ARM + 1] = _bullish(100.5)
    record = _e(_prepare(monkeypatch, rows, side))
    assert record.arm_bar == (_E_ARM if value <= 94.25 else _E_ARM + 1)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("atr", neighbors(2.0))
def test_e_range_compares_against_atr_at_trigger(
    monkeypatch: pytest.MonkeyPatch, side: Direction, atr: float
) -> None:
    rows = _rows()
    rows[_E_ARM] = (98.5, 100.5, 98.5, 100.5)
    rows[_E_ARM + 1] = _bullish(100.5)
    values = _atr(rows)
    values[_E_ARM] = atr
    record = _e(_prepare(monkeypatch, rows, side, values))
    assert record.evidence.trigger is not None
    assert record.arm_bar == (_E_ARM if atr <= 2.0 else _E_ARM + 1)
    assert record.evidence.trigger.atr_value == (atr if atr <= 2.0 else 1.0)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("older_crosses", [False, True])
def test_e_same_close_fakeout_is_in_history_but_cannot_anchor(
    monkeypatch: pytest.MonkeyPatch, side: Direction, older_crosses: bool
) -> None:
    rows = _rows()
    old_high, new_high = (99.9, 100.1) if older_crosses else (100.1, 99.9)
    rows[_P] = (99.75, old_high, 99.5, 99.75)
    rows[_E_ARM] = (99.75, new_high, 99.5, 99.75)
    rows[_E_ARM + 1] = rows[_E_ARM + 2] = _bullish(100.0)
    record = _e(_prepare(monkeypatch, rows, side, pivots=(*_PIVOTS, *_SECOND_FAKEOUT)))
    trigger = record.evidence.trigger
    assert trigger is not None and trigger.anchor is not None
    assert trigger.bar == _E_ARM + (1 if older_crosses else 2)
    assert trigger.anchor.pivot.extreme_index == (_P if older_crosses else _E_ARM)
    assert [f.pivot.confirm_index for f in record.fakeouts_at_arm] == [
        _D_ARM,
        _E_ARM + 1,
    ]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("highs", [(100.1, 99.9), (99.9, 100.1), (100.04, 100.05)])
def test_e_newer_unknown_anchor_vetoes_any_potential_first_break(
    monkeypatch: pytest.MonkeyPatch, side: Direction, highs: tuple[float, float]
) -> None:
    rows = _rows()
    rows[_P] = (99.75, highs[0], 99.5, 99.75)
    rows[_E_ARM] = (99.75, highs[1], 99.5, 99.75)
    t = _E_ARM + 2
    rows[t], rows[t + 1] = _bullish(100.06), _bullish(100.5)
    values = _atr(rows)
    values[_E_ARM] = nan
    record = _e(_prepare(monkeypatch, rows, side, values, (*_PIVOTS, *_SECOND_FAKEOUT)))
    assert (record.reason, record.decision_bar, record.events) == (
        "atr_unavailable_anchor",
        t,
        (),
    )
    trigger = record.evidence.trigger
    assert (
        trigger is not None
        and trigger.anchor is None
        and trigger.latest_known is not None
    )
    assert trigger.latest_known.pivot.extreme_index == _P
    assert [f.pivot.extreme_index for f in trigger.unknown_anchors] == [_E_ARM]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("only_unknown", [False, True])
def test_e_waits_when_no_possible_anchor_breaks_and_new_known_supersedes_unknowns(
    monkeypatch: pytest.MonkeyPatch, side: Direction, only_unknown: bool
) -> None:
    rows = _rows()
    t = _E_ARM + 2
    rows[_E_ARM] = (99.75, 100.2, 99.5, 99.75)
    rows[t] = _bullish(100.0)
    rows[t + 2] = (99.75, 100.04, 99.5, 99.75)
    rows[t + 4] = _bullish(100.5)
    values = _atr(rows)
    values[_E_ARM] = values[t] = nan
    if only_unknown:
        values[_P] = nan
    pivots = (*_PIVOTS, *_SECOND_FAKEOUT, ("long", t, t + 1), ("short", t + 2, t + 3))
    waiting = _e(_prepare(monkeypatch, rows[: t + 1], side, values[: t + 1], pivots))
    assert (waiting.reason, waiting.decision_bar, waiting.evidence.trigger) == (
        "awaiting_trigger",
        None,
        None,
    )
    record = _e(_prepare(monkeypatch, rows, side, values, pivots))
    trigger = record.evidence.trigger
    assert record.eligible and trigger is not None and trigger.anchor is not None
    assert (
        trigger.bar,
        trigger.anchor.pivot.extreme_index,
        trigger.unknown_anchors,
    ) == (t + 4, t + 2, ())
    assert any(not f.atr_available for f in record.fakeouts_at_arm)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "bar",
    [
        _bullish(100.5),
        _bullish(100.1),
        (100.4, 100.6, 99, 100.5),
        (100.5, 100.5, 98.5, 100.5),
        (100.5, 100.5, 98.5, 98.5),
    ],
)
def test_e_missing_trigger_atr_vetoes_only_a_decisive_row_and_never_retries(
    monkeypatch: pytest.MonkeyPatch, side: Direction, bar: Bar
) -> None:
    rows = _rows()
    rows[_E_ARM], rows[_E_ARM + 1] = bar, _bullish(100.5)
    values = _atr(rows)
    values[_E_ARM] = nan
    record = _e(_prepare(monkeypatch, rows, side, values))
    decisive = bar == _bullish(100.5)
    assert record.arm_bar == (_E_ARM if decisive else _E_ARM + 1)
    assert record.reason == ("atr_unavailable_trigger" if decisive else None)
    assert record.eligible is not decisive


def _arm(hypothesis: str) -> int:
    return _D_ARM if hypothesis == D else _E_ARM


def _variant(
    detection: qm.QuasimodoDetection, hypothesis: str
) -> qm.QuasimodoPriorHighRecord | qm.QuasimodoFakeoutBreakRecord:
    return _d(detection) if hypothesis == D else _e(detection)


def _zone(detection: qm.QuasimodoDetection, entry: float) -> qm.QuasimodoDetection:
    # Give the run a directed zone for arm and quote boundaries that a
    # strong MPL cannot normally separate from the earlier freshness gate.
    (pattern,) = detection.patterns
    cluster = pattern.cluster
    assert cluster is not None
    bottom, top = (
        (entry, entry + 0.25) if pattern.side == "short" else (-entry - 0.25, -entry)
    )
    pair = replace(cluster.pair, bottom=bottom, top=top)
    return replace(
        detection,
        patterns=(
            replace(
                pattern, cluster=replace(cluster, pair=pair), freshness_break_bar=None
            ),
        ),
    )


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("hypothesis", VARIANTS)
@pytest.mark.parametrize("high", neighbors(_ENTRY))
def test_variant_raw_freshness_is_strict_through_arm(
    monkeypatch: pytest.MonkeyPatch, side: Direction, hypothesis: str, high: float
) -> None:
    rows = _rows()
    a = _arm(hypothesis)
    rows[a] = (98.0, high, 98.0, 101.5)
    rows[a + 1] = _bullish(100.5)
    record = _variant(_prepare(monkeypatch, rows, side), hypothesis)
    assert record.arm_bar == a and record.eligible is (high < _ENTRY)
    assert record.reason == ("stale_zone" if high >= _ENTRY else None)
    if isinstance(record, qm.QuasimodoFakeoutBreakRecord):
        assert record.evidence.trigger is not None and record.evidence.trigger.bar == a
        assert record.evidence.freshness_veto_bar == (a if high >= _ENTRY else None)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("hypothesis", VARIANTS)
@pytest.mark.parametrize("high", neighbors(110.0))
def test_variant_follow_row_is_outside_freshness_and_structure_is_strict(
    monkeypatch: pytest.MonkeyPatch, side: Direction, hypothesis: str, high: float
) -> None:
    rows = _rows()
    rows[_F] = (109.8, high, 100.2, 100.2)
    record = _variant(_prepare(monkeypatch, rows, side), hypothesis)
    assert record.eligible is (high <= 110.0)
    if high > 110.0:
        assert (record.reason, record.decision_bar, record.arm_bar) == (
            "structure_broken",
            _K,
            None,
        )


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("hypothesis", VARIANTS)
@pytest.mark.parametrize("close", neighbors(110.0))
def test_variant_arm_excludes_structure_on_arm_and_checks_strict_close(
    monkeypatch: pytest.MonkeyPatch, side: Direction, hypothesis: str, close: float
) -> None:
    rows = _rows()
    a = _arm(hypothesis)
    rows[a] = _bullish(close)
    record = _variant(_zone(_prepare(monkeypatch, rows, side), 110.02), hypothesis)
    assert record.arm_bar == a and record.eligible is (close <= 110.0)
    assert record.reason == ("close_cancel" if close > 110.0 else None)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("hypothesis", VARIANTS)
@pytest.mark.parametrize("close", neighbors(110.0))
def test_variant_resting_cancel_is_strict_with_no_executable_touch(
    monkeypatch: pytest.MonkeyPatch, side: Direction, hypothesis: str, close: float
) -> None:
    rows = _rows()
    a = _arm(hypothesis)
    rows[a] = (78.25, 100.5, 78.25, 100.5)
    rows[a + 1] = (109.5, close, 109.5, close)
    rows[a + 2] = (110.5, 111, 109.5, 110.5)
    values = _atr(rows)
    values[a] = 20.0
    record = _variant(
        _zone(_prepare(monkeypatch, rows, side, values), 110.5), hypothesis
    )
    assert record.eligible and record.terminal is not None
    expected = ("cancelled", a + 1) if close > 110.0 else ("filled", a + 2)
    assert (record.terminal.kind, record.terminal.bar) == expected
    assert record.terminal is record.events[1]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("hypothesis", VARIANTS)
@pytest.mark.parametrize("kind", ["touch", "expiry"])
def test_variant_existing_touch_or_expiry_precedes_close_cancel(
    monkeypatch: pytest.MonkeyPatch, side: Direction, hypothesis: str, kind: str
) -> None:
    rows = _rows()
    a = _arm(hypothesis)
    if kind == "touch":
        rows[a + 2] = (108, 110.5, 108, 110.5)
        detection = _prepare(monkeypatch, rows, side)
        expected = ("filled", a + 2)
    else:
        rows[a] = (78.25, 100.5, 78.25, 100.5)
        rows[_END] = (109.5, 110.1, 109.5, 110.1)
        values = _atr(rows)
        values[a] = 20.0
        detection = _zone(_prepare(monkeypatch, rows, side, values), 110.5)
        expected = ("expired", _END)
    record = _variant(detection, hypothesis)
    assert record.terminal is not None
    assert (record.terminal.kind, record.terminal.bar) == expected


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("hypothesis", VARIANTS)
@pytest.mark.parametrize(
    ("arm_offset", "touch_offset"), [(-1, 0), (-1, 1), (0, 1), (1, 2)]
)
def test_variant_life_uses_observed_rows_and_wins_at_arm_equality(
    monkeypatch: pytest.MonkeyPatch,
    side: Direction,
    hypothesis: str,
    arm_offset: int,
    touch_offset: int,
) -> None:
    rows = [*_rows(), QUIET]
    a, touch = _END + arm_offset, _END + touch_offset
    rows[_E_ARM] = QUIET
    pivots = _PIVOTS
    if hypothesis == D:
        pivots = (*_PIVOTS[:-1], ("short", _P, a))
    else:
        rows[a] = _bullish(100.5)
    rows[touch] = _TOUCH
    detection = _prepare(monkeypatch, rows, side, pivots=pivots)
    timestamps = detection.candles.ts.copy()
    timestamps[_END:] += np.timedelta64(5, "D")
    detection = replace(detection, candles=replace(detection.candles, ts=timestamps))
    record = _variant(detection, hypothesis)
    assert record.end_bar == _END
    assert record.arm_bar == (a if a <= _END else None)
    if a < _END:
        assert record.intent is not None and record.intent.pending_bars == 1
        assert record.terminal is not None and record.terminal.bar == _END
        assert record.terminal.kind == ("filled" if touch == _END else "expired")
    else:
        assert (record.reason, record.events) == ("expired_before_arm", ())


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("hypothesis", VARIANTS)
def test_variant_needs_next_row_and_keeps_horizon_cleanup_distinct(
    monkeypatch: pytest.MonkeyPatch, side: Direction, hypothesis: str
) -> None:
    a = _arm(hypothesis)
    last = _variant(_prepare(monkeypatch, _rows()[: a + 1], side), hypothesis)
    assert (last.reason, last.arm_bar, last.events) == ("no_next_bar", a, ())
    with_next = _variant(_prepare(monkeypatch, _rows()[: a + 2], side), hypothesis)
    assert with_next.eligible and with_next.end_bar is None
    assert with_next.terminal is not None and with_next.terminal.reason == "end_of_data"


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("hypothesis", VARIANTS)
@pytest.mark.parametrize("edge", ["target", "stop"])
@pytest.mark.parametrize("case", range(5))
def test_variant_uses_strict_raw_geometry_before_submission(
    monkeypatch: pytest.MonkeyPatch,
    side: Direction,
    hypothesis: str,
    edge: str,
    case: int,
) -> None:
    a = _arm(hypothesis)
    rows = _rows()
    target = min(row[2] for row in rows[_B : a + 1])
    stop = 110.0 + 0.05
    entry = neighbors(target if edge == "target" else stop)[case]
    record = _variant(_zone(_prepare(monkeypatch, rows, side), entry), hypothesis)
    valid = stop > entry > target
    assert (record.intent is not None) is valid
    assert record.reason == (None if valid else "invalid_geometry")
    if not valid:
        assert record.events == ()


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("hypothesis", VARIANTS)
def test_variant_targets_stay_fixed_and_rounded_reward_can_use_up_order(
    monkeypatch: pytest.MonkeyPatch, side: Direction, hypothesis: str
) -> None:
    a = _arm(hypothesis)
    rows = _rows()
    target = min(row[2] for row in rows[_B : a + 1])
    rows[a + 1] = (97.5, 97.75, 97, 97.5)
    rows[a + 2] = rows[a + 3] = _TOUCH
    record = _variant(
        _zone(_prepare(monkeypatch, rows, side), target + 0.001), hypothesis
    )
    assert (
        record.intent is not None and record.intent.target_price == _sign(side) * target
    )
    assert [(event.kind, event.bar) for event in record.events] == [
        ("placed", a),
        ("rejected", a + 2),
    ]
    assert (
        record.terminal is record.events[1] and record.terminal.reason == "gap_invalid"
    )
    if isinstance(record, qm.QuasimodoFakeoutBreakRecord):
        assert record.evidence.use_up is record.terminal


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("hypothesis", VARIANTS)
def test_variant_target_includes_completion(
    monkeypatch: pytest.MonkeyPatch, side: Direction, hypothesis: str
) -> None:
    rows = _rows()
    rows[_B] = (100.4, 100.5, 97.8, 98.0)
    record = _variant(_prepare(monkeypatch, rows, side), hypothesis)
    assert (
        record.intent is not None and record.intent.target_price == _sign(side) * 97.8
    )


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("hypothesis", VARIANTS)
def test_variant_invalid_final_row_arm_keeps_geometry_veto(
    monkeypatch: pytest.MonkeyPatch, side: Direction, hypothesis: str
) -> None:
    a = _arm(hypothesis)
    rows = _rows()[: a + 1]
    target = min(row[2] for row in rows[_B:])
    record = _variant(_zone(_prepare(monkeypatch, rows, side), target), hypothesis)
    assert (record.reason, record.arm_bar, record.events) == ("invalid_geometry", a, ())


def test_d_t1_suppresses_new_opposing_arms() -> None:
    with pytest.MonkeyPatch.context() as patch:
        detection = _prepare(patch, _rows(), "short")
    (short,) = detection.patterns
    assert short.cluster is not None and short.completion is not None
    shoulder = Pivot(98, 59, 60)
    head = Pivot(90, _J, _K + 1)
    pair = replace(short.cluster.pair, side="long", bottom=97.5, top=98)
    long = replace(
        short,
        side="long",
        shoulder=shoulder,
        trough=Pivot(103, 63, 64),
        head=head,
        cluster=replace(short.cluster, pair=pair, strength_bar=_K + 1),
        completion=replace(short.completion, visible_bar=_K + 1),
        fakeout=qm.QuasimodoFakeout(Pivot(103, _P, _D_ARM), True),
    )
    pivots = tuple(
        sorted(
            (
                *detection.pivots,
                ("long", Pivot(98, 16, 17)),
                ("long", shoulder),
                ("long", head),
            ),
            key=lambda item: (item[1].confirm_index, item[1].extreme_index),
        )
    )
    records = _run(replace(detection, pivots=pivots, patterns=(short, long)), D).records
    for record in records:
        assert isinstance(record, qm.QuasimodoPriorHighRecord)
        assert record.arm_bar == record.end_bar == _D_ARM
        assert (record.reason, record.eligible, record.terminal) == (
            "both_sides",
            False,
            None,
        )
        assert [event.kind for event in record.events] == ["both_sides"]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("outcome", ["filled", "cancelled", "expired"])
def test_e_history_uses_terminal_visibility_and_has_one_use_up(
    monkeypatch: pytest.MonkeyPatch, side: Direction, outcome: str
) -> None:
    rows = _rows()
    t = _E_ARM + 6 if outcome != "expired" else _END
    values = _atr(rows)
    if outcome == "cancelled":
        rows[_E_ARM] = (78.25, 100.5, 78.25, 100.5)
        values[_E_ARM] = 20.0
        rows[t] = (109.5, 110.1, 109.5, 110.1)
    elif outcome == "filled":
        rows[t] = _TOUCH
    rows[t - 1] = ROWS[11]
    pivots = (*_PIVOTS, ("long", t - 3, t - 2), ("short", t - 1, t))
    detection = _prepare(monkeypatch, rows, side, values, pivots)
    if outcome == "cancelled":
        detection = _zone(detection, 110.5)
    record = _e(detection)
    assert record.terminal is not None and (
        record.terminal.kind,
        record.terminal.bar,
    ) == (outcome, t)
    assert record.evidence.use_up is (record.terminal if outcome == "filled" else None)
    at_arm = [item.pivot.confirm_index for item in record.fakeouts_at_arm]
    before_touch = [item.pivot.confirm_index for item in record.fakeouts_before_touch]
    assert at_arm == [_D_ARM]
    assert before_touch == ([_D_ARM] if outcome == "filled" else [_D_ARM, t])
    assert record.post_completion_swings[-1][1].confirm_index == (
        t - 2 if outcome == "filled" else t
    )


@pytest.mark.parametrize("side", SIDES)
def test_e_busy_at_row_start_consumes_first_return_and_prevents_retry(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    rows = _rows()
    rows[_E_ARM + 1] = (98.75, 102.25, 98.75, 101.5)
    rows[_E_ARM + 2] = (99, 103, 97.5, 99)
    rows[_E_ARM + 3] = (100, 104, 98, 103)
    detection = _prepare(monkeypatch, rows, side)
    (old,) = detection.patterns
    bounds = (102.5, 102.75) if side == "short" else (-102.75, -102.5)
    second = _schedule(old, _E_ARM + 1, _B, bounds)
    assert old.cluster is not None
    pair = old.cluster.pair
    extended = (
        replace(pair, top=102.75) if side == "short" else replace(pair, bottom=-102.75)
    )
    old = replace(old, cluster=replace(old.cluster, pair=extended))
    run = _run(replace(detection, patterns=(old, second)), E)
    first, busy = run.records
    assert first.events[-1].kind == "closed" and first.events[-1].bar == _E_ARM + 2
    assert isinstance(busy, qm.QuasimodoFakeoutBreakRecord)
    assert [(event.kind, event.bar) for event in busy.events] == [
        ("placed", _E_ARM + 1),
        ("skipped_busy", _E_ARM + 2),
    ]
    assert busy.terminal is busy.evidence.use_up is busy.events[1]


@pytest.mark.parametrize("side", SIDES)
def test_d_gap_provenance_does_not_change_formation_order(
    monkeypatch: pytest.MonkeyPatch, side: Direction
) -> None:
    detection = _prepare(monkeypatch, _rows(), side)
    (old,) = detection.patterns
    assert old.completion is not None
    earlier_high = (side, Pivot(old.qml, _LOOKBACK - 2, _LOOKBACK - 1))
    newer_shoulder = Pivot(
        old.qml, old.earliest_bar + 1, old.shoulder.confirm_index + 1
    )
    new = replace(
        old,
        shoulder=newer_shoulder,
        head=replace(old.head, extreme_index=_J - 2, confirm_index=_K - 1),
        completion=replace(old.completion, visible_bar=_K - 1),
    )
    pivots = tuple(
        sorted(
            (earlier_high, *detection.pivots, (side, newer_shoulder)),
            key=lambda item: item[1].confirm_index,
        )
    )
    run = _run(replace(detection, pivots=pivots, patterns=(new, old)), D)
    rejected, accepted = run.records
    assert isinstance(accepted, qm.QuasimodoPriorHighRecord)
    assert isinstance(rejected, qm.QuasimodoPriorHighRecord)
    assert accepted.eligible and rejected.reason == "overlap"
    assert rejected.evidence.gap_start_bar < accepted.evidence.gap_start_bar
    assert accepted.pattern.earliest_bar < rejected.pattern.earliest_bar


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("formed_earlier", [False, True])
def test_e_same_close_veto_frees_zone_for_admission(
    monkeypatch: pytest.MonkeyPatch, side: Direction, formed_earlier: bool
) -> None:
    rows = _rows()
    rows[_E_ARM] = (98, _ENTRY, 98, 101.5)
    detection = _prepare(monkeypatch, rows, side)
    (old,) = detection.patterns
    assert old.cluster is not None
    if not formed_earlier:
        old = replace(old, cluster=replace(old.cluster, strength_bar=_E_ARM))
    bounds = (102, 102.5) if side == "short" else (-102.5, -102)
    new = _schedule(old, _E_ARM, _B, bounds)
    run = _run(replace(detection, patterns=(old, new)), E)
    invalid, placed = run.records
    assert (invalid.reason, invalid.end_bar) == ("stale_zone", _E_ARM)
    assert placed.eligible and placed.form_bar == placed.arm_bar == _E_ARM


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("hypothesis", VARIANTS)
@pytest.mark.parametrize("completion_delta", [-1, 0, 1])
def test_variant_incomplete_timeout_beats_same_close_completion(
    monkeypatch: pytest.MonkeyPatch,
    side: Direction,
    hypothesis: str,
    completion_delta: int,
) -> None:
    timeout = _C2 + 50
    b = timeout + completion_delta
    unbroken: Bar = (100.5, 101, 100, 100.5)
    rows = [
        *_rows()[:_B],
        *([unbroken] * (b - _B)),
        ROWS[9],
        QUIET,
        ROWS[11],
        QUIET,
        _bullish(100.5),
        QUIET,
    ]
    pivots = (*_PIVOTS[:5], ("long", b, b + 1), ("short", b + 2, b + 3))
    record = _variant(_prepare(monkeypatch, rows, side, pivots=pivots), hypothesis)
    assert record.pattern.completion is not None and record.pattern.completion.bar == b
    assert record.form_bar == _K and record.eligible is (completion_delta < 0)
    if completion_delta >= 0:
        assert (record.reason, record.end_bar) == ("incomplete_timeout", timeout)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("hypothesis", VARIANTS)
def test_variant_nonfinite_raw_target_is_rejected_defensively(
    monkeypatch: pytest.MonkeyPatch, side: Direction, hypothesis: str
) -> None:
    detection = _prepare(monkeypatch, _rows(), side)
    # Detection normally rejects nonfinite input. Inject it after preparation
    # to isolate the independent arm-level geometry check.
    candles = detection.candles
    if side == "short":
        low = candles.low.copy()
        low[_B] = -inf
        candles = replace(candles, low=low)
    else:
        high = candles.high.copy()
        high[_B] = inf
        candles = replace(candles, high=high)
    record = _variant(replace(detection, candles=candles), hypothesis)
    assert (record.reason, record.intent, record.events) == (
        "invalid_geometry",
        None,
        (),
    )
