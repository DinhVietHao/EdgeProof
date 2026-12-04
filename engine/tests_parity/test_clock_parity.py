"""Verify the XAU session clock against the pinned parity CSV."""

from datetime import timedelta
from typing import TYPE_CHECKING

from engine.clock import build_d1_w1, raw_to_et

if TYPE_CHECKING:
    from engine.tests_parity.conftest import References


def test_pinned_xau_clock_and_session_bar_counts(references: References) -> None:
    """Check every label and each D1 partition against its ET session date."""
    candles = references.candles
    et_opens = []
    violations = []
    for label in candles.ts:
        try:
            et_opens.append(raw_to_et(label))
        except ValueError as error:
            violations.append(str(error))
    assert len(violations) == 0, violations[:10]

    result = build_d1_w1(candles)
    assert len(result.d1) == 5531
    assert len(result.w1) == 1126

    # Shifting wall time by seven hours puts the 17:00 boundary at midnight.
    session_days = [(et_open + timedelta(hours=7)).date() for et_open in et_opens]
    next_h1 = 0
    for day in result.d1:
        assert day.first_h1_index == next_h1
        next_h1 += day.n_h1
        assert day.last_h1_index == next_h1 - 1
        assert set(session_days[day.first_h1_index : next_h1]) == {day.period_start}
    assert next_h1 == len(candles.ts)
