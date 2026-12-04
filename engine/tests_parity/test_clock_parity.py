"""Verify the XAU session clock against the pinned parity CSV."""

from collections import Counter
from datetime import timedelta
from typing import TYPE_CHECKING

from engine.clock import build_d1_w1, build_h4, raw_to_et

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


def test_pinned_xau_h4_partitions_h1_by_et_block(references: References) -> None:
    """Compare the builder's partition with independent ET block keys."""
    candles = references.candles
    result = build_h4(candles)
    # Move 17:00 ET to midnight so each shifted calendar day is one session.
    shifted = [raw_to_et(label) + timedelta(hours=7) for label in candles.ts]
    expected_keys = [(opening.date(), opening.hour // 4) for opening in shifted]
    independent_count = len(set(expected_keys))
    histogram = Counter(bar.n_h1 for bar in result.h4)
    print(
        f"H4 count={len(result.h4)} | independent count={independent_count} | "
        f"n_h1 histogram={dict(sorted(histogram.items()))}"
    )

    assert len(result.h4) == independent_count
    assert sum(bar.n_h1 for bar in result.h4) == 125_206
    assert max(histogram) == 4
    next_h1 = 0
    for bar in result.h4:
        assert bar.first_h1_index == next_h1
        next_h1 += bar.n_h1
        assert bar.last_h1_index == next_h1 - 1
        assert set(expected_keys[bar.first_h1_index : next_h1]) == {
            (bar.period_start, bar.block_index)
        }
    assert next_h1 == len(candles.ts)
    d1_dates = [
        day.period_start for day in build_d1_w1(candles).d1 for _ in range(day.n_h1)
    ]
    assert result.session_dates.tolist() == d1_dates
