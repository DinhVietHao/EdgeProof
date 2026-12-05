"""Compare minute-bar aggregation with the registered XAU datasets."""

import numpy as np
import pytest
from engine.clock import build_h4, build_minute_bars, raw_to_et
from engine.data import Candles, load_registered


@pytest.fixture(scope="module")
def m1() -> Candles:
    """Read the pinned M1 file from EDGEPROOF_DATA_DIR once for this module."""
    return load_registered("XAU_1m_data.csv")


def test_sixty_minute_bars_match_registered_h1_and_clock(m1: Candles) -> None:
    h1 = load_registered("XAU_1h_data.csv")
    bars = build_minute_bars(m1, 60)

    assert len(bars.n_m1) == 125_206
    assert np.count_nonzero(bars.n_m1 == 60) == 89_252
    np.testing.assert_array_equal(bars.candles.ts, h1.ts)
    np.testing.assert_array_equal(bars.candles.open, h1.open)
    np.testing.assert_array_equal(bars.candles.high, h1.high)
    np.testing.assert_array_equal(bars.candles.low, h1.low)
    np.testing.assert_array_equal(bars.candles.close, h1.close)
    np.testing.assert_array_equal(bars.candles.volume, h1.volume)
    expected_et = np.fromiter(
        (raw_to_et(label) for label in h1.ts), dtype="datetime64[m]", count=len(h1.ts)
    )
    np.testing.assert_array_equal(bars.et_open, expected_et)
    np.testing.assert_array_equal(bars.session_date, build_h4(h1).session_dates)


@pytest.mark.parametrize(
    ("minutes", "observed", "full"),
    [(5, 1_443_451, 1_263_843), (15, 494_235, 398_677), (30, 248_912, 190_558)],
    ids=["m5", "m15", "m30"],
)
def test_subhour_minute_bar_counts_match_pinned_m1(
    m1: Candles, minutes: int, observed: int, full: int
) -> None:
    bars = build_minute_bars(m1, minutes)

    assert len(bars.n_m1) == observed
    assert np.count_nonzero(bars.n_m1 == minutes) == full
    assert bars.n_m1.sum() == 6_789_606
