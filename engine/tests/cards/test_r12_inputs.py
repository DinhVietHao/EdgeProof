"""Pin R12 volume and availability inputs with hand-computed cases."""

import numpy as np
import pytest
from engine.cards import inputs
from engine.indicators import atr

_VOLUME = (1.0,) * 19 + (20.0, 20.0, 10.0, 4.0)


def test_ma20_starts_at_row_19_and_includes_spikes() -> None:
    result = inputs.volume_ma20(_VOLUME)

    assert result.dtype == np.float64
    assert np.isnan(result[:19]).all()
    np.testing.assert_array_equal(result[19:], [1.95, 2.90, 3.35, 3.50])


def test_spike_mask_uses_each_rows_own_window() -> None:
    mask = inputs.spike_mask(_VOLUME)

    assert mask.dtype == np.int8
    np.testing.assert_array_equal(mask, [-1] * 19 + [1, 1, 0, 0])


@pytest.mark.parametrize(
    ("volume", "expected"),
    [
        pytest.param([1] * 18 + [16, 6], 0, id="equal-120"),
        pytest.param([1] * 18 + [10, 5], 1, id="100-exceeds-99-by-one"),
    ],
)
def test_spike_mask_compares_exact_integer_products(
    volume: list[int], expected: int
) -> None:
    # A registered candle series stores these integer counts as float64.
    assert inputs.spike_mask(np.array(volume, dtype=np.float64))[-1] == expected


def test_spike_mask_keeps_a_one_tick_margin_at_large_integer_counts() -> None:
    # 20 * current = 23_058_430_092_136_939_540, one above 3 * window total.
    volume = [1] * 18 + [6_533_221_859_438_799_518, 1_152_921_504_606_846_977]

    assert inputs.spike_mask(volume)[-1] == 1


@pytest.mark.parametrize("bad", [0.5, -1.0, np.nan, np.inf])
def test_spike_mask_rejects_invalid_tick_count(bad: float) -> None:
    with pytest.raises(ValueError, match="nonnegative integer tick volume at row 1"):
        inputs.spike_mask([1.0, bad])


@pytest.mark.parametrize(
    ("first", "last", "expected"),
    [
        pytest.param(19, 22, 7.0, id="drop-spikes-include-both-ends"),
        pytest.param(21, 21, 10.0, id="one-retained-row"),
        pytest.param(19, 20, None, id="all-spikes"),
        pytest.param(18, 22, None, id="unknown-status"),
        pytest.param(22, 21, None, id="empty-range"),
        pytest.param(-1, 21, None, id="before-history"),
        pytest.param(21, 23, None, id="after-last-row"),
    ],
)
def test_spike_excluded_mean_reports_unavailable_ranges(
    first: int, last: int, expected: float | None
) -> None:
    volume = np.array(_VOLUME)

    assert inputs.spike_excluded_mean(
        volume, inputs.spike_mask(volume), first, last
    ) == (expected)


def test_spike_excluded_mean_can_return_a_valid_zero() -> None:
    volume = np.zeros(20, dtype=np.float64)

    assert inputs.spike_excluded_mean(volume, inputs.spike_mask(volume), 19, 19) == 0.0


def test_available_atr_starts_at_row_14_with_production_wilder_seed() -> None:
    high = [12.0] * 15 + [15.0]
    low = [8.0] * 16
    close = [10.0] * 16
    values = atr(high, low, close)

    assert [inputs.available_atr(values, row) for row in range(14)] == [None] * 14
    assert inputs.available_atr(values, 14) == 4.0
    assert inputs.available_atr(values, 15) == 59.0 / 14.0


@pytest.mark.parametrize(
    ("value", "positive", "optional"),
    [
        (np.nan, None, None),
        (np.inf, None, None),
        (-np.inf, None, None),
        (0.0, None, 0.0),
        (-1.0, None, -1.0),
        (2.0, 2.0, 2.0),
    ],
)
def test_available_atr_checks_finiteness_and_required_positivity(
    value: float, positive: float | None, optional: float | None
) -> None:
    values = np.array([value])

    assert inputs.available_atr(values, 0) == positive
    assert inputs.available_atr(values, 0, require_positive=False) == optional


def test_available_atr_rejects_rows_outside_the_atr_series() -> None:
    values = np.array([2.0])

    assert inputs.available_atr(values, -1) is None
    assert inputs.available_atr(values, 1) is None


def test_has_lookback_counts_inclusive_rows_from_zero() -> None:
    assert inputs.has_lookback(bar=0, rows=1)
    assert inputs.has_lookback(bar=19, rows=20)
    assert not inputs.has_lookback(bar=18, rows=20)
    assert not inputs.has_lookback(bar=-1, rows=1)
    assert not inputs.has_lookback(bar=19, rows=0)
