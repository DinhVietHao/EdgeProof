"""Exercise the strategy's threshold and alignment rules on small H1 series."""

from dataclasses import asdict, replace

import numpy as np
import pytest
from engine.data import Candles
from engine.strategy import ReferenceParams, htf_bias, reference_intents


def _candles(closes: list[float]) -> Candles:
    close = np.array(closes, dtype=np.float64)
    return Candles(
        ts=np.arange(len(close)).astype("datetime64[m]"),
        open=close,
        high=close + 1,
        low=close - 1,
        close=close,
        volume=np.full(len(close), 10.0),
        volume_kind="tick",
        timezone=None,
        source_sha256="",
    )


def _short_windows() -> ReferenceParams:
    return replace(
        ReferenceParams.parity(),
        fast_period=1,
        slow_period=2,
        master_period=3,
        vsa_window=2,
        trend_lookback=1,
        vsa_match_lookback=1,
    )


def test_doji_no_supply_supports_the_next_bullish_cross() -> None:
    params = _short_windows()
    candles = replace(
        _candles([110, 108, 106, 107]),
        high=np.array([111, 109, 106.1, 108]),
        low=np.array([109, 107, 105.9, 106]),
        volume=np.array([10.0, 10.0, 1.0, 5.5]),
    )
    atr = np.ones(4)
    [intent] = reference_intents(candles, atr, params)
    assert (intent.bar, intent.direction) == (3, "long")
    bullish = replace(candles, open=np.array([110.0, 108.0, 105.99, 107.0]))
    assert reference_intents(bullish, atr, params) == []
    assert reference_intents(candles, atr, replace(params, vsa_match_lookback=0)) == []


@pytest.mark.parametrize(
    ("closes", "open_price", "direction", "risk"),
    [([104, 100, 102], 102.05, "long", 0.01), ([100, 104, 102], 101.95, "short", 0.02)],
)
@pytest.mark.parametrize("master_period", [3, 200], ids=["equal", "unavailable"])
def test_master_sma_equality_or_warmup_is_bear(
    closes: list[float],
    open_price: float,
    direction: str,
    risk: float,
    master_period: int,
) -> None:
    params = replace(_short_windows(), master_period=master_period)
    candles = replace(
        _candles(closes),
        open=np.array([closes[0], closes[1], open_price]),
        high=np.array([closes[0] + 1, closes[1] + 1, 102.1]),
        low=np.array([closes[0] - 1, closes[1] - 1, 101.9]),
        volume=np.array([10.0, 10.0, 1.0]),
    )
    [intent] = reference_intents(candles, np.ones(3), params)
    assert (intent.bar, intent.direction, intent.risk_fraction) == (2, direction, risk)


def test_htf_uses_full_history_and_only_previous_closed_groups() -> None:
    candles = _candles(
        [50, 20, 50, 20, 50, 40, 50, 10, 50, 5, 50, 5, 50, 10, 50, 90, 50]
    )
    params = replace(_short_windows(), h4_group_size=2, d1_group_size=4)
    bias = htf_bias(candles, params)
    assert bias[:4] == ((None, None),) * 4
    assert bias[4:6] == (("bear", None),) * 2
    assert bias[6:8] == (("bull", None),) * 2
    assert bias[9:13] == (("bear", "bear"),) * 4
    assert bias[13:16] == (("bear", "bear"), ("bull", "bear"), ("bull", "bear"))
    assert bias[16] == ("bull", "bull")


def test_htf_has_no_bias_when_previous_groups_slow_sma_is_nan() -> None:
    candles = _candles([float("nan"), float("nan"), 10, 10, 11])
    params = replace(_short_windows(), h4_group_size=2, d1_group_size=4)
    assert htf_bias(candles, params)[4] == (None, None)


def test_limit_entry_uses_low_plus_half_the_signal_range() -> None:
    params = replace(_short_windows(), fast_period=2, slow_period=3)
    candles = replace(
        _candles([110, 108, 106, 105, 110]),
        low=np.array([109, 107, 105, 104.9, 100.01]),
        high=np.array([111, 109, 107, 105.1, 255.02]),
        volume=np.array([10.0, 10.0, 10.0, 1.0, 10.0]),
    )
    [intent] = reference_intents(candles, np.ones(5), params)
    assert (intent.bar, intent.kind) == (4, "limit")
    assert intent.limit_price == 177.515
    assert intent.stop_loss == intent.limit_price - 2.5
    assert intent.tp1 == intent.limit_price + 2.5
    assert intent.tp2 == intent.limit_price + 5.5


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("fast_period", 0, "fast_period"),
        ("fast_period", 21, "fast_period"),
        ("h4_group_size", 1.5, "h4_group_size"),
        ("vsa_match_lookback", -1, "vsa_match_lookback"),
        ("atr_seed", "unknown", "atr_seed"),
        ("volume_low_multiple", 2.0, "volume multiples"),
        ("spread_wide_multiple", float("inf"), "spread multiples"),
        ("close_near_low", 0.7, "close position"),
        ("trend_threshold", float("nan"), "trend_threshold"),
        ("stop_atr_multiple", 0.0, "stop_atr_multiple"),
        ("tp2_atr_multiple", 2.5, "tp2_atr_multiple"),
        ("stretch_atr_multiple", -1, "stretch_atr_multiple"),
        ("with_trend_risk", 1.1, "with_trend_risk"),
    ],
)
def test_reference_params_reject_invalid_values(
    field: str, value: object, message: str
) -> None:
    values = asdict(ReferenceParams.parity())
    values[field] = value
    with pytest.raises(ValueError, match=message):
        ReferenceParams(**values)
