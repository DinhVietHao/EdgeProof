"""Parameters for the trading-copilot reference strategy."""

from dataclasses import dataclass
from math import isfinite

from engine.indicators import AtrSeed


@dataclass(frozen=True, slots=True)
class ReferenceParams:
    """Set strategy windows in bars and geometry in ATR multiples.

    Volume and spread levels are multiples of their trailing averages. Close
    position, trend change and risk are fractions. Raise ValueError for invalid
    periods, thresholds, risk fractions, geometry or ATR seed.
    """

    fast_period: int
    slow_period: int
    master_period: int
    vsa_window: int
    volume_climax_multiple: float
    volume_high_multiple: float
    volume_low_multiple: float
    spread_wide_multiple: float
    spread_narrow_multiple: float
    close_near_high: float
    close_near_low: float
    trend_lookback: int
    trend_threshold: float
    vsa_match_lookback: int
    atr_period: int
    atr_seed: AtrSeed
    stop_atr_multiple: float
    tp1_atr_multiple: float
    tp2_atr_multiple: float
    stretch_atr_multiple: float
    with_trend_risk: float
    against_trend_risk: float
    h4_group_size: int
    d1_group_size: int

    def __post_init__(self) -> None:
        self._validate_periods()
        self._validate_thresholds()
        self._validate_geometry()

    def _validate_periods(self) -> None:
        periods = {
            "fast_period": self.fast_period,
            "slow_period": self.slow_period,
            "master_period": self.master_period,
            "vsa_window": self.vsa_window,
            "trend_lookback": self.trend_lookback,
            "atr_period": self.atr_period,
            "h4_group_size": self.h4_group_size,
            "d1_group_size": self.d1_group_size,
        }
        for name, value in periods.items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.fast_period >= self.slow_period:
            raise ValueError(
                f"fast_period {self.fast_period} must be below slow_period "
                f"{self.slow_period}"
            )
        if type(self.vsa_match_lookback) is not int or self.vsa_match_lookback < 0:
            raise ValueError(f"invalid vsa_match_lookback {self.vsa_match_lookback!r}")
        if self.atr_seed not in ("talib", "first_bar_range"):
            raise ValueError(f"invalid atr_seed {self.atr_seed!r}")

    def _validate_thresholds(self) -> None:
        volume = (
            self.volume_low_multiple,
            self.volume_high_multiple,
            self.volume_climax_multiple,
        )
        if not 0 <= volume[0] < volume[1] < volume[2] < float("inf"):
            raise ValueError(f"invalid volume multiples (low, high, climax) {volume!r}")
        narrow, wide = self.spread_narrow_multiple, self.spread_wide_multiple
        if not 0 <= narrow < wide < float("inf"):
            raise ValueError(
                f"invalid spread multiples (narrow, wide) {(narrow, wide)!r}"
            )
        low, high = self.close_near_low, self.close_near_high
        if not 0 <= low < high <= 1:
            raise ValueError(f"invalid close position thresholds {(low, high)!r}")
        if not isfinite(self.trend_threshold) or self.trend_threshold < 0:
            raise ValueError(f"invalid trend_threshold {self.trend_threshold!r}")

    def _validate_geometry(self) -> None:
        multiples = {
            "stop_atr_multiple": self.stop_atr_multiple,
            "tp1_atr_multiple": self.tp1_atr_multiple,
            "tp2_atr_multiple": self.tp2_atr_multiple,
        }
        for name, value in multiples.items():
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}")
        if self.tp2_atr_multiple <= self.tp1_atr_multiple:
            raise ValueError(
                f"tp2_atr_multiple must exceed TP1, got {self.tp2_atr_multiple!r}"
            )
        if not isfinite(self.stretch_atr_multiple) or self.stretch_atr_multiple < 0:
            raise ValueError(
                f"invalid stretch_atr_multiple {self.stretch_atr_multiple!r}"
            )
        for name, value in (
            ("with_trend_risk", self.with_trend_risk),
            ("against_trend_risk", self.against_trend_risk),
        ):
            if not 0 < value <= 1:
                raise ValueError(f"{name} must be a fraction in (0, 1], got {value!r}")

    @classmethod
    def parity(cls) -> ReferenceParams:
        """Return the trading-copilot H1 XAUUSD strategy preset at ee60ee3."""
        return cls(
            fast_period=10,
            slow_period=21,
            master_period=200,
            vsa_window=20,
            volume_climax_multiple=2.0,
            volume_high_multiple=1.3,
            volume_low_multiple=0.7,
            spread_wide_multiple=1.5,
            spread_narrow_multiple=0.7,
            close_near_high=0.66,
            close_near_low=0.33,
            trend_lookback=5,
            trend_threshold=0.001,
            vsa_match_lookback=8,
            atr_period=14,
            atr_seed="first_bar_range",
            stop_atr_multiple=2.5,
            tp1_atr_multiple=2.5,
            tp2_atr_multiple=5.5,
            stretch_atr_multiple=1.6,
            with_trend_risk=0.02,
            against_trend_risk=0.01,
            h4_group_size=4,
            d1_group_size=24,
        )
