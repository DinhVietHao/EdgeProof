"""H-046@R12 mid-zone observations and CardIntent runs on raw bid candles."""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from engine.cards._run import card_sim_config
from engine.cards._swing import swing_series
from engine.cards.engulfing import EngulfingCluster, _EngulfingBars
from engine.cards.inputs import available_atr, has_lookback, validate_raw_candles
from engine.data import Candles
from engine.indicators import FloatArray, atr
from engine.sim import (
    CardIntent,
    CostModel,
    OrderEvent,
    ReplaceOrder,
    SimConfig,
    SimResult,
)

type Strength = Literal["strong", "weak", "unknown"]

_LEG_ROWS = 10
_WIDTH_ATR = 0.5
_XAU_DIGITS = 2


@dataclass(frozen=True, slots=True)
class MidzoneLegIn:
    """Leg-in witnesses at the close before c1, in raw bid price units.

    The window starts at origin_bar. Missing witnesses, including a missing
    full window or required ATR, are None. Row indices are zero-based.
    """

    bar: int | None
    origin_bar: int | None
    high: float | None
    low: float | None
    close: float | None
    atr: float | None
    valid: bool | None


@dataclass(frozen=True, slots=True)
class MidzoneFollow:
    """Evidence visible at the zero-based follow close f.

    ATR is for f in price units. High and low are raw bid extremes over c2…f,
    inclusive. Trend is the H-001 state after f, including UNDEFINED (0).
    """

    bar: int
    high: float
    low: float
    close: float
    atr: float | None
    strength: Strength
    trend: int


@dataclass(frozen=True, slots=True)
class MidzoneObservation:
    """One directional body and strict break, visible at the pair's c2 close.

    c2_atr is Wilder ATR at c2 in price units. Size and width are unknown
    when that ATR is unavailable. Follow evidence is absent until f closes.
    """

    pair: EngulfingCluster
    leg_in: MidzoneLegIn
    c2_atr: float | None
    c2_marubozu: bool | None
    width_valid: bool | None
    follow: MidzoneFollow | None

    @property
    def strength(self) -> Strength:
        """Return the follow-through verdict, including an unobserved row."""
        return "unknown" if self.follow is None else self.follow.strength


@dataclass(frozen=True, slots=True)
class MidzoneDetection:
    """Immutable recognition facts and Wilder ATR bound to their source Candles.

    ATR is in price units and observations are ordered by zero-based c2 row.
    """

    candles: Candles
    atr_values: FloatArray
    observations: tuple[MidzoneObservation, ...]


@dataclass(frozen=True, slots=True)
class MidzoneRecord:
    """Formation, order and terminal evidence for one pair with zero-based rows.

    A reason is the first primary veto. An unresolved follow row has no
    decision_bar. arm_bar stamps successful placement. intent and replacements
    keep the exact raw levels. Events use the simulator's intent_index and
    setup ID. A horizon expiry is retained without a logical end_bar.
    """

    observation: MidzoneObservation
    reason: str | None
    decision_bar: int | None
    form_bar: int | None
    arm_bar: int | None
    end_bar: int | None
    end_reason: str | None
    intent: CardIntent | None
    replacements: tuple[ReplaceOrder, ...]
    placement: OrderEvent | None
    terminal: OrderEvent | None
    events: tuple[OrderEvent, ...]


@dataclass(frozen=True, slots=True)
class MidzoneRun:
    """H-046@R12 lifecycle records in detection order and a simulator result."""

    records: tuple[MidzoneRecord, ...]
    sim: SimResult[CardIntent]
    hypothesis: Literal["H-046@R12"] = field(default="H-046@R12", init=False)


def _leg_in(bars: _EngulfingBars, candles: Candles, c1: int) -> MidzoneLegIn:
    bar = c1 - 1
    if bar < 0:
        return MidzoneLegIn(None, None, None, None, None, None, None)
    close = float(candles.close[bar])
    value = available_atr(bars.atr_values, bar)
    if not has_lookback(bar, _LEG_ROWS):
        return MidzoneLegIn(bar, None, None, None, close, value, None)
    origin = c1 - _LEG_ROWS
    window = slice(origin, c1)
    high, low = float(candles.high[window].max()), float(candles.low[window].min())
    distance = high - close if bars.side == "short" else close - low
    return MidzoneLegIn(
        bar,
        origin,
        high,
        low,
        close,
        value,
        None if value is None else distance >= value,
    )


def _follow_through(
    bars: _EngulfingBars, candles: Candles, states: NDArray[np.int8], c2: int
) -> MidzoneFollow | None:
    f = c2 + 1
    if f >= len(candles.ts):
        return None
    marubozu = bars.marubozu(f)
    strength: Strength = (
        "unknown" if marubozu is None else ("strong" if marubozu else "weak")
    )
    leg = slice(c2, f + 1)
    return MidzoneFollow(
        f,
        float(candles.high[leg].max()),
        float(candles.low[leg].min()),
        float(candles.close[f]),
        available_atr(bars.atr_values, f),
        strength,
        int(states[f]),
    )


def _observe(
    bars: _EngulfingBars, candles: Candles, states: NDArray[np.int8], c2: int
) -> MidzoneObservation:
    pair = bars.geometry(c2)
    c2_atr = available_atr(bars.atr_values, c2)
    width_valid = (
        None if c2_atr is None else pair.top - pair.bottom <= _WIDTH_ATR * c2_atr
    )
    return MidzoneObservation(
        pair,
        _leg_in(bars, candles, pair.c1_bar),
        c2_atr,
        bars.marubozu(c2),
        width_valid,
        _follow_through(bars, candles, states, c2),
    )


def detect_midzone(candles: Candles) -> MidzoneDetection:
    """Return H-046 witnesses for both sides of zero-based raw bid Candles.

    Preserve every directional body with a strict c1 break and its known
    leg, width, follow-through and trend evidence. Ignore volume. Raise
    ValueError at the first invalid OHLC or timestamp row.
    """
    validate_raw_candles(candles)
    values = atr(candles.high, candles.low, candles.close)
    atr_values = np.frombuffer(values.tobytes(), dtype=values.dtype)
    states = swing_series(candles.high, candles.low, candles.close).state
    observations: list[MidzoneObservation] = []
    for side in ("short", "long"):
        bars = _EngulfingBars.from_candles(candles, side, atr_values)
        observations.extend(
            _observe(bars, candles, states, int(c2)) for c2 in bars.possible_pair_rows()
        )
    observations.sort(key=lambda observation: observation.pair.c2_bar)
    return MidzoneDetection(candles, atr_values, tuple(observations))


def run_midzone(
    candles: Candles, detection: MidzoneDetection, *, config: SimConfig | None = None
) -> MidzoneRun:
    """Run H-046@R12 on the same raw bid Candles instance used for detection.

    Return formation and execution records and the simulation. Defaults are
    the XAU card preset, spread 0.30 and slippage 0.15 in price units. Pass
    a card config to supply full costs. Raise ValueError for a different
    source, a grid other than two digits, or a config that can omit rows.
    """
    from engine.cards._midzone_policy import _run_midzone

    if detection.candles is not candles:
        raise ValueError("Midzone detection belongs to a different Candles instance")
    if config is None:
        config = card_sim_config(CostModel(0.30, 0.15, 0, 0, 0, None))
    if config.start_bar != 0 or config.stop_on_ruin:
        raise ValueError("Midzone requires all observed rows")
    if config.digits != _XAU_DIGITS:
        raise ValueError(
            f"Midzone requires the two-digit XAU grid, got {config.digits!r}"
        )
    return _run_midzone(detection, config)
