"""Recognize H-054 base and V zones from exact bid OHLC."""

from dataclasses import dataclass, fields
from math import isfinite
from typing import Literal

import numpy as np

from engine.cards._run import card_sim_config
from engine.cards._zone_strength_absorption import AbsorptionEvidence
from engine.cards.inputs import available_atr, validate_raw_candles
from engine.data import Candles
from engine.indicators import FloatArray, atr
from engine.sim import (
    CancelOrder,
    CardIntent,
    CostModel,
    Direction,
    OrderEvent,
    SimConfig,
    SimResult,
)

type ZoneSide = Literal["support", "resistance"]
type DistanceGrade = Literal["under_2", "2_to_4", "over_4"]
type TimeGrade = Literal["1", "2_to_5", "6_to_10"]

_MIN_BASE = 2
_MAX_BASE = 10
_SHORT_BASE_MAX = 5
_V_RADIUS = 5
_V_MOVE_ROWS = 3
_DEPARTURE_ROWS = 3
_DEPARTURE_ATR = 1.5
_BODY_SHARE = 0.6
_STRONG_BODY_COUNT = 2
_HYPOTHESIS = "H-054A@R12"
_ABSORPTION_HYPOTHESIS = "H-054B@R12"


@dataclass(frozen=True, slots=True)
class ZoneSpan:
    """Inclusive zero-based window and raw bid bounds with first extrema rows."""

    first_bar: int
    last_bar: int
    low_bar: int
    high_bar: int
    bottom: float
    top: float

    @property
    def width(self) -> float:
        """Return the range in price units."""
        return self.top - self.bottom


@dataclass(frozen=True, slots=True)
class BaseOrigin:
    """Departure close, tested suffixes in length order and the longest valid one."""

    departure_close: float
    suffixes: tuple[ZoneSpan, ...]
    selected: ZoneSpan | None


@dataclass(frozen=True, slots=True)
class VOrigin:
    """Isolation window and into/out moves in price units with witness rows."""

    first_bar: int
    into_bar: int
    into_move: float
    out_bar: int
    out_move: float
    span: ZoneSpan


@dataclass(frozen=True, slots=True)
class ZoneStrengthObservation:
    """One structural candidate at its decision close, using zero-based rows.

    The origin includes defining history before the physical zone. The ATR
    witness is Wilder ATR(14) from the source beginning, first available at 14.
    `reason` is the first recognition veto. `span` can survive that veto.
    """

    setup_id: int
    form_bar: int
    side: ZoneSide
    origin: BaseOrigin | VOrigin
    atr_bar: int
    origin_atr: float | None
    reason: str | None

    @property
    def span(self) -> ZoneSpan | None:
        """Return the candidate's chosen raw geometry, if one was found."""
        return (
            self.origin.selected
            if isinstance(self.origin, BaseOrigin)
            else self.origin.span
        )

    @property
    def history_start(self) -> int:
        """Return the earliest row searched for the structural decision."""
        if isinstance(self.origin, BaseOrigin):
            return self.origin.suffixes[-1].first_bar
        return self.origin.first_bar

    @property
    def direction(self) -> Direction:
        """Return the first-retest trade direction for this zone side."""
        return "long" if self.side == "support" else "short"

    @property
    def absorption_direction(self) -> Direction:
        """Return the absorbed-retest trade direction for this zone side."""
        return "long" if self.side == "resistance" else "short"


@dataclass(frozen=True, slots=True)
class ZoneStrengthDetection:
    """Source Candles, immutable ATR in price units and close-ordered witnesses."""

    candles: Candles
    atr_values: FloatArray
    observations: tuple[ZoneStrengthObservation, ...]


@dataclass(frozen=True, slots=True)
class ZoneDeparture:
    """Departure grade and witnesses, visible at `known_bar` when available."""

    known_bar: int | None
    net_move: float | None
    body_bars: tuple[int, ...]
    strong: bool | None


@dataclass(frozen=True, slots=True)
class ZoneReturn:
    """Observed return row and pre-return excursion from the proximal edge.

    Keep the first favourable extreme row, its bid price and signed excursion
    in price units. `distance_atr` floors negatives and uses formation ATR.
    """

    bar: int
    extreme_bar: int
    extreme: float
    excursion: float
    distance_atr: float | None

    @property
    def distance_grade(self) -> DistanceGrade | None:
        """Return the distance grade, with both endpoints in the middle band."""
        distance = self.distance_atr
        if distance is None:
            return None
        if distance < 2:
            return "under_2"
        if distance <= 4:
            return "2_to_4"
        return "over_4"


@dataclass(frozen=True, slots=True)
class ZoneStrengthEvidence:
    """Time and departure grades, observed hit rows and starts of raw revisits.

    Raw revisits are one-based by tuple position. Each witness is known at its
    return close. Observations continue through the nominal life and horizon.
    Intended and actual risk are stop distances in price units.
    """

    time_grade: TimeGrade
    departure: ZoneDeparture
    raw_hits: tuple[int, ...]
    raw_revisits: tuple[ZoneReturn, ...]
    executable_return: ZoneReturn | None
    formation_atr: float | None
    intended_risk: float | None
    actual_risk: float | None

    @property
    def short_base(self) -> bool:
        """Return the pooled 1–5 row time split, including V zones."""
        return self.time_grade != "6_to_10"

    @property
    def control_d(self) -> float | None:
        """Return the executable return's distance in formation ATR units."""
        return (
            None
            if self.executable_return is None
            else self.executable_return.distance_atr
        )

    @property
    def control_s(self) -> float | None:
        """Return the actual fill-to-stop distance in formation ATR units."""
        if self.actual_risk is None or self.formation_atr is None:
            return None
        ratio = self.actual_risk / self.formation_atr
        return ratio if isfinite(ratio) else None


@dataclass(frozen=True, slots=True)
class ZoneStrengthRecord:
    """Per-hypothesis disposition and ledger for a structural candidate.

    Keep nominal arm, placement, life and logical end distinct. Order events
    carry simulator IDs that join to trades and open positions in `sim`.
    `fill_target` is the rounded initial TP in executable price units.
    """

    observation: ZoneStrengthObservation
    trade_side: Direction
    reason: str | None
    decision_bar: int
    blocking_ids: tuple[int, ...]
    form_bar: int | None
    life_end: int | None
    end_bar: int | None
    end_reason: str | None
    arm_bar: int | None
    intent: CardIntent | None
    placement: OrderEvent | None
    outcome: OrderEvent | None
    events: tuple[OrderEvent, ...]
    fill_target: float | None
    evidence: ZoneStrengthEvidence | None


@dataclass(frozen=True, slots=True)
class ZoneStrengthAbsorptionRecord(ZoneStrengthRecord):
    """H-054B candidate with pivot evidence and its raw simulator action."""

    absorption: AbsorptionEvidence | None
    cancel: CancelOrder | None


@dataclass(frozen=True, slots=True)
class ZoneStrengthRun:
    """One versioned hypothesis with ordered records and its simulator ledger."""

    hypothesis: str
    records: tuple[ZoneStrengthRecord, ...]
    sim: SimResult[CardIntent]


def _span(candles: Candles, first: int, last: int) -> ZoneSpan:
    rows = slice(first, last + 1)
    low = first + int(np.argmin(candles.low[rows]))
    high = first + int(np.argmax(candles.high[rows]))
    return ZoneSpan(
        first, last, low, high, float(candles.low[low]), float(candles.high[high])
    )


def _break_side(close: float, span: ZoneSpan) -> ZoneSide | None:
    if close > span.top:
        return "support"
    if close < span.bottom:
        return "resistance"
    return None


def _base(
    candles: Candles, values: FloatArray, bar: int
) -> ZoneStrengthObservation | None:
    if bar < _MIN_BASE:
        return None
    close = float(candles.close[bar])
    last = bar - 1
    shortest = _span(candles, bar - _MIN_BASE, last)
    side = _break_side(close, shortest)
    if side is None:
        return None
    suffixes = (
        shortest,
        *(
            _span(candles, bar - length, last)
            for length in range(_MIN_BASE + 1, min(_MAX_BASE, bar) + 1)
        ),
    )
    value = available_atr(values, last)
    selected = None
    reason: str | None = "base_atr_unavailable"
    if value is not None:
        selected = next(
            (span for span in reversed(suffixes) if span.width <= value), None
        )
        reason = _base_veto(close, selected)
    return ZoneStrengthObservation(
        4 * bar + (side == "resistance"),
        bar,
        side,
        BaseOrigin(close, suffixes, selected),
        last,
        value,
        reason,
    )


def _base_veto(close: float, selected: ZoneSpan | None) -> str | None:
    if selected is None:
        return "base_no_valid_width"
    return "base_no_departure" if _break_side(close, selected) is None else None


def _extreme(
    values: FloatArray, first: int, last: int, highest: bool
) -> tuple[int, float]:
    select = np.argmax if highest else np.argmin
    bar = first + int(select(values[first : last + 1]))
    return bar, float(values[bar])


def _v_origin(candles: Candles, pivot: int, side: ZoneSide) -> VOrigin | None:
    support = side == "support"
    adverse = candles.low if support else candles.high
    sign = 1 if support else -1
    price = float(adverse[pivot])
    first = pivot - _V_RADIUS
    _, left = _extreme(adverse, first, pivot - 1, not support)
    _, right = _extreme(adverse, pivot + 1, pivot + _V_RADIUS, not support)
    if sign * price >= min(sign * left, sign * right):
        return None
    favourable = candles.high if support else candles.low
    into, into_price = _extreme(favourable, pivot - _V_MOVE_ROWS, pivot - 1, support)
    out, out_price = _extreme(favourable, pivot + 1, pivot + _V_MOVE_ROWS, support)
    return VOrigin(
        first,
        into,
        sign * (into_price - price),
        out,
        sign * (out_price - price),
        _span(candles, pivot, pivot),
    )


def _v_veto(origin: VOrigin, value: float | None) -> str | None:
    if value is None:
        return "v_atr_unavailable"
    if not isfinite(origin.into_move) or origin.into_move < value:
        return "v_into_failed"
    if not isfinite(origin.out_move) or origin.out_move < value:
        return "v_out_failed"
    return None


def _recognize(
    candles: Candles, values: FloatArray
) -> tuple[ZoneStrengthObservation, ...]:
    observations: list[ZoneStrengthObservation] = []
    # The close is the visibility boundary for both formation types.
    for bar in range(len(candles.ts)):
        base = _base(candles, values, bar)
        if base is not None:
            observations.append(base)
        if bar >= 2 * _V_RADIUS:
            observations.extend(_vs(candles, values, bar))
    return tuple(observations)


def _vs(
    candles: Candles, values: FloatArray, bar: int
) -> tuple[ZoneStrengthObservation, ...]:
    pivot = bar - _V_RADIUS
    value = available_atr(values, pivot)
    sides: tuple[ZoneSide, ZoneSide] = ("support", "resistance")
    return tuple(
        ZoneStrengthObservation(
            4 * bar + 2 + rank,
            bar,
            side,
            origin,
            pivot,
            value,
            _v_veto(origin, value),
        )
        for rank, side in enumerate(sides)
        if (origin := _v_origin(candles, pivot, side)) is not None
    )


def _departure(candles: Candles, observation: ZoneStrengthObservation) -> ZoneDeparture:
    start = observation.atr_bar
    known = start + _DEPARTURE_ROWS
    if known >= len(candles.ts):
        return ZoneDeparture(None, None, (), None)
    sign = 1 if observation.side == "support" else -1
    move = sign * (float(candles.close[known]) - float(candles.close[start]))
    rows = range(start + 1, known + 1)
    ranges = tuple(float(candles.high[bar]) - float(candles.low[bar]) for bar in rows)
    bodies = tuple(
        abs(float(candles.close[bar]) - float(candles.open[bar])) for bar in rows
    )
    qualified = tuple(
        bar
        for bar, width, body in zip(rows, ranges, bodies, strict=True)
        if isfinite(width)
        and isfinite(body)
        and width > 0
        and body >= _BODY_SHARE * width
    )
    value = observation.origin_atr
    if value is None or not all(
        map(isfinite, (move, *ranges, *bodies, _DEPARTURE_ATR * value))
    ):
        return ZoneDeparture(known, move if isfinite(move) else None, qualified, None)
    strong = move >= _DEPARTURE_ATR * value and len(qualified) >= _STRONG_BODY_COUNT
    return ZoneDeparture(known, move, qualified, strong)


@dataclass(frozen=True, slots=True)
class _RevisitWindow:
    candles: Candles
    observation: ZoneStrengthObservation
    formation_atr: float | None

    def hits(self, end: int) -> tuple[int, ...]:
        span = self.observation.span
        assert span is not None
        first = self.observation.form_bar + 1
        rows = slice(first, end + 1)
        candles = self.candles
        mask = (
            candles.low[rows] <= span.top
            if self.observation.side == "support"
            else candles.high[rows] >= span.bottom
        )
        return tuple(int(bar) + first for bar in np.flatnonzero(mask))

    def witness(self, bar: int) -> ZoneReturn:
        span = self.observation.span
        assert span is not None
        support = self.observation.side == "support"
        favourable = self.candles.high if support else self.candles.low
        row, price = _extreme(
            favourable, self.observation.atr_bar + 1, bar - 1, support
        )
        excursion = price - span.top if support else span.bottom - price
        value = self.formation_atr
        distance = (
            None
            if value is None or not isfinite(excursion)
            else max(0.0, excursion) / value
        )
        if distance is not None and not isfinite(distance):
            distance = None
        return ZoneReturn(bar, row, price, excursion, distance)


def _time_grade(span: ZoneSpan) -> TimeGrade:
    length = span.last_bar - span.first_bar + 1
    if length == 1:
        return "1"
    return "2_to_5" if length <= _SHORT_BASE_MAX else "6_to_10"


def detect_zone_strength(candles: Candles) -> ZoneStrengthDetection:
    """Return close-ordered H-054 observations on chronological raw bid Candles.

    Prices and ATR use bid units. Rows are zero-based. Raise ValueError at the
    first invalid OHLC or timestamp row. Empty candles yield no observations.
    """
    validate_raw_candles(candles)
    values = atr(candles.high, candles.low, candles.close)
    immutable = np.frombuffer(values.tobytes(), dtype=values.dtype)
    return ZoneStrengthDetection(candles, immutable, _recognize(candles, immutable))


def run_zone_strength(
    candles: Candles,
    detection: ZoneStrengthDetection,
    *,
    hypothesis: str,
    config: SimConfig | None = None,
) -> ZoneStrengthRun:
    """Run H-054A@R12 or H-054B@R12 on the Candles used for detection.

    Defaults use the XAU card preset with spread and slippage in price units.
    Supply full ET costs in `config` for a registered H1 evaluation. Raise
    ValueError for a source mismatch, unsupported hypothesis or any non-cost
    config field that differs from the preset.
    """
    from engine.cards._zone_strength_policy import _run_zone_strength

    if hypothesis not in (_HYPOTHESIS, _ABSORPTION_HYPOTHESIS):
        raise ValueError(f"unsupported zone-strength hypothesis {hypothesis!r}")
    if detection.candles is not candles:
        raise ValueError(
            "zone-strength detection belongs to a different Candles instance"
        )
    preset = card_sim_config(CostModel(0.30, 0.15, 0, 0, 0, None))
    if config is None:
        return _run_zone_strength(detection, preset, hypothesis)
    for field in fields(SimConfig):
        if field.name == "costs":
            continue
        expected = getattr(preset, field.name)
        actual = getattr(config, field.name)
        if actual != expected:
            raise ValueError(
                f"{hypothesis} requires {field.name}={expected!r}, got {actual!r}"
            )
    return _run_zone_strength(detection, config, hypothesis)
