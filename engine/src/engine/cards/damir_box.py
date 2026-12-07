"""Shared raw-bid Damir box recognition for H-055 and H-056."""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from engine.cards._swing import Pivot, SwingSeries, swing_series
from engine.cards.inputs import available_atr, validate_raw_candles
from engine.cards.live_zones import ZoneCandidate, is_zone_blocked
from engine.data import Candles
from engine.indicators import FloatArray, atr
from engine.sim import Direction

type DamirBoxProfile = Literal["first_break", "two_close"]
type DamirBoxOrientation = Literal["rally", "drop"]
type DamirBoxEndSide = Literal["up", "down"]
type DamirBoxStatus = Literal[
    "not_quartet_valid",
    "no_atr",
    "tolerance_fail",
    "height_fail",
    "overlap_suppressed",
    "admitted",
]
type _BoxPivots = tuple[Pivot, Pivot, Pivot, Pivot]
type _TaggedPivot = tuple[DamirBoxOrientation, Pivot]
type _Quartet = tuple[_TaggedPivot, _TaggedPivot, _TaggedPivot, _TaggedPivot]
type _BoxEnd = tuple[int, DamirBoxEndSide]

# D-140 scales for the pivot pairs, box height and H-055 break buffer.
_PIVOT_TOLERANCE_ATR = 0.5
_MAX_HEIGHT_ATR = 6.0
_BREAK_BUFFER_ATR = 0.1
# D-131 partitions by side. A common tag gives both orientations one population.
_ADMISSION_SIDE: Direction = "long"


@dataclass(frozen=True, slots=True)
class DamirBoxCandidate:
    """One sliding quartet of H-001 pivots A through D and its funnel status.

    Pivots use bid price units and zero-based observed rows. The setup ID
    is the zero-based quartet ordinal, shared across profiles and prefixes.
    """

    setup_id: int
    orientation: DamirBoxOrientation
    pivots: _BoxPivots
    status: DamirBoxStatus


@dataclass(frozen=True, slots=True)
class DamirBox:
    """A box's defining candidate, bid bounds and ATR, and observed termination.

    The optional end bar is an observed zero-based row. The end side is the
    buffered break for first_break or the ending run for two_close.
    """

    candidate: DamirBoxCandidate
    atr_at_form: float
    bottom: float
    top: float
    end_bar: int | None = None
    end_side: DamirBoxEndSide | None = None

    @property
    def form_bar(self) -> int:
        """Return the zero-based row at which D confirms and the box forms."""
        return self.candidate.pivots[3].confirm_index

    @property
    def origin_bar(self) -> int:
        """Return A's zero-based extreme row."""
        return self.candidate.pivots[0].extreme_index


@dataclass(frozen=True, slots=True)
class DamirBoxDetection:
    """One profile's admitted boxes, candidate statuses, and confirmed swing counts."""

    profile: DamirBoxProfile
    boxes: tuple[DamirBox, ...]
    candidates: tuple[DamirBoxCandidate, ...]
    pivot_high_count: int
    pivot_low_count: int


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class PreparedDamirInputs:
    """Immutable raw candles, Wilder ATR in bid units, and H-001 swings."""

    candles: Candles
    atr_values: FloatArray
    swings: SwingSeries

    def __init__(self, candles: Candles) -> None:
        """Validate bid OHLC and time, then snapshot one ATR and swing series."""
        validate_raw_candles(candles)
        values = atr(candles.high, candles.low, candles.close)
        swings = swing_series(candles.high, candles.low, candles.close)
        object.__setattr__(self, "candles", candles)
        object.__setattr__(
            self, "atr_values", np.frombuffer(values.tobytes(), dtype=values.dtype)
        )
        object.__setattr__(
            self,
            "swings",
            replace(
                swings,
                state=np.frombuffer(swings.state.tobytes(), dtype=swings.state.dtype),
                outside_unchanged=np.frombuffer(
                    swings.outside_unchanged.tobytes(),
                    dtype=swings.outside_unchanged.dtype,
                ),
            ),
        )


def prepare_damir_inputs(candles: Candles) -> PreparedDamirInputs:
    """Prepare reusable Damir inputs, raising ValueError for invalid OHLC or time."""
    return PreparedDamirInputs(candles)


def _quartets(swings: SwingSeries) -> Iterator[_Quartet]:
    highs: list[_TaggedPivot] = [("rally", pivot) for pivot in swings.pivot_highs]
    lows: list[_TaggedPivot] = [("drop", pivot) for pivot in swings.pivot_lows]
    ordered = sorted(highs + lows, key=lambda item: item[1].confirm_index)
    return zip(ordered, ordered[1:], ordered[2:], ordered[3:])


def _valid_quartet(quartet: _Quartet) -> bool:
    return all(
        0 <= pivot.extreme_index <= pivot.confirm_index for _, pivot in quartet
    ) and all(
        left_kind != right_kind and left.confirm_index < right.confirm_index
        for (left_kind, left), (right_kind, right) in zip(quartet, quartet[1:])
    )


def _geometry(
    setup_id: int, quartet: _Quartet, atr_values: FloatArray
) -> tuple[DamirBoxCandidate, DamirBox | None]:
    (orientation, a), (_, b), (_, c), (_, d) = quartet
    candidate = DamirBoxCandidate(setup_id, orientation, (a, b, c, d), "admitted")
    if not _valid_quartet(quartet):
        return replace(candidate, status="not_quartet_valid"), None
    atr_at_form = available_atr(atr_values, d.confirm_index)
    if atr_at_form is None:
        return replace(candidate, status="no_atr"), None
    tolerance = _PIVOT_TOLERANCE_ATR * atr_at_form
    if abs(a.price - c.price) > tolerance or abs(b.price - d.price) > tolerance:
        return replace(candidate, status="tolerance_fail"), None
    highs, lows = (a, c), (b, d)
    if orientation == "drop":
        highs, lows = lows, highs
    top = max(highs[0].price, highs[1].price)
    bottom = min(lows[0].price, lows[1].price)
    if not atr_at_form <= top - bottom <= _MAX_HEIGHT_ATR * atr_at_form:
        return replace(candidate, status="height_fail"), None
    return candidate, DamirBox(candidate, atr_at_form, bottom, top)


def _close_side(close: float, bottom: float, top: float) -> DamirBoxEndSide | None:
    if close < bottom:
        return "down"
    if close > top:
        return "up"
    return None


def _first_break(
    box: DamirBox, closes: FloatArray, atr_values: FloatArray
) -> _BoxEnd | None:
    for row in range(box.form_bar + 1, len(closes)):
        value = available_atr(atr_values, row)
        if value is None:
            continue
        buffer = _BREAK_BUFFER_ATR * value
        side = _close_side(float(closes[row]), box.bottom - buffer, box.top + buffer)
        if side is not None:
            return row, side
    return None


def _two_close(box: DamirBox, closes: FloatArray) -> _BoxEnd | None:
    previous_side: DamirBoxEndSide | None = None
    for row in range(box.form_bar + 1, len(closes)):
        side = _close_side(float(closes[row]), box.bottom, box.top)
        if side is not None and side == previous_side:
            return row, side
        previous_side = side
    return None


def _admit(
    boxes: list[DamirBox],
    profile: DamirBoxProfile,
    closes: FloatArray,
    atr_values: FloatArray,
) -> tuple[DamirBox, ...]:
    ordered = sorted(
        boxes, key=lambda box: (box.form_bar, box.origin_bar, box.candidate.setup_id)
    )
    live: list[ZoneCandidate] = []
    admitted: list[DamirBox] = []
    for box in ordered:
        zone = ZoneCandidate(
            bottom=box.bottom,
            top=box.top,
            side=_ADMISSION_SIDE,
            form_bar=box.form_bar,
            origin_bar=box.origin_bar,
            setup_id=box.candidate.setup_id,
        )
        # Retire ends at this close before testing the new formation.
        live = [
            prior
            for prior in live
            if prior.end_bar is None or zone.form_bar < prior.end_bar
        ]
        if is_zone_blocked(zone, live):
            continue
        # The projected end matters to admission only from its own close on.
        end = (
            _first_break(box, closes, atr_values)
            if profile == "first_break"
            else _two_close(box, closes)
        )
        live.append(zone if end is None else replace(zone, end_bar=end[0]))
        admitted.append(
            box if end is None else replace(box, end_bar=end[0], end_side=end[1])
        )
    return tuple(admitted)


def detect_damir_boxes(
    candles: Candles,
    *,
    profile: DamirBoxProfile,
    prepared: PreparedDamirInputs | None = None,
) -> DamirBoxDetection:
    """Recognize one liveness population on chronological raw bid OHLC rows.

    Prices and Wilder ATR(14) use bid price units. Return boxes in formation
    order and all candidates in confirmation order, using zero-based rows.
    Raise ValueError for an invalid profile, OHLC, timestamp sequence or
    prepared inputs from a different Candles instance.
    """
    if profile not in ("first_break", "two_close"):
        raise ValueError(f"invalid Damir box profile {profile!r}")
    if prepared is None:
        prepared = prepare_damir_inputs(candles)
    if prepared.candles is not candles:
        raise ValueError("prepared Damir inputs belong to a different Candles instance")
    atr_values, swings = prepared.atr_values, prepared.swings

    candidates = []
    possible_boxes = []
    for setup_id, quartet in enumerate(_quartets(swings)):
        candidate, box = _geometry(setup_id, quartet, atr_values)
        candidates.append(candidate)
        if box is not None:
            possible_boxes.append(box)

    boxes = _admit(possible_boxes, profile, candles.close, atr_values)
    admitted_ids = {box.candidate.setup_id for box in boxes}
    funnel = tuple(
        replace(candidate, status="overlap_suppressed")
        if candidate.status == "admitted" and candidate.setup_id not in admitted_ids
        else candidate
        for candidate in candidates
    )
    return DamirBoxDetection(
        profile, boxes, funnel, len(swings.pivot_highs), len(swings.pivot_lows)
    )
