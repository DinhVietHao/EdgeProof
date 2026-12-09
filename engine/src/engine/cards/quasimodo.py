"""D-133 Quasimodo observations and CardIntent runs on raw bid candles."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from engine.cards._run import _resolve_card_sim_config
from engine.cards._swing import Pivot, SwingSeries, swing_series
from engine.cards._types import FloatArray
from engine.cards.engulfing import EngulfingCluster, _EngulfingBars
from engine.cards.inputs import available_atr, validate_raw_candles
from engine.data import Candles
from engine.indicators import atr
from engine.sim import (
    CardIntent,
    Direction,
    OrderEvent,
    ReplaceOrder,
    SimConfig,
    SimResult,
)

type Strength = Literal["strong", "weak", "unknown"]
type Hypothesis = Literal["base", "H-045@R12", "H-045B@R12", "H-045D@R12", "H-045E@R12"]

_BAND_ATR = 0.25
_WIDTH_ATR = 0.5
_FTR_UPPER_SHARE = 0.5
_FAKEOUT_ATR = 0.1
_ZONE_LIFE = 50


@dataclass(frozen=True, slots=True)
class QuasimodoBreak:
    """First raw break, its witness price and close of visibility.

    FTR holds either a passing witness or an unresolved ATR row. The clean
    break is None when it needs unavailable ATR.
    """

    bar: int
    visible_bar: int
    extreme: float
    clean: bool | None
    ftr_bar: int | None
    ftr_missing_atr_bar: int | None


@dataclass(frozen=True, slots=True)
class QuasimodoCluster:
    """First decisive pair and its strength, with zero-based visibility closes.

    Width is None when the pair needs unavailable ATR. Strength is unknown
    when the follow-through row or its required ATR is unavailable.
    """

    pair: EngulfingCluster
    visible_bar: int
    width_valid: bool | None
    strength: Strength
    strength_bar: int | None


@dataclass(frozen=True, slots=True)
class QuasimodoFakeout:
    """Confirmed fakeout pivot in bid units, or a pivot needing unavailable ATR."""

    pivot: Pivot
    atr_available: bool


@dataclass(frozen=True, slots=True)
class QuasimodoPattern:
    """One consecutive H-001 triple and its stamped detection evidence.

    The card ID is the HH confirmation row. Pivots and bounds are in raw
    bid units for either side. Break and return rows are raw observation rows
    and are available to the card no earlier than HH confirmation.
    """

    side: Direction
    shoulder: Pivot
    trough: Pivot
    head: Pivot
    completion: QuasimodoBreak | None
    cluster: QuasimodoCluster | None
    structure_break_bar: int | None
    freshness_break_bar: int | None
    fakeout: QuasimodoFakeout | None

    @property
    def card_id(self) -> int:
        """Return the stable ID, the zero-based head confirmation row."""
        return self.head.confirm_index

    @property
    def qml(self) -> float:
        """Return H (the shoulder price) in raw bid units."""
        return self.shoulder.price

    @property
    def flip_level(self) -> float:
        """Return F = L in raw bid units."""
        return self.trough.price

    @property
    def earliest_bar(self) -> int:
        """Return the earliest defining zero-based row."""
        return self.shoulder.extreme_index


@dataclass(frozen=True, slots=True)
class QuasimodoDetection:
    """Immutable observations, including incomplete QMs and unconfirmed clusters.

    ATR is in price units, and all pivot indices are zero-based. Detection
    belongs to the source Candles instance.
    """

    candles: Candles
    atr_values: FloatArray
    patterns: tuple[QuasimodoPattern, ...]
    pivots: tuple[tuple[Direction, Pivot], ...]


@dataclass(frozen=True, slots=True)
class QuasimodoRecord:
    """Lifecycle of one triple for one hypothesis, with zero-based close indices.

    The intent holds exact bid-derived levels submitted to the simulator.
    Observations retain their own visibility closes. A decision with no
    decision_bar is still awaiting evidence at the data horizon.
    Fakeouts and swings are in confirmation order, with touch-row
    confirmations excluded. A fakeout with unavailable ATR is unknown.
    """

    pattern: QuasimodoPattern
    hypothesis: Hypothesis
    eligible: bool
    reason: str | None
    decision_bar: int | None
    form_bar: int | None
    end_bar: int | None
    end_reason: str | None
    arm_bar: int | None
    fakeouts_at_arm: tuple[QuasimodoFakeout, ...]
    fakeouts_before_touch: tuple[QuasimodoFakeout, ...]
    post_completion_swings: tuple[tuple[Direction, Pivot], ...]
    intent: CardIntent | None
    events: tuple[OrderEvent, ...]


@dataclass(frozen=True, slots=True)
class QuasimodoFlipReadiness:
    """B readiness and first raw return, using zero-based observation rows."""

    bar: int | None
    raw_return_bar: int | None
    raw_return_visible_bar: int | None


@dataclass(frozen=True, slots=True)
class QuasimodoFlipGeometry:
    """B arm ATR and initial unrounded levels in bid units.

    Target row is the first row at the initial extreme. Stop and target
    failures are independent. A missing stop ATR leaves the stop unknown.
    """

    stop_atr_bar: int
    stop_atr: float | None
    stop_price: float | None
    target_price: float
    target_bar: int
    invalid_stop: bool
    invalid_target: bool


@dataclass(frozen=True, slots=True)
class QuasimodoFlipEvidence:
    """B-only evidence, with exact actions and the last submitted raw target."""

    readiness: QuasimodoFlipReadiness
    geometry: QuasimodoFlipGeometry | None
    replacements: tuple[ReplaceOrder, ...]
    target_price: float | None
    target_bar: int | None


@dataclass(frozen=True, slots=True)
class _VariantRecord[Evidence](QuasimodoRecord):
    """Versioned variant evidence and the first placed-order terminal event."""

    evidence: Evidence
    terminal: OrderEvent | None


@dataclass(frozen=True, slots=True)
class QuasimodoVariantRecord(_VariantRecord[QuasimodoFlipEvidence]):
    """H-045B readiness, target changes and first terminal event."""


@dataclass(frozen=True, slots=True)
class QuasimodoPriorHighs:
    """D lookback bounds and same-kind pivot witnesses in raw bid units.

    Rows are zero-based. A full window extends gap provenance to its start
    when it precedes the shoulder. Matches are unknown when no band was tested.
    """

    window_start: int
    window_end: int
    full_window: bool
    atr_bar: int
    atr_value: float | None
    candidates: tuple[Pivot, ...]
    matches: tuple[Pivot, ...] | None
    gap_start_bar: int


@dataclass(frozen=True, slots=True)
class QuasimodoPriorHighRecord(_VariantRecord[QuasimodoPriorHighs]):
    """H-045D lookback evidence and first placed-order terminal event."""


@dataclass(frozen=True, slots=True)
class QuasimodoTrigger:
    """E's first potentially decisive close and preceding fakeout evidence.

    The row and anchors use zero-based indices. Close and ATR are in bid price
    units. Unknown anchors are the candidates newer than the latest known one.
    """

    bar: int
    close: float
    atr_value: float | None
    latest_known: QuasimodoFakeout | None
    unknown_anchors: tuple[QuasimodoFakeout, ...]

    @property
    def anchor(self) -> QuasimodoFakeout | None:
        """Return a uniquely known latest preceding fakeout, if available."""
        return None if self.unknown_anchors else self.latest_known


@dataclass(frozen=True, slots=True)
class QuasimodoFakeoutBreakEvidence:
    """E trigger, raw freshness veto row and the executable first return."""

    trigger: QuasimodoTrigger | None
    freshness_veto_bar: int | None
    use_up: OrderEvent | None


@dataclass(frozen=True, slots=True)
class QuasimodoFakeoutBreakRecord(_VariantRecord[QuasimodoFakeoutBreakEvidence]):
    """H-045E trigger evidence and first placed-order terminal event."""


@dataclass(frozen=True, slots=True)
class QuasimodoRun:
    """Ordered card records and simulator result for one hypothesis."""

    hypothesis: Hypothesis
    records: tuple[QuasimodoRecord, ...]
    sim: SimResult[CardIntent]


def _merge_pivots(swing: SwingSeries) -> tuple[tuple[Direction, Pivot], ...]:
    highs: list[tuple[Direction, Pivot]] = [("short", p) for p in swing.pivot_highs]
    lows: list[tuple[Direction, Pivot]] = [("long", p) for p in swing.pivot_lows]
    merged = sorted(highs + lows, key=lambda item: item[1].confirm_index)
    for (kind, pivot), (next_kind, next_pivot) in zip(merged, merged[1:]):
        if kind == next_kind or pivot.confirm_index == next_pivot.confirm_index:
            raise ValueError(
                f"invalid pivot sequence at row {next_pivot.confirm_index}"
            )
    return tuple(merged)


def _first_true(mask: NDArray[np.bool_], start: int) -> int | None:
    # argmax finds the first true without allocating an index for every hit.
    if not mask.size:
        return None
    offset = int(mask.argmax())
    return start + offset if mask[offset] else None


def _overlaps_band(pair: EngulfingCluster, shoulder: float, value: float) -> bool:
    bottom, top = pair._sell_bounds()
    return (
        bottom <= shoulder + _BAND_ATR * value and shoulder - _BAND_ATR * value <= top
    )


def _fakeout_at_pivot(
    pivot: Pivot,
    sell_close: float,
    sell_level: float,
    sign: int,
    atr_values: FloatArray,
) -> QuasimodoFakeout | None:
    if sell_close >= sell_level:
        return None
    value = available_atr(atr_values, pivot.extreme_index)
    if value is None:
        return QuasimodoFakeout(pivot, False)
    high = sign * pivot.price
    band = _FAKEOUT_ATR * value
    if sell_level - band <= high <= sell_level + band:
        return QuasimodoFakeout(pivot, True)
    return None


@dataclass(frozen=True, slots=True)
class _Pair:
    geometry: EngulfingCluster
    atr_value: float | None


@dataclass(frozen=True, slots=True)
class _SideObservations:
    bars: _EngulfingBars
    pair_rows: tuple[int, ...]
    pairs: tuple[_Pair, ...]
    pivots: tuple[Pivot, ...]
    confirmations: tuple[int, ...]

    @property
    def sign(self) -> int:
        return 1 if self.bars.side == "short" else -1

    def _first_cluster(
        self, head: Pivot, shoulder: float, b: int | None
    ) -> QuasimodoCluster | None:
        first = bisect_left(self.pair_rows, head.extreme_index + 2)
        last = len(self.pairs) if b is None else bisect_right(self.pair_rows, b)
        for index in range(first, last):
            pair = self.pairs[index]
            c2 = pair.geometry.c2_bar
            # A missing ATR could qualify only if overlap is feasible while
            # the unknown ATR is at most the Marubozu range.
            value = pair.atr_value
            band_atr = value if value is not None else float(self.bars.prices.span[c2])
            if _overlaps_band(pair.geometry, shoulder, band_atr):
                return self._cluster_evidence(head.confirm_index, pair)
        return None

    def _cluster_evidence(self, k: int, pair: _Pair) -> QuasimodoCluster:
        geometry = pair.geometry
        visible = max(k, geometry.c2_bar)
        width = geometry.top - geometry.bottom
        value = pair.atr_value
        width_valid = None if value is None else width <= _WIDTH_ATR * value
        f = geometry.follow_bar
        if f >= len(self.bars.atr_values):
            return QuasimodoCluster(geometry, visible, width_valid, "unknown", None)
        follow = self.bars.marubozu(f)
        strength: Strength = (
            "unknown" if follow is None else "strong" if follow else "weak"
        )
        return QuasimodoCluster(geometry, visible, width_valid, strength, max(k, f))

    def _ftr(
        self, start: int, b: int, shoulder: float
    ) -> tuple[int | None, int | None]:
        prices = self.bars.prices
        high = prices.high[start:b]
        upper = high - np.maximum(prices.open[start:b], prices.close[start:b])
        span = prices.span[start:b]
        missing = None
        for offset in np.flatnonzero((span > 0) & (upper >= _FTR_UPPER_SHARE * span)):
            row = start + int(offset)
            value = available_atr(self.bars.atr_values, row)
            if value is not None and prices.high[row] >= shoulder - _BAND_ATR * value:
                return row, None
            if value is None and missing is None:
                missing = row
        return None, missing

    def _completion(
        self, start: int, k: int, level: float, qml: float
    ) -> QuasimodoBreak | None:
        prices = self.bars.prices
        b = _first_true(prices.low[start:] < level, start)
        if b is None:
            return None
        clean: bool | None = False
        if prices.open[b] > level and prices.close[b] < level:
            clean = self.bars.marubozu(b)
        ftr, missing = self._ftr(start, b, qml)
        return QuasimodoBreak(
            b, max(k, b), float(self.sign * prices.low[b]), clean, ftr, missing
        )

    def _fakeout(
        self, completion: QuasimodoBreak, level: float
    ) -> QuasimodoFakeout | None:
        first = bisect_right(self.confirmations, completion.bar)
        stop = bisect_right(self.confirmations, completion.bar + _ZONE_LIFE)
        for index in range(first, stop):
            pivot = self.pivots[index]
            p = pivot.extreme_index
            if p <= completion.bar:
                continue
            evidence = _fakeout_at_pivot(
                pivot, self.bars.prices.close[p], level, self.sign, self.bars.atr_values
            )
            if evidence is not None:
                return evidence
        return None

    def pattern(self, shoulder: Pivot, trough: Pivot, head: Pivot) -> QuasimodoPattern:
        first = head.extreme_index + 1
        qml, level = self.sign * shoulder.price, self.sign * trough.price
        completion = self._completion(first, head.confirm_index, level, qml)
        cluster = self._first_cluster(head, qml, completion.bar if completion else None)
        high = self.bars.prices.high
        structure = _first_true(high[first:] > self.sign * head.price, first)
        freshness = None
        if cluster is not None:
            after_follow = cluster.pair.follow_bar + 1
            bottom, _ = cluster.pair._sell_bounds()
            freshness = _first_true(high[after_follow:] >= bottom, after_follow)
        fakeout = self._fakeout(completion, level) if completion is not None else None
        return QuasimodoPattern(
            self.bars.side,
            shoulder,
            trough,
            head,
            completion,
            cluster,
            structure,
            freshness,
            fakeout,
        )


def _side_observations(
    bars: _EngulfingBars, pivots: tuple[tuple[Direction, Pivot], ...]
) -> _SideObservations:
    pairs: list[_Pair] = []
    for index in bars.possible_pair_rows():
        row = int(index)
        value = available_atr(bars.atr_values, row)
        if value is None or bars.prices.span[row] >= value:
            pairs.append(_Pair(bars.geometry(row), value))
    same_side = tuple(pivot for side, pivot in pivots if side == bars.side)
    return _SideObservations(
        bars,
        tuple(pair.geometry.c2_bar for pair in pairs),
        tuple(pairs),
        same_side,
        tuple(pivot.confirm_index for pivot in same_side),
    )


def _patterns(
    candles: Candles,
    atr_values: FloatArray,
    pivots: tuple[tuple[Direction, Pivot], ...],
) -> tuple[QuasimodoPattern, ...]:
    observations = {
        side: _side_observations(
            _EngulfingBars.from_candles(candles, side, atr_values), pivots
        )
        for side in ("short", "long")
    }
    patterns = []
    for (_, shoulder), (_, trough), (side, head) in zip(pivots, pivots[1:], pivots[2:]):
        evidence = observations[side]
        if evidence.sign * head.price > evidence.sign * shoulder.price:
            patterns.append(evidence.pattern(shoulder, trough, head))
    return tuple(patterns)


def detect_quasimodo(candles: Candles) -> QuasimodoDetection:
    """Detect both sides on chronological raw bid Candles, ignoring volume.

    Return per-triple evidence, including weak and cluster-free QMs. All rows
    are zero-based observed rows and prices and ATR are in bid price units.
    Raise ValueError naming the row for invalid OHLC or timestamps.
    """
    validate_raw_candles(candles)
    swings = swing_series(candles.high, candles.low, candles.close)
    pivots = _merge_pivots(swings)
    values = atr(candles.high, candles.low, candles.close)
    atr_values = np.frombuffer(values.tobytes(), dtype=values.dtype)
    return QuasimodoDetection(
        candles, atr_values, _patterns(candles, atr_values, pivots), pivots
    )


def run_quasimodo(
    candles: Candles,
    detection: QuasimodoDetection,
    *,
    hypothesis: str,
    config: SimConfig | None = None,
) -> QuasimodoRun:
    """Run one hypothesis on the raw bid Candles used to produce detection.

    With no config use the XAU grid, spread 0.30, slippage 0.15, fixed
    10,000 sizing balance and 1% risk. Pass a card config to supply run costs.
    Raise ValueError for a mismatched source, an unsupported hypothesis or
    any non-cost config field that differs from the preset.
    """
    from engine.cards._quasimodo_policy import _run_quasimodo

    if hypothesis not in (
        "base",
        "H-045@R12",
        "H-045B@R12",
        "H-045D@R12",
        "H-045E@R12",
    ):
        raise ValueError(f"unsupported Quasimodo hypothesis {hypothesis!r}")
    if detection.candles is not candles:
        raise ValueError("Quasimodo detection belongs to a different Candles instance")
    resolved = _resolve_card_sim_config(config, f"Quasimodo {hypothesis}")
    return _run_quasimodo(detection, cast(Hypothesis, hypothesis), resolved)
