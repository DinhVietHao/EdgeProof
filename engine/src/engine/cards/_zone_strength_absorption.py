"""H-054B raw touches, first-three rejection evidence and line checks."""

from dataclasses import dataclass, field
from math import isfinite

from engine.cards._swing import _LOOKBACK, Pivot, swing_series
from engine.cards.live_zones import ZoneCandidate
from engine.data import Candles

_REJECTIONS = 3


@dataclass(frozen=True, slots=True)
class Rejection:
    """A completed touch with zero-based H-001 witnesses and bid distance."""

    touch_bar: int
    pivot: Pivot
    leg_start: int
    distance: float | None

    @property
    def history_start(self) -> int:
        """Return the first row of the lookback at the start of the pivot leg."""
        return self.leg_start - _LOOKBACK


@dataclass(frozen=True, slots=True)
class RejectionLine:
    """A line through two pivot extremes in zero-based rows and bid units."""

    second: Pivot
    third: Pivot

    def at(self, bar: int) -> float | None:
        """Return the raw line price at a row, or None for invalid geometry."""
        p2, p3 = self.second.extreme_index, self.third.extreme_index
        if p2 >= p3:
            return None
        y2, y3 = self.second.price, self.third.price
        price = y2 + (y3 - y2) * ((bar - p2) / (p3 - p2))
        return price if isfinite(price) else None


@dataclass(frozen=True, slots=True)
class LineCheck:
    """Raw close and line prices compared at a zero-based decision row."""

    bar: int
    close: float
    price: float | None

    def broken(self, *, long: bool) -> bool:
        """Return whether the bid close crossed the line in the adverse direction."""
        if self.price is None:
            return False
        return self.close < self.price if long else self.close > self.price


@dataclass(frozen=True, slots=True)
class AbsorptionEvidence:
    """Touch history, nominal arm facts and an actual cancel action, if any."""

    rejections: tuple[Rejection, ...]
    open_touch_bar: int | None
    absorbed: bool | None
    arm_atr: float | None
    line: RejectionLine | None
    arm_check: LineCheck | None
    cancel_check: LineCheck | None


@dataclass(slots=True)
class _Absorption:
    long: bool
    near: float
    far: float
    touch_bar: int | None = None
    rejections: list[Rejection] = field(default_factory=list)
    absorbed: bool | None = None
    arm_bar: int | None = None
    arm_atr: float | None = None
    line: RejectionLine | None = None
    arm_check: LineCheck | None = None
    cancel_check: LineCheck | None = None

    @classmethod
    def for_zone(cls, zone: ZoneCandidate) -> _Absorption:
        if zone.side == "long":
            return cls(True, zone.bottom, zone.top)
        return cls(False, zone.top, zone.bottom)

    def broken(self, close: float) -> bool:
        return close > self.far if self.long else close < self.far

    def observe(
        self, bar: int, reach: float, confirmed: tuple[Pivot, int] | None
    ) -> None:
        if self.absorbed is not None:
            return
        if self.touch_bar is None:
            hit = reach >= self.near if self.long else reach <= self.near
            if hit:
                self.touch_bar = bar
            return
        if confirmed is None:
            return
        pivot, leg_start = confirmed
        if (
            pivot.extreme_index < self.touch_bar
            or pivot.confirm_index <= self.touch_bar
        ):
            return
        distance = self.near - pivot.price if self.long else pivot.price - self.near
        self.rejections.append(
            Rejection(
                self.touch_bar,
                pivot,
                leg_start,
                distance if isfinite(distance) else None,
            )
        )
        self.touch_bar = None
        if len(self.rejections) == _REJECTIONS:
            self._judge(bar)

    def _judge(self, bar: int) -> None:
        first, second, third = self.rejections
        r1, r2, r3 = first.distance, second.distance, third.distance
        self.absorbed = (
            r1 is not None and r2 is not None and r3 is not None and r1 > r2 > r3
        )
        if self.absorbed:
            self.arm_bar = bar
            self.line = RejectionLine(second.pivot, third.pivot)

    def check(self, bar: int, close: float) -> LineCheck:
        assert self.line is not None
        return LineCheck(bar, close, self.line.at(bar))

    def evidence(self) -> AbsorptionEvidence:
        return AbsorptionEvidence(
            tuple(self.rejections),
            self.touch_bar,
            self.absorbed,
            self.arm_atr,
            self.line,
            self.arm_check,
            self.cancel_check,
        )


def _pivots_by_close(candles: Candles) -> dict[tuple[bool, int], tuple[Pivot, int]]:
    swing = swing_series(candles.high, candles.low, candles.close)
    # H-001 turns start the next leg on the same row that ends the prior leg.
    pivots = {p.confirm_index: (True, p) for p in swing.pivot_lows}
    pivots.update({p.confirm_index: (False, p) for p in swing.pivot_highs})
    leg = next((bar for bar, state in enumerate(swing.state) if state != 0), None)
    confirmed = {}
    for bar, (long, pivot) in sorted(pivots.items()):
        assert leg is not None
        confirmed[long, bar] = (pivot, leg)
        leg = bar
    return confirmed
