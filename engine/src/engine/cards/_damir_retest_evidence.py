"""Immutable H1 evidence returned by the Damir edge-retest cards."""

from dataclasses import dataclass
from datetime import date
from typing import Literal

from engine.cards._swing import Pivot
from engine.cards.damir_box import DamirBox, DamirBoxEndSide
from engine.sim import CardIntent, Direction, OpenPosition, OrderEvent, TradeRecord

type RetestReason = Literal[
    "live_box",
    "wrong_side",
    "leg_history",
    "leg_size",
    "early_touch",
    "midpoint",
    "depth_failed",
    "invalid_break_leg",
    "missing_break_leg",
    "window_end",
    "invalid_order_geometry",
    "unresolved",
    "no_next_bar",
    "armed",
]
type RatioBand = Literal["slow", "middle", "fast"]


@dataclass(frozen=True, slots=True)
class DamirLegIn:
    """Ten-row leg-in window ending at A's extreme, in raw bid price units."""

    start_bar: int | None
    extreme: float | None
    distance: float | None
    atr: float | None
    passed: bool | None


@dataclass(frozen=True, slots=True)
class DamirBreak:
    """First break row, raw break close and ATR, and executable direction."""

    bar: int
    side: DamirBoxEndSide
    direction: Direction
    close: float
    atr: float
    window_end: int
    side_eligible: bool


@dataclass(frozen=True, slots=True)
class DamirBreakLeg:
    """Pinned confirmations and signed break speed in bid price units per row."""

    start: Pivot | None
    end: Pivot | None
    speed: float | None


@dataclass(frozen=True, slots=True)
class DamirEdgeTouch:
    """One executable return, including any later-known ratio and its visibility."""

    bar: int
    quote: float
    ratio: float | None
    band: RatioBand | None
    ratio_known_before_bar: bool
    initiative_known_before_bar: bool
    initiative_passed_before_bar: bool
    midpoint_clear_at_open: bool
    price_ready_at_open: bool
    race_fits: bool


@dataclass(frozen=True, slots=True)
class DamirControlAnchor:
    """H1 source rows, raw range, ATR and running break extreme in bid units."""

    bar: int
    next_bar: int | None
    atr: float | None
    raw_range: float
    break_extreme: float
    break_extreme_bar: int


@dataclass(frozen=True, slots=True)
class DamirRetestWindow:
    """Price, initiative and evidence over the observed break window."""

    last_observed_bar: int
    initiative_extreme: float | None
    initiative_passed: bool | None
    break_leg: DamirBreakLeg
    entry_level: float
    stop_level: float
    rounded_entry: float
    rounded_stop: float | None
    price_ready_bar: int | None
    first_midpoint_bar: int | None
    first_inside_bar: int | None
    raw_high: float | None
    raw_low: float | None
    touches: tuple[DamirEdgeTouch, ...]
    control_anchors: tuple[DamirControlAnchor, ...]


@dataclass(frozen=True, slots=True)
class DamirRetestOrder:
    """Order and trade lifecycle joined by simulator setup ID and H1 fill date."""

    setup_id: int
    placement: OrderEvent | None
    outcome: OrderEvent
    logical_end_bar: int | None
    order_gap_span: bool
    fill_date: date | None
    exit: OrderEvent | None
    trade_gap_span: bool | None


@dataclass(frozen=True, slots=True)
class DamirRetestRecord:
    """One card's immutable box, gates, retest evidence and optional order join."""

    box: DamirBox
    leg_in: DamirLegIn
    first_break: DamirBreak | None
    window: DamirRetestWindow | None
    reason: RetestReason
    decision_bar: int | None
    leg_in_free_eligible: bool
    early_touch_bar: int | None
    midpoint_veto_bar: int | None
    intent: CardIntent | None
    order: DamirRetestOrder | None
    gap_start_bar: int
    gap_end_bar: int
    gap_span: bool

    @property
    def width(self) -> float:
        """Return the unrounded box width in bid price units."""
        return self.box.top - self.box.bottom

    @property
    def duration(self) -> int:
        """Return the inclusive H1 row count from A's extreme to formation."""
        return self.box.form_bar - self.box.origin_bar + 1

    @property
    def size(self) -> float:
        """Return the duration-weighted width in formation ATR units."""
        return self.duration * (self.width / self.box.atr_at_form)


@dataclass(frozen=True, slots=True)
class DamirRetestGapExcluded:
    """Run evidence filtered by each record's own outage flag."""

    setups: tuple[DamirRetestRecord, ...]
    orders: tuple[DamirRetestOrder, ...]
    trades: tuple[TradeRecord[CardIntent] | OpenPosition[CardIntent], ...]
