"""Immutable evidence returned by the Damir break cards."""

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
    "location_failed",
    "volume_static_failed",
    "armed",
]
type RatioBand = Literal["slow", "middle", "fast"]
type DamirPivotKind = Literal["high", "low"]
type DamirLocationReason = Literal[
    "no_closed_d1",
    "short_history",
    "atr_unavailable",
    "no_pivot",
    "outside_threshold",
    "passed",
]
type VariantReason = Literal[
    "live_box",
    "leg_history",
    "leg_size",
    "depth_failed",
    "invalid_break_leg",
    "missing_break_leg",
    "early_return",
    "ratio_failed",
    "eligibility",
    "break_exhausted",
    "window_end",
    "atr_unavailable",
    "too_few_inside",
    "invalid_order_geometry",
    "unresolved",
    "no_next_bar",
    "armed",
]
type CongestionCancel = Literal[
    "terminal",
    "adverse_terminal",
    "eligibility",
    "atr_unavailable",
    "invalid_order_geometry",
]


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
    """Execution rows, raw range, ATR and running break extreme in bid units."""

    bar: int
    next_bar: int | None
    atr: float | None
    raw_range: float
    break_extreme: float
    break_extreme_bar: int


@dataclass(frozen=True, slots=True)
class DamirBreakWindow:
    """Shared break gates and H1 control anchors, with raw bid extrema and rows."""

    last_observed_bar: int
    initiative_extreme: float | None
    initiative_passed: bool | None
    break_leg: DamirBreakLeg
    first_inside_bar: int | None
    raw_high: float | None
    raw_low: float | None
    raw_high_bar: int | None
    raw_low_bar: int | None
    control_anchors: tuple[DamirControlAnchor, ...]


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
class DamirSourceWindow(DamirRetestWindow):
    """The first execution rows attaining the observed high and low."""

    raw_high_bar: int | None
    raw_low_bar: int | None


@dataclass(frozen=True, slots=True)
class DamirRetestOrder:
    """Order and trade lifecycle joined by simulator setup ID and fill session."""

    setup_id: int
    placement: OrderEvent | None
    outcome: OrderEvent
    logical_end_bar: int | None
    order_gap_span: bool
    fill_date: date | None
    exit: OrderEvent | None
    trade_gap_span: bool | None

    @property
    def fill_year(self) -> int | None:
        """Return the year of the ET fill session for a filled order."""
        return self.fill_date.year if self.fill_date is not None else None


class _BoxSize:
    __slots__ = ()
    box: DamirBox

    @property
    def width(self) -> float:
        """Return the unrounded box width in bid price units."""
        return self.box.top - self.box.bottom

    @property
    def duration(self) -> int:
        """Return the inclusive execution row count from A's extreme to formation."""
        return self.box.form_bar - self.box.origin_bar + 1

    @property
    def size(self) -> float:
        """Return the duration-weighted width in formation ATR units."""
        return self.duration * (self.width / self.box.atr_at_form)


@dataclass(frozen=True, slots=True)
class DamirRetestRecord(_BoxSize):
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


@dataclass(frozen=True, slots=True)
class DamirLocationWitness:
    """Nearest D1 pivot and its binary64 distance from the raw H1 box range."""

    pivot_id: int
    kind: DamirPivotKind
    pivot: Pivot
    distance: float


@dataclass(frozen=True, slots=True)
class DamirLocationEvidence:
    """Closed D1 lookup, full inclusive window if present, and gate result.

    ATR and distance are in bid price units. The ending D1 row is -1 when
    none has closed. The H1 index includes any earlier witness extreme.
    """

    last_closed_bar: int
    start_bar: int | None
    atr: float | None
    reason: DamirLocationReason
    witness: DamirLocationWitness | None = None
    first_h1_index: int | None = None

    @property
    def passed(self) -> bool:
        """Return whether the location gate passed at box confirmation."""
        return self.reason == "passed"


@dataclass(frozen=True, slots=True)
class DamirLocationRecord(DamirRetestRecord):
    """H1 retest evidence with the D1 observation shared by all its touches."""

    location: DamirLocationEvidence


type DamirVolumeGateStatus = Literal[
    "passed", "comparison_failed", "mean_unavailable", "ma20_unavailable"
]
type DamirVolumeEnd = Literal[
    "early_touch",
    "midpoint",
    "window_end",
    "submission_t1",
    "resting_both_sides",
    "filled",
    "skipped_busy",
    "gap_invalid",
    "rejected",
]
type DamirVolumeCancel = Literal["midpoint", "volume_suspended"]
type DamirVolumeEpisodeEnd = DamirVolumeEnd | Literal["volume_suspended", "horizon"]


@dataclass(frozen=True, slots=True)
class DamirVolumeGate:
    """Volume in ticks over inclusive rows, compared with MA20 at the close row."""

    first_bar: int
    close_bar: int
    value: float | None
    ma20: float | None
    status: DamirVolumeGateStatus

    @property
    def passed(self) -> bool:
        """Return whether the required strict comparison passed."""
        return self.status == "passed"


@dataclass(frozen=True, slots=True)
class DamirStaticVolume:
    """A, formation and first-break comparisons, with the earliest source row."""

    leg_in: DamirVolumeGate
    base: DamirVolumeGate
    break_bar: DamirVolumeGate | None
    source_start_bar: int

    @property
    def failed(self) -> DamirVolumeGate | None:
        """Return the first failed observation in close order."""
        return next(
            (
                gate
                for gate in (self.leg_in, self.base, self.break_bar)
                if gate is not None and not gate.passed
            ),
            None,
        )

    @property
    def passed(self) -> bool:
        """Return whether all three static gates were observed and passed."""
        return self.break_bar is not None and self.failed is None


@dataclass(frozen=True, slots=True)
class DamirVolumeEpisode:
    """One submission and its terminal order join for a V logical setup.

    A re-arm links the prior suspended simulator setup ID. Pending life on the
    intent counts eligible row indices from the next row through nominal w.
    """

    logical_setup_id: int
    intent: CardIntent
    order: DamirRetestOrder
    end_reason: DamirVolumeEpisodeEnd
    rearmed_after: int | None


@dataclass(frozen=True, slots=True)
class DamirVolumeTerminal:
    """Definitive end of a V logical setup at a zero-based execution row."""

    bar: int
    reason: DamirVolumeEnd


@dataclass(frozen=True, slots=True)
class DamirVolumeRecord(DamirRetestRecord):
    """Shared Edge evidence with volume gates and the V participation history.

    Retest gate observations apply to the next row. Intent and order refer to
    the first submission, and episodes include every submission and outcome.
    no_next_bar is the final observed close of a viable arm or re-arm, if any.
    """

    volume: DamirStaticVolume
    retest_gates: tuple[DamirVolumeGate, ...]
    episodes: tuple[DamirVolumeEpisode, ...] = ()
    ineligible_touches: tuple[DamirEdgeTouch, ...] = ()
    terminal: DamirVolumeTerminal | None = None
    no_next_bar: int | None = None

    @property
    def logical_setup_id(self) -> int:
        """Return the box ID shared by all its simulator episodes."""
        return self.box.candidate.setup_id

    @property
    def orders(self) -> tuple[DamirRetestOrder, ...]:
        """Return all terminal order joins in submission order."""
        return tuple(episode.order for episode in self.episodes)


@dataclass(frozen=True, slots=True)
class DamirVariantLevel:
    """An arm or replacement at an H1 close, in exact and executable prices."""

    bar: int
    entry: float | None
    stop: float
    rounded_entry: float | None
    rounded_stop: float
    life: int | None


@dataclass(frozen=True, slots=True)
class DamirCongestionRecord:
    """Inside rows, congestion gate, observed run end, and actual order actions."""

    first_inside_bar: int
    last_inside_bar: int
    confirmation_bar: int | None
    ratio: float | None
    reason: VariantReason
    terminal_bar: int | None
    terminal_reason: Literal["terminal", "adverse_terminal", "eligibility"] | None
    adverse_crossing: bool
    levels: tuple[DamirVariantLevel, ...] = ()
    cancel_reason: CongestionCancel | None = None
    intent: CardIntent | None = None
    order: DamirRetestOrder | None = None


@dataclass(frozen=True, slots=True)
class DamirReturnRecord:
    """First inside-box close, ratio, next-open level and its order lifecycle."""

    bar: int
    ratio: float | None
    reason: VariantReason
    level: DamirVariantLevel | None = None
    intent: CardIntent | None = None
    order: DamirRetestOrder | None = None


@dataclass(frozen=True, slots=True)
class DamirVariantRecord(_BoxSize):
    """Box facts and opportunities for one C or R replay, with H1 gap bounds."""

    box: DamirBox
    leg_in: DamirLegIn
    first_break: DamirBreak | None
    window: DamirBreakWindow | None
    reason: VariantReason
    decision_bar: int | None
    leg_in_free_eligible: bool
    congestions: tuple[DamirCongestionRecord, ...]
    eligibility_end_bar: int | None
    first_return: DamirReturnRecord | None
    gap_start_bar: int
    gap_end_bar: int
    gap_span: bool

    @property
    def orders(self) -> tuple[DamirRetestOrder, ...]:
        """Return all order joins, including any earlier untouched congestions."""
        if self.first_return is not None and self.first_return.order is not None:
            return (self.first_return.order,)
        return tuple(run.order for run in self.congestions if run.order is not None)


@dataclass(frozen=True, slots=True)
class DamirRetestGapExcluded:
    """Run evidence filtered by each record's own outage flag."""

    setups: tuple[DamirRetestRecord | DamirVariantRecord, ...]
    orders: tuple[DamirRetestOrder, ...]
    trades: tuple[TradeRecord[CardIntent] | OpenPosition[CardIntent], ...]
