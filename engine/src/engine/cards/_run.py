"""Execute batch-1 card signals with per-card setup lifecycles."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from engine.cards._types import Batch1Signals, Card, CardSignal, Zone
from engine.clock import build_h4, session_dates_at
from engine.data import Candles
from engine.indicators import FloatArray
from engine.sim import (
    CostModel,
    Direction,
    LotRules,
    OrderEvent,
    Policy,
    SimConfig,
    SimResult,
    StopIntent,
    run_policy,
)

_CONTRACT_SIZE = 100
_XAU_PRICE_DIGITS = 2
_START_BALANCE = 10_000
_RISK_FRACTION = 0.01
_TARGET_MULTIPLE = 2
_ZONE_FILL_LIMIT = 3
_ANNUAL_LONG_SWAP = 0.075
_DAYS_PER_YEAR = 365
_DAYS_PER_WEEK = 7
_WEDNESDAY = np.datetime64("1970-01-07", "D")
_WEDNESDAY_NIGHTS = 3
_VERSION = "@R11"

type _ZoneGeneration = tuple[int, bool]


@dataclass(frozen=True, slots=True)
class CardTrade:
    """Tag a fill by zero-based submission and bar indices and its ET session date.

    Setup IDs identify a zone or a pullback pattern when the card has one.
    The trade year is the calendar year of the fill's session date.
    """

    trade_id: int
    card: Card
    version: str
    side: Direction
    setup_id: int | None
    signal_bar: int
    fill_bar: int
    trade_date: date
    trade_year: int


@dataclass(frozen=True, slots=True)
class CardRunCounters:
    """Count raw signals, policy decisions, order events and discarded positions."""

    signals: int
    dropped_l1: int
    dropped_l2: int
    dropped_l3: int
    both_sides: int
    no_next_bar: int
    placed: int
    skipped_busy: int
    filled: int
    expired: int
    rejected: int
    closed_tp: int
    closed_sl: int
    open_discarded: int


@dataclass(frozen=True, slots=True)
class CardRun:
    """Hold a simulator result, one tag record per fill and lifecycle counters."""

    sim: SimResult[StopIntent]
    trades: tuple[CardTrade, ...]
    counters: CardRunCounters


def card_costs(candles: Candles, session_dates: NDArray[np.datetime64]) -> CostModel:
    """Build D-089 costs from bid closes and per-candle ET dates from build_h4.

    Spread and slippage are in price units. Swap is in account units per lot.
    Raise ValueError for invalid date shape, dtype, NaT or invalid costs.
    """
    if session_dates.shape != candles.close.shape:
        raise ValueError(f"session date shape {session_dates.shape} must match candles")
    if (
        session_dates.dtype != np.dtype("datetime64[D]")
        or np.isnat(session_dates).any()
    ):
        raise ValueError("expected ET session dates as datetime64[D] with no NaT")

    rollover = np.zeros(len(candles.ts), dtype=np.bool_)
    rollover[:-1] = session_dates[:-1] != session_dates[1:]
    days_since_wednesday = (session_dates[rollover] - _WEDNESDAY).astype(np.int64)
    nights = np.where(days_since_wednesday % _DAYS_PER_WEEK == 0, _WEDNESDAY_NIGHTS, 1)
    swap = np.zeros(len(candles.ts), dtype=np.float64)
    swap[rollover] = (
        -(_ANNUAL_LONG_SWAP * candles.close[rollover] * _CONTRACT_SIZE / _DAYS_PER_YEAR)
        * nights
    )
    return CostModel(0.30, 0.15, 0, swap, 0, rollover)


def card_sim_config(costs: CostModel) -> SimConfig:
    """Return the XAU card preset with the R12 price grid and supplied costs."""
    return SimConfig(
        start_balance=_START_BALANCE,
        contract_size=_CONTRACT_SIZE,
        start_bar=0,
        max_hold_bars=None,
        max_pending_bars=1,
        breakeven_atr_multiple=0,
        market_fill="next_open",
        gap_fill="at_open",
        costs=costs,
        lots=LotRules(
            min_lot=0.01, lot_step=0.01, max_lot=None, partial_below_min="allow"
        ),
        max_open=1,
        end_of_data="discard",
        sizing_balance=_START_BALANCE,
        stop_on_ruin=False,
        digits=_XAU_PRICE_DIGITS,
    )


def _matches_preset_value(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if is_dataclass(expected) and not isinstance(expected, type):
        return all(
            _matches_preset_value(
                getattr(actual, field.name), getattr(expected, field.name)
            )
            for field in fields(expected)
        )
    return actual == expected


def _resolve_card_sim_config(config: SimConfig | None, run_name: str) -> SimConfig:
    """Return the default preset or the supplied config with its costs intact.

    Raise ValueError naming the run and the first non-cost field in SimConfig
    declaration order whose type or value differs from the card preset.
    """
    if config is None:
        return card_sim_config(CostModel(0.30, 0.15, 0, 0, 0, None))
    preset = card_sim_config(config.costs)
    for field in fields(SimConfig):
        if field.name == "costs":
            continue
        expected = getattr(preset, field.name)
        actual = getattr(config, field.name)
        if not _matches_preset_value(actual, expected):
            raise ValueError(
                f"{run_name} requires {field.name}={expected!r}, got {actual!r}"
            )
    return config


@dataclass(frozen=True, slots=True)
class _Selection:
    signal: CardSignal
    setup_id: int | None

    def intent(self) -> StopIntent:
        return StopIntent(
            self.signal.signal_index,
            self.signal.side,
            self.signal.entry_bid,
            self.signal.sl_bid,
            _TARGET_MULTIPLE,
            _RISK_FRACTION,
        )


def _signal_generation(signal: CardSignal) -> _ZoneGeneration:
    # Detection retains the selected zone's generation as of the signal bar.
    return signal.setup_ids[0], "flipped" in signal.tags


def _parent_generation(zone: Zone, bar: int) -> _ZoneGeneration:
    # Zone history stores the latest breakout. A flip on the merge bar is
    # effective because detection advances the parents before forming the union.
    flipped = (
        zone.flipped and zone.breakout_index is not None and zone.breakout_index <= bar
    )
    return zone.zone_id, flipped


class _ZoneFills:
    def __init__(self, zones: Sequence[Zone]) -> None:
        self._zones = {zone.zone_id: zone for zone in zones}
        self._merges: dict[int, list[Zone]] = defaultdict(list)
        for zone in zones:
            if zone.parent_ids:
                self._merges[zone.fixed_index].append(zone)
        self._counts: Counter[_ZoneGeneration] = Counter()

    def inherit(self, bar: int) -> None:
        for zone in self._merges.get(bar, ()):
            self._counts[zone.zone_id, False] = sum(
                self._counts[_parent_generation(self._zones[parent], bar)]
                for parent in zone.parent_ids
            )

    def record(self, signal: CardSignal) -> None:
        self._counts[_signal_generation(signal)] += 1

    def available(self, signal: CardSignal) -> bool:
        return self._counts[_signal_generation(signal)] < _ZONE_FILL_LIMIT


class _CardPolicy(Policy[StopIntent]):
    def __init__(
        self,
        card: Card,
        signals: Sequence[CardSignal],
        zones: Sequence[Zone] | None,
        length: int,
    ) -> None:
        self._card = card
        self._zone_fills = _ZoneFills(zones) if zones is not None else None
        self.signal_count = len(signals)
        self._used_patterns: set[int] = set()
        self._signals: dict[int, list[CardSignal]] = defaultdict(list)
        for signal in signals:
            if not 0 <= signal.signal_index < length:
                raise ValueError(
                    f"card signal index {signal.signal_index} outside candles"
                )
            self._signals[signal.signal_index].append(signal)
        self.no_next_bar = len(self._signals.pop(length - 1, ()))
        self.submissions: list[_Selection] = []
        self.dropped_l1 = self.dropped_l2 = self.dropped_l3 = self.both_sides = 0

    def _consume(self, events: Sequence[OrderEvent]) -> None:
        for event in events:
            if event.kind == "filled":
                self._record_fill(self.submissions[event.intent_index])
            elif (
                self._card == "H-044B"
                and event.kind == "closed"
                and event.reason == "tp"
            ):
                self._use_pattern(self.submissions[event.intent_index])

    def _record_fill(self, selection: _Selection) -> None:
        if self._zone_fills is not None:
            self._zone_fills.record(selection.signal)
        elif self._card == "H-044A":
            self._use_pattern(selection)

    def _use_pattern(self, selection: _Selection) -> None:
        assert selection.setup_id is not None
        self._used_patterns.add(selection.setup_id)

    def _select(self, signal: CardSignal) -> _Selection | None:
        if self._zone_fills is not None:
            if self._zone_fills.available(signal):
                return _Selection(signal, signal.setup_ids[0])
            self.dropped_l1 += 1
            return None
        if self._card in ("H-041", "H-042", "H-043"):
            return _Selection(signal, None)
        for pattern in signal.setup_ids:
            if pattern not in self._used_patterns:
                return _Selection(signal, pattern)
        if self._card == "H-044A":
            self.dropped_l2 += 1
        else:
            self.dropped_l3 += 1
        return None

    def on_bar(self, bar: int, events: Sequence[OrderEvent]) -> Sequence[StopIntent]:
        """Consume events in order and return the surviving stop intent, if any."""
        self._consume(events)
        if self._zone_fills is not None:
            self._zone_fills.inherit(bar)
        allowed = [
            selection
            for signal in self._signals.get(bar, ())
            if (selection := self._select(signal)) is not None
        ]
        if not allowed:
            return ()
        if len(allowed) > 1:
            self.both_sides += 1
            return ()
        selection = allowed[0]
        self.submissions.append(selection)
        return (selection.intent(),)

    def placed_signals(self, events: Sequence[OrderEvent]) -> tuple[CardSignal, ...]:
        """Return the original candidates for placements, in submission order."""
        return tuple(
            self.submissions[event.intent_index].signal
            for event in events
            if event.kind == "placed"
        )


def _trade_tags(
    events: Sequence[OrderEvent],
    submissions: Sequence[_Selection],
    session_dates: NDArray[np.datetime64],
) -> tuple[CardTrade, ...]:
    fills = [event for event in events if event.kind == "filled"]
    indices = np.array([event.bar for event in fills], dtype=np.intp)
    dates = session_dates_at(session_dates, indices)
    trades = []
    for fill, session_date in zip(fills, dates, strict=True):
        selection = submissions[fill.intent_index]
        signal = selection.signal
        trade_date = date.fromisoformat(str(session_date))
        trades.append(
            CardTrade(
                fill.intent_index,
                signal.card,
                _VERSION,
                signal.side,
                selection.setup_id,
                signal.signal_index,
                fill.bar,
                trade_date,
                trade_date.year,
            )
        )
    return tuple(trades)


def _summarize(
    sim: SimResult[StopIntent], policy: _CardPolicy, signal_count: int
) -> CardRunCounters:
    events = Counter(event.kind for event in sim.events)
    closes = Counter(event.reason for event in sim.events if event.kind == "closed")
    return CardRunCounters(
        signals=signal_count,
        dropped_l1=policy.dropped_l1,
        dropped_l2=policy.dropped_l2,
        dropped_l3=policy.dropped_l3,
        both_sides=policy.both_sides,
        no_next_bar=policy.no_next_bar,
        placed=events["placed"],
        skipped_busy=events["skipped_busy"],
        filled=events["filled"],
        expired=events["expired"],
        rejected=events["rejected"],
        closed_tp=closes["tp"],
        closed_sl=closes["sl"],
        open_discarded=len(sim.open_at_end),
    )


def run_card(
    card: Card,
    candles: Candles,
    signals: Batch1Signals,
    atr: FloatArray,
    config: SimConfig,
) -> CardRun:
    """Run one card with a fresh lifecycle over the batch's H1 bid candles.

    Supply the candle-only batch and same-length ATR in price units. Return the
    simulator result, fill tags and counters. Raise ValueError for invalid
    clock labels, simulation inputs or out-of-range signal indices.
    """
    candidates = signals.signals[card]
    zones = signals.zones if card == "H-042" else None
    policy = _CardPolicy(card, candidates, zones, len(candles.ts))
    dates = build_h4(candles).session_dates
    return _run_card_policy(candles, policy, atr, config, dates)


def _run_card_policy(
    candles: Candles,
    policy: _CardPolicy,
    atr: FloatArray,
    config: SimConfig,
    dates: NDArray[np.datetime64],
) -> CardRun:
    sim = run_policy(candles, policy, atr, config)
    return CardRun(
        sim,
        _trade_tags(sim.events, policy.submissions, dates),
        _summarize(sim, policy, policy.signal_count),
    )
