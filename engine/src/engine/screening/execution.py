"""Execute ET17 screening decisions against injected paired minutes."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import timedelta
from fractions import Fraction
from typing import Literal

from engine.screening import FEED_MINUTE_OPENS_MS, MINUTE_MS
from engine.screening.clock import is_scheduled, session_bin, session_key
from engine.screening.data import Instrument, M1Pair

THIRDS_PER_UNIT = 3
_WEEKDAYS = range(5)
_DAY = timedelta(days=1)


@dataclass(frozen=True, slots=True)
class Split:
    """Half-open bounds in UTC epoch ms for one independently flat start."""

    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        """Reject invalid or reversed bounds with ValueError."""
        if (
            type(self.start_ms) is not int
            or type(self.end_ms) is not int
            or not FEED_MINUTE_OPENS_MS.start
            <= self.start_ms
            < self.end_ms
            <= FEED_MINUTE_OPENS_MS.stop
        ):
            raise ValueError(f"invalid split bounds {self.start_ms!r}, {self.end_ms!r}")


@dataclass(frozen=True, slots=True)
class Decision:
    """A target in native-unit thirds at a UTC epoch ms weekday ET17 close."""

    timestamp_ms: int
    target_thirds: int

    def __post_init__(self) -> None:
        """Reject invalid holdings with ValueError."""
        if (
            type(self.target_thirds) is not int
            or abs(self.target_thirds) > THIRDS_PER_UNIT
        ):
            raise ValueError(f"invalid target thirds {self.target_thirds!r}")


@dataclass(frozen=True, slots=True)
class Fill:
    """One full signed delta in thirds, priced in native profit currency."""

    decision_ms: int
    timestamp_ms: int
    side: Literal["buy", "sell"]
    delta_thirds: int
    bid: Fraction
    ask: Fraction
    price: Fraction
    zero_spread: bool
    wait_ms: int

    @property
    def stressed_price(self) -> Fraction:
        """Return the execution price at twice the quoted half-spread."""
        half_spread = (self.ask - self.bid) / 2
        return (
            self.price + half_spread if self.side == "buy" else self.price - half_spread
        )


@dataclass(frozen=True, slots=True)
class Expiry:
    """An unfilled delta terminated at its deadline or at split seal, in ms."""

    decision_ms: int
    timestamp_ms: int
    delta_thirds: int
    reason: Literal["expired", "split_end"]


@dataclass(frozen=True, slots=True)
class NoOrder:
    """A UTC epoch ms decision already at its target in thirds."""

    decision_ms: int
    target_thirds: int


@dataclass(frozen=True, slots=True)
class Mark:
    """A valid paired midpoint at its minute close in UTC epoch ms."""

    close_ms: int
    price: Fraction


@dataclass(frozen=True, slots=True)
class _Boundary:
    timestamp_ms: int
    weekday: int | None
    terminal: bool


@dataclass(frozen=True, slots=True)
class ExecutionInterval:
    """Activity before a boundary and the latest valid close within the interval.

    A boundary with no weekday is a seal between ET17 checkpoints.
    """

    timestamp_ms: int
    weekday: int | None
    terminal: bool
    event: Fill | Expiry | NoOrder | None
    holding_thirds: int
    mark: Mark | None


def _boundaries(split: Split) -> Iterator[_Boundary]:
    key = session_key(split.start_ms)
    while (close_ms := session_bin(key).close_ms) < split.end_ms:
        weekday = key.weekday()
        if weekday in _WEEKDAYS:
            yield _Boundary(close_ms, weekday, False)
        key += _DAY
    weekday = key.weekday()
    scheduled = close_ms == split.end_ms and weekday in _WEEKDAYS
    yield _Boundary(split.end_ms, weekday if scheduled else None, True)


def _decisions(split: Split, decisions: Iterable[Decision]) -> Iterator[Decision]:
    previous_ms = split.start_ms - 1
    for decision in decisions:
        timestamp_ms = decision.timestamp_ms
        if (
            type(timestamp_ms) is not int
            or not previous_ms < timestamp_ms < split.end_ms
        ):
            raise ValueError(f"invalid or non-increasing decision at {timestamp_ms!r}")
        key = session_key(timestamp_ms - 1)
        if key.weekday() not in _WEEKDAYS or session_bin(key).close_ms != timestamp_ms:
            raise ValueError(
                f"decision at {timestamp_ms} must be a weekday ET17 instant"
            )
        previous_ms = timestamp_ms
        yield decision


def _scheduled_pairs(
    split: Split, instrument: Instrument, minutes: Iterable[M1Pair]
) -> Iterator[M1Pair]:
    previous_ms = FEED_MINUTE_OPENS_MS.start - 1
    for pair in minutes:
        timestamp_ms = pair.timestamp_ms
        if type(timestamp_ms) is not int or timestamp_ms >= split.end_ms:
            raise ValueError(f"invalid minute label {timestamp_ms!r} for split end")
        if timestamp_ms <= previous_ms or timestamp_ms % MINUTE_MS:
            raise ValueError(f"invalid or non-increasing minute label {timestamp_ms!r}")
        previous_ms = timestamp_ms
        if timestamp_ms >= split.start_ms and is_scheduled(instrument, timestamp_ms):
            yield pair


class _MinuteCursor:
    def __init__(self, minutes: Iterator[M1Pair]) -> None:
        self.minutes = minutes
        self.minute = next(minutes, None)

    def before(self, timestamp_ms: int) -> Iterator[M1Pair]:
        while self.minute is not None and self.minute.timestamp_ms < timestamp_ms:
            yield self.minute
            self.minute = next(self.minutes, None)


def _paired_ticks(
    pair: M1Pair, field: Literal["open_ticks", "close_ticks"]
) -> tuple[int, int] | None:
    if pair.bid is None or pair.ask is None:
        return None
    bid, ask = getattr(pair.bid.ohlc, field), getattr(pair.ask.ohlc, field)
    if type(bid) is not int or type(ask) is not int or not 0 < bid <= ask:
        return None
    return bid, ask


def _make_fill(
    decision_ms: int, timestamp_ms: int, delta: int, ticks: tuple[int, int], scale: int
) -> Fill:
    bid, ask = Fraction(ticks[0], scale), Fraction(ticks[1], scale)
    buy = delta > 0
    return Fill(
        decision_ms,
        timestamp_ms,
        "buy" if buy else "sell",
        delta,
        bid,
        ask,
        ask if buy else bid,
        bid == ask,
        timestamp_ms - decision_ms,
    )


def _observe_interval(
    boundary: _Boundary,
    pairs: Iterator[M1Pair],
    decision: Decision | None,
    holding: int,
    scale: int,
) -> ExecutionInterval:
    event: Fill | Expiry | NoOrder | None = None
    mark: Mark | None = None
    delta = decision.target_thirds - holding if decision is not None else 0
    for pair in pairs:
        if (
            decision is not None
            and delta
            and event is None
            and (opening := _paired_ticks(pair, "open_ticks")) is not None
        ):
            event = _make_fill(
                decision.timestamp_ms, pair.timestamp_ms, delta, opening, scale
            )
            holding += delta
        close_ms = pair.timestamp_ms + MINUTE_MS
        if (
            close_ms <= boundary.timestamp_ms
            and (closing := _paired_ticks(pair, "close_ticks")) is not None
        ):
            mark = Mark(close_ms, Fraction(sum(closing), 2 * scale))
    if decision is not None and event is None:
        event = (
            Expiry(
                decision.timestamp_ms,
                boundary.timestamp_ms,
                delta,
                "split_end" if boundary.terminal else "expired",
            )
            if delta
            else NoOrder(decision.timestamp_ms, holding)
        )
    return ExecutionInterval(
        boundary.timestamp_ms, boundary.weekday, boundary.terminal, event, holding, mark
    )


def execution_intervals(
    split: Split,
    instrument: Instrument,
    decisions: Iterable[Decision],
    minutes: Iterable[M1Pair],
) -> Iterator[ExecutionInterval]:
    """Yield fills, expiry or no-order events and marks at ET17 and split seal.

    Decisions and paired minute labels must each increase strictly. Raise
    ValueError for invalid labels or decisions and for any quote at or after
    split end. Minutes before split start supply neither fills nor marks.
    """
    ordered = _decisions(split, decisions)
    decision = next(ordered, None)
    quotes = _MinuteCursor(_scheduled_pairs(split, instrument, minutes))
    holding = 0
    start_ms = split.start_ms
    scale = 10**instrument.digits
    for boundary in _boundaries(split):
        # A decision at the boundary inherits the holding after this interval.
        active = (
            decision
            if decision is not None and decision.timestamp_ms == start_ms
            else None
        )
        interval = _observe_interval(
            boundary, quotes.before(boundary.timestamp_ms), active, holding, scale
        )
        holding = interval.holding_thirds
        yield interval
        if active is not None:
            decision = next(ordered, None)
        start_ms = boundary.timestamp_ms
