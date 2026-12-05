"""Candle-based book-claim checks for the batch-1 cards."""

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from math import erfc, isfinite, sqrt
from typing import Literal

import numpy as np
from numpy.random import Generator, SeedSequence, default_rng

from engine.cards._congestion import _ZONE_LIFE, _congestions, _retests
from engine.cards._controls import _active_zone_bars, _anchor_lag, _trend_controls
from engine.cards._pullback import (
    _PATTERN_PRIOR_BARS,
    _failed_trend_bars,
    _starting_patterns,
)
from engine.cards._run import _CardPolicy, card_costs, card_sim_config
from engine.cards._swing import swing_series
from engine.cards._types import Card, CardSignal, Zone, _Prices, _SideBars
from engine.cards._verdict import BookClaimStatus
from engine.clock import build_h4
from engine.data import Candles
from engine.indicators import atr
from engine.sim import Direction, run_policy

_MIN_CASES = 30
_ZONE_OUTCOME_BARS = 3
_ZONE_DRAWS = 10
_ZONE_DRAW_TRIES = 100
_ZONE_GAP_ATR = 1
_TREND_WINDOW = 5
_PATTERN_WINDOW = 10

type _Outcome = Literal["success", "failure", "s5", "excluded", "dropped", "no_touch"]


@dataclass(frozen=True, slots=True)
class BookClaimCounts:
    """Count cases and outcomes for one side or both pooled sides.

    S5 is included in cases. Excluded windows, dropped draws and draws
    without a touch are outside the case denominator.
    """

    cases: int = 0
    successes: int = 0
    s5: int = 0
    excluded_past_end: int = 0
    dropped_draws: int = 0
    no_touch_draws: int = 0

    @property
    def share(self) -> float | None:
        """Return successes per case, or None for an empty population."""
        return self.successes / self.cases if self.cases else None


@dataclass(frozen=True, slots=True)
class BookClaimPopulation:
    """Report buy and sell counts, with an unweighted pool of their cases."""

    long: BookClaimCounts
    short: BookClaimCounts

    @property
    def pooled(self) -> BookClaimCounts:
        """Sum the side counts before computing the pooled share."""
        long, short = self.long, self.short
        return BookClaimCounts(
            long.cases + short.cases,
            long.successes + short.successes,
            long.s5 + short.s5,
            long.excluded_past_end + short.excluded_past_end,
            long.dropped_draws + short.dropped_draws,
            long.no_touch_draws + short.no_touch_draws,
        )


@dataclass(frozen=True, slots=True)
class BookClaimReversalSplit:
    """Split the H-043 card population by its full-reversal tag."""

    full_reversal: BookClaimPopulation
    other: BookClaimPopulation


@dataclass(frozen=True, slots=True)
class CardBookClaim:
    """Report a card's populations, one-sided z and p, and V5 input status."""

    card: Card
    primary: BookClaimPopulation
    control: BookClaimPopulation
    z: float | None
    p: float | None
    status: BookClaimStatus
    reversal_split: BookClaimReversalSplit | None = None


def _counts(outcomes: Iterable[_Outcome]) -> BookClaimCounts:
    totals = Counter(outcomes)
    return BookClaimCounts(
        totals["success"] + totals["failure"] + totals["s5"],
        totals["success"],
        totals["s5"],
        totals["excluded"],
        totals["dropped"],
        totals["no_touch"],
    )


@dataclass(frozen=True, slots=True)
class _Populations:
    primary: BookClaimPopulation
    control: BookClaimPopulation
    reversal_split: BookClaimReversalSplit | None = None


def _claim_status(
    primary: BookClaimCounts, control: BookClaimCounts
) -> BookClaimStatus:
    if min(primary.cases, control.cases) < _MIN_CASES:
        return "inconclusive"
    return (
        "pass"
        if primary.successes * control.cases > control.successes * primary.cases
        else "fail"
    )


def _two_proportion_z(
    primary: BookClaimCounts, control: BookClaimCounts
) -> tuple[float | None, float | None]:
    if not primary.cases or not control.cases:
        return None, None
    successes = primary.successes + control.successes
    total = primary.cases + control.cases
    if successes in (0, total):
        return None, None

    # Pooled two-proportion z test with the upper tail of the standard normal.
    pooled = successes / total
    complement = (total - successes) / total
    scale = sqrt(pooled * complement * (1 / primary.cases + 1 / control.cases))
    difference = primary.successes * control.cases - control.successes * primary.cases
    z = difference / (primary.cases * control.cases) / scale
    return z, erfc(z / sqrt(2)) / 2


def _breakout_outcome(prices: _Prices, index: int) -> _Outcome:
    following = index + 1
    if following >= len(prices.close):
        return "excluded"
    return "success" if prices.close[following] > prices.open[following] else "failure"


def _breakout_side(
    bars: _SideBars, congestion_ends: set[int]
) -> tuple[list[_Outcome], list[_Outcome]]:
    prices = bars.prices
    primary: list[_Outcome] = []
    control: list[_Outcome] = []
    for index in np.flatnonzero(prices.close[1:] < prices.low[:-1]) + 1:
        sample = primary if index in congestion_ends else control
        sample.append(_breakout_outcome(prices, int(index)))
    return primary, control


def _breakout_populations(long: _SideBars, short: _SideBars) -> _Populations:
    congestion_ends = {item.end for item in _congestions(long.prices)}
    buy, buy_control = _breakout_side(long, congestion_ends)
    sell, sell_control = _breakout_side(short, congestion_ends)
    return _Populations(
        BookClaimPopulation(_counts(buy), _counts(sell)),
        BookClaimPopulation(_counts(buy_control), _counts(sell_control)),
    )


@dataclass(frozen=True, slots=True)
class _Band:
    bottom: float
    top: float

    def for_side(self, side: Direction) -> _Band:
        return self if side == "long" else _Band(-self.top, -self.bottom)

    def gap(self, zone: Zone) -> float:
        return max(zone.bottom - self.top, self.bottom - zone.top, 0)


def _zone_outcome(prices: _Prices, band: _Band, breakout: int) -> _Outcome:
    end = breakout + _ZONE_LIFE
    if end >= len(prices.close):
        return "excluded"
    touches = np.flatnonzero(prices.low[breakout + 1 : end + 1] <= band.top)
    if not len(touches):
        return "no_touch"
    touch = breakout + 1 + int(touches[0])
    stop = touch + _ZONE_OUTCOME_BARS
    if stop > len(prices.close):
        return "excluded"
    # The first terminal bar decides the event even if a later bar recovers.
    for index in range(touch, stop):
        if prices.high[index] < band.bottom:
            return "failure"
        if prices.close[index] > band.top:
            return "success"
    return "failure"


@dataclass(frozen=True, slots=True)
class _ZoneEvent:
    bars: _SideBars
    band: _Band
    breakout: int

    @property
    def order(self) -> tuple[int, bool]:
        return self.breakout, self.bars.side == "short"

    def control_draws(
        self, rng: Generator, active: Mapping[int, tuple[Zone, ...]]
    ) -> Iterator[_Outcome]:
        bars, breakout = self.bars, self.breakout
        volatility = float(bars.atr[breakout])
        if not isfinite(volatility) or volatility <= 0:
            # Without a breakout ATR there is no normalized band to draw.
            for _ in range(_ZONE_DRAWS):
                yield "dropped"
            return
        width = (self.band.top - self.band.bottom) / volatility
        offset = (bars.prices.close[breakout] - self.band.top) / volatility
        state = int(bars.swing.state[breakout])
        for _ in range(_ZONE_DRAWS):
            yield _zone_draw(bars, (float(width), float(offset)), state, rng, active)


def _control_band(
    bars: _SideBars, index: int, width_atr: float, offset_atr: float
) -> _Band | None:
    volatility = float(bars.atr[index])
    if not isfinite(volatility) or volatility <= 0:
        return None
    top = float(bars.prices.close[index]) - offset_atr * volatility
    if not bars.prices.low[index] > top:
        return None
    return _Band(top - width_atr * volatility, top)


def _zone_draw(
    bars: _SideBars,
    geometry: tuple[float, float],
    state: int,
    rng: Generator,
    active: Mapping[int, tuple[Zone, ...]],
) -> _Outcome:
    upper = len(bars.atr) - _ZONE_LIFE
    for _ in range(_ZONE_DRAW_TRIES):
        index = int(rng.integers(upper))
        if bars.swing.state[index] != state:
            continue
        band = _control_band(bars, index, *geometry)
        if band is None:
            continue
        actual_band = band.for_side(bars.side)
        gap = _ZONE_GAP_ATR * bars.atr[index]
        if all(actual_band.gap(zone) >= gap for zone in active.get(index, ())):
            return _zone_outcome(bars.prices, band, index)
    return "dropped"


def _zone_events(long: _SideBars, short: _SideBars) -> list[_ZoneEvent]:
    zones, _, _ = _retests(long, short, tuple(_congestions(long.prices)))
    events = []
    for zone in zones:
        if zone.flipped or zone.breakout_index is None:
            continue
        bars = long if zone.side == "long" else short
        band = _Band(zone.bottom, zone.top).for_side(bars.side)
        events.append(_ZoneEvent(bars, band, zone.breakout_index))
    return sorted(events, key=lambda event: event.order)


def _zone_populations(
    long: _SideBars, short: _SideBars, root_seed: int
) -> _Populations:
    primary: dict[Direction, list[_Outcome]] = {"long": [], "short": []}
    control: dict[Direction, list[_Outcome]] = {"long": [], "short": []}
    eligible = []
    for event in _zone_events(long, short):
        outcome = _zone_outcome(event.bars.prices, event.band, event.breakout)
        if outcome != "no_touch":
            primary[event.bars.side].append(outcome)
        if outcome in ("success", "failure"):
            eligible.append(event)
    seeds = SeedSequence(root_seed).spawn(len(eligible))
    if eligible:
        active = dict(_active_zone_bars(long.prices))
        for event, seed in zip(eligible, seeds, strict=True):
            control[event.bars.side].extend(
                event.control_draws(default_rng(seed), active)
            )
    return _Populations(
        BookClaimPopulation(_counts(primary["long"]), _counts(primary["short"])),
        BookClaimPopulation(_counts(control["long"]), _counts(control["short"])),
    )


@dataclass(frozen=True, slots=True)
class _Race:
    start: int
    upper: float
    lower: float

    def outcome(self, prices: _Prices, window: int) -> _Outcome:
        end = self.start + window
        if end >= len(prices.close):
            return "excluded"
        # Strict hits are resolved in chronological order, with ties marked S5.
        for index in range(self.start + 1, end + 1):
            above = prices.high[index] > self.upper
            below = prices.low[index] < self.lower
            if above:
                return "s5" if below else "success"
            if below:
                return "failure"
        return "failure"


def _trend_outcome(bars: _SideBars, signal: CardSignal) -> _Outcome:
    index = signal.signal_index
    prices = bars.prices
    race = _Race(index, float(prices.high[index]), float(prices.low[index]))
    return race.outcome(prices, _TREND_WINDOW)


def _trend_split(
    bars: _SideBars, signals: tuple[CardSignal, ...]
) -> tuple[list[_Outcome], list[_Outcome]]:
    reversals: list[_Outcome] = []
    other: list[_Outcome] = []
    for signal in signals:
        sample = reversals if "full_reversal" in signal.tags else other
        sample.append(_trend_outcome(bars, signal))
    return reversals, other


def _trend_placements(
    candles: Candles, long: _SideBars, signals: tuple[CardSignal, ...]
) -> tuple[CardSignal, ...]:
    dates = build_h4(candles).session_dates
    config = card_sim_config(card_costs(candles, dates))
    policy = _CardPolicy("H-043", signals, None, len(candles.ts))
    sim = run_policy(candles, policy, long.atr, config)
    return policy.placed_signals(sim.events)


def _trend_populations(
    candles: Candles, long: _SideBars, short: _SideBars
) -> _Populations:
    buy = tuple(_failed_trend_bars(long))
    sell = tuple(_failed_trend_bars(short))
    ordered = tuple(sorted((*buy, *sell), key=lambda signal: signal.signal_index))
    placed = _trend_placements(candles, long, ordered)
    buy_reversals, buy_other = _trend_split(long, buy)
    sell_reversals, sell_other = _trend_split(short, sell)
    buy_control = _trend_controls(long, _anchor_lag(placed, long.side))
    sell_control = _trend_controls(short, _anchor_lag(placed, short.side))
    return _Populations(
        BookClaimPopulation(
            _counts((*buy_reversals, *buy_other)),
            _counts((*sell_reversals, *sell_other)),
        ),
        BookClaimPopulation(
            _counts(_trend_outcome(long, signal) for signal in buy_control),
            _counts(_trend_outcome(short, signal) for signal in sell_control),
        ),
        BookClaimReversalSplit(
            BookClaimPopulation(_counts(buy_reversals), _counts(sell_reversals)),
            BookClaimPopulation(_counts(buy_other), _counts(sell_other)),
        ),
    )


def _pattern_outcome(bars: _SideBars, end: int) -> _Outcome:
    prices = bars.prices
    first = end - _PATTERN_PRIOR_BARS
    race = _Race(end, float(prices.high[first]), float(prices.low[end]))
    return race.outcome(prices, _PATTERN_WINDOW)


def _pattern_side(bars: _SideBars) -> tuple[BookClaimCounts, BookClaimCounts]:
    extensions = -np.diff(bars.prices.low)
    primary = _starting_patterns(extensions, "H-044A")
    growing = _starting_patterns(extensions, "H-044B")
    first, second = extensions[:-1], extensions[1:]
    equal = np.flatnonzero((first == second) & (first > 0)) + _PATTERN_PRIOR_BARS
    control = (*growing, *map(int, equal))
    return (
        _counts(
            _pattern_outcome(bars, end)
            for end in primary
            if bars.matches(end - _PATTERN_PRIOR_BARS - 1)
        ),
        _counts(
            _pattern_outcome(bars, end)
            for end in control
            if bars.matches(end - _PATTERN_PRIOR_BARS - 1)
        ),
    )


def _pattern_populations(long: _SideBars, short: _SideBars) -> _Populations:
    buy, buy_control = _pattern_side(long)
    sell, sell_control = _pattern_side(short)
    return _Populations(
        BookClaimPopulation(buy, sell), BookClaimPopulation(buy_control, sell_control)
    )


def card_book_claim(card: Card, candles: Candles, *, root_seed: int) -> CardBookClaim:
    """Evaluate one batch-1 book claim on the full chronological H1 bid file.

    Supply a nonnegative integer seed for H-042 control draws. Return frozen
    counts and a status accepted by the verdict layer. H-044B is report-only.
    Raise ValueError for an unknown card or invalid price, clock or seed inputs
    used by the requested check.
    """
    if card == "H-044B":
        empty = BookClaimPopulation(BookClaimCounts(), BookClaimCounts())
        return CardBookClaim(card, empty, empty, None, None, "report_only")
    h1 = swing_series(candles.high, candles.low, candles.close)
    volatility = atr(candles.high, candles.low, candles.close)
    long = _SideBars("long", _Prices.for_side(candles, "long"), h1, volatility)
    short = _SideBars("short", _Prices.for_side(candles, "short"), h1, volatility)
    if card == "H-041":
        populations = _breakout_populations(long, short)
    elif card == "H-042":
        populations = _zone_populations(long, short, root_seed)
    elif card == "H-043":
        populations = _trend_populations(candles, long, short)
    elif card == "H-044A":
        populations = _pattern_populations(long, short)
    else:
        raise ValueError(f"unknown batch-1 card {card!r}")
    primary, control = populations.primary, populations.control
    z, p = _two_proportion_z(primary.pooled, control.pooled)
    return CardBookClaim(
        card,
        primary,
        control,
        z,
        p,
        _claim_status(primary.pooled, control.pooled),
        populations.reversal_split,
    )
