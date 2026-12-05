"""Close-inside congestion, H-041 failures, and H-042 zone retests."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from engine.cards._types import CardSignal, Zone, _Prices, _Setup, _SideBars
from engine.sim import Direction

_MIN_CONGESTION = 3
_MEDIUM_BODY_FRACTION = 0.5
_ZONE_LIFE = 50
_PIN_BODY_MULTIPLE = 2
_PIN_RANGE_FRACTION = 0.6


@dataclass(frozen=True)
class _Congestion:
    end: int
    bottom: float
    top: float


def _congestions(prices: _Prices) -> Iterator[_Congestion]:
    inside = (prices.low[:-1] <= prices.close[1:]) & (
        prices.close[1:] <= prices.high[:-1]
    )
    start = 1
    for end in np.flatnonzero(~inside) + 1:
        if end - start >= _MIN_CONGESTION:
            closes = prices.close[start:end]
            yield _Congestion(int(end), float(closes.min()), float(closes.max()))
        start = int(end) + 1


def _failed_breakouts(
    bars: _SideBars, congestions: tuple[_Congestion, ...]
) -> Iterator[CardSignal]:
    prices = bars.prices
    for congestion in congestions:
        breakout = congestion.end
        signal = breakout + 1
        anchor = breakout - 1
        if signal >= len(prices.close) or not bars.matches(anchor):
            continue
        if prices.close[breakout] >= prices.low[anchor] or not bars.can_signal(signal):
            continue
        if prices.close[signal] > prices.open[signal]:
            tag = _strength(prices, breakout, signal)
            yield bars.signal(signal, _Setup("H-041", anchor, tags=(tag,)))


def _strength(prices: _Prices, breakout: int, signal: int) -> str:
    if prices.body[signal] >= prices.body[breakout]:
        return "strong"
    if prices.body[signal] > _MEDIUM_BODY_FRACTION * prices.body[breakout]:
        return "medium"
    return "weak"


def _make_zone(
    history: list[Zone], live: dict[int, Zone], congestion: _Congestion
) -> None:
    incoming = Zone(
        len(history),
        congestion.bottom,
        congestion.top,
        congestion.end,
        (),
        None,
        None,
        False,
    )
    history.append(incoming)
    overlaps = [
        zone
        for zone in live.values()
        if zone.bottom <= incoming.top and incoming.bottom <= zone.top
    ]
    # Live intervals are disjoint. Every parent in the union touches the new zone.
    if not overlaps:
        live[incoming.zone_id] = incoming
        return
    parents = (*overlaps, incoming)
    merged = Zone(
        len(history),
        min(zone.bottom for zone in parents),
        max(zone.top for zone in parents),
        incoming.fixed_index,
        tuple(zone.zone_id for zone in parents),
        None,
        None,
        False,
    )
    for zone in overlaps:
        del live[zone.zone_id]
    live[merged.zone_id] = merged
    history.append(merged)


def _advance(zone: Zone, prices: _Prices, index: int) -> Zone | None:
    if zone.breakout_index is not None and index > zone.breakout_index + _ZONE_LIFE:
        return None
    across: Direction
    if prices.low[index] > zone.top:
        across = "long"
    elif prices.high[index] < zone.bottom:
        across = "short"
    else:
        return zone
    if zone.side == across:
        return zone
    if zone.flipped:
        return None
    return replace(
        zone, breakout_index=index, side=across, flipped=zone.side is not None
    )


def _pattern_tags(prices: _Prices, index: int) -> tuple[str, ...]:
    prior = index - 1
    tags = []
    if (
        prices.close[prior] < prices.open[prior]
        and prices.close[index] > prices.open[index]
    ):
        if (
            prices.open[index] <= prices.close[prior]
            and prices.close[index] >= prices.open[prior]
            and prices.body[index] > prices.body[prior]
        ):
            tags.append("engulfing")
        midpoint = prices.close[prior] + prices.body[prior] / 2
        if prices.open[index] < prices.low[prior] and prices.close[index] > midpoint:
            tags.append("piercing")
    wick = prices.lower_wick[index]
    if (
        wick >= _PIN_BODY_MULTIPLE * prices.body[index]
        and wick >= _PIN_RANGE_FRACTION * prices.span[index]
    ):
        tags.append("pin_bar")
    return tuple(tags)


def _zone_signal(
    bars: _SideBars, index: int, zones: dict[int, Zone]
) -> CardSignal | None:
    if not bars.can_signal(index):
        return None
    tags = _pattern_tags(bars.prices, index)
    if not tags:
        return None
    # IDs increase in fixing order. Replacing an entry on a breakout keeps its order.
    for zone in reversed(zones.values()):
        anchor = zone.breakout_index
        if (
            zone.side == bars.side
            and anchor is not None
            and bars.matches(anchor)
            and _touches(bars, index, zone)
        ):
            tags += ("merged",) if zone.parent_ids else ()
            tags += ("flipped",) if zone.flipped else ()
            return bars.signal(index, _Setup("H-042", anchor, (zone.zone_id,), tags))
    return None


def _touches(bars: _SideBars, index: int, zone: Zone) -> bool:
    if bars.side == "long":
        return bool(
            bars.prices.low[index] <= zone.top
            and bars.prices.high[index] >= zone.bottom
        )
    return bool(
        bars.prices.low[index] <= -zone.bottom and bars.prices.high[index] >= -zone.top
    )


def _advance_zones(
    live: dict[int, Zone], history: list[Zone], prices: _Prices, index: int
) -> None:
    for zone in tuple(live.values()):
        updated = _advance(zone, prices, index)
        if updated is None:
            del live[zone.zone_id]
        elif updated is not zone:
            live[zone.zone_id] = updated
            history[zone.zone_id] = updated


def _retests(
    long: _SideBars, short: _SideBars, congestions: tuple[_Congestion, ...]
) -> tuple[tuple[Zone, ...], tuple[CardSignal, ...], tuple[CardSignal, ...]]:
    history: list[Zone] = []
    live: dict[int, Zone] = {}
    long_signals: list[CardSignal] = []
    short_signals: list[CardSignal] = []
    by_end = {congestion.end: congestion for congestion in congestions}
    for index in range(1, len(long.prices.close)):
        _advance_zones(live, history, long.prices, index)
        if (formed := by_end.get(index)) is not None:
            _make_zone(history, live, formed)
        if live and (buy := _zone_signal(long, index, live)) is not None:
            long_signals.append(buy)
        if live and (sell := _zone_signal(short, index, live)) is not None:
            short_signals.append(sell)
    return tuple(history), tuple(long_signals), tuple(short_signals)
