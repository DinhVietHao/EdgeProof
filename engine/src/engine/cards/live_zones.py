"""Shared formation and first-return rules for R12 card zones."""

from collections.abc import Buffer, Iterable
from dataclasses import dataclass
from math import isfinite
from typing import SupportsFloat, SupportsIndex

from engine.data import Candles
from engine.sim import CardIntent, Direction, SimConfig, round_order_level
from engine.sim.simulator import _Bar, _entry_price, _Order, _validate_intent

type _FloatConvertible = str | Buffer | SupportsFloat | SupportsIndex


def _detection_level(name: str, value: _FloatConvertible) -> float:
    try:
        level = float(value)
    except Exception as error:
        raise ValueError(
            f"{name} must convert to a finite float, got {value!r}"
        ) from error
    if not isfinite(level):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return level


def _validate_index(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")


@dataclass(frozen=True, slots=True, init=False)
class ZoneCandidate:
    """Hold one hypothesis's zone with exact binary64 bounds in quote units.

    The zero-based origin bar is the first defining bar. The zone forms at
    the close of the zero-based form bar and stops blocking at the close of
    the end bar. An end of None extends through the available data. The setup
    ID is a nonnegative integer unique within the hypothesis. Raise ValueError
    for invalid bounds, side, or indices.
    """

    bottom: float
    top: float
    side: Direction
    form_bar: int
    origin_bar: int
    setup_id: int
    end_bar: int | None

    def __init__(  # noqa: PLR0913 - Zone inputs stay named and bounds normalize to float.
        self,
        *,
        bottom: _FloatConvertible,
        top: _FloatConvertible,
        side: Direction,
        form_bar: int,
        origin_bar: int,
        setup_id: int,
        end_bar: int | None = None,
    ) -> None:
        numeric_bottom = _detection_level("bottom", bottom)
        numeric_top = _detection_level("top", top)
        if numeric_bottom > numeric_top:
            raise ValueError(f"bottom {numeric_bottom!r} exceeds top {numeric_top!r}")
        if not isinstance(side, str) or side not in ("long", "short"):
            raise ValueError(f"invalid side {side!r}")
        _validate_index("form_bar", form_bar)
        _validate_index("origin_bar", origin_bar)
        _validate_index("setup_id", setup_id)
        if end_bar is not None:
            _validate_index("end_bar", end_bar)
        if origin_bar > form_bar:
            raise ValueError(f"origin_bar {origin_bar!r} follows form_bar {form_bar!r}")
        if end_bar is not None and end_bar < form_bar:
            raise ValueError(f"end_bar {end_bar!r} precedes form_bar {form_bar!r}")

        object.__setattr__(self, "bottom", numeric_bottom)
        object.__setattr__(self, "top", numeric_top)
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "form_bar", form_bar)
        object.__setattr__(self, "origin_bar", origin_bar)
        object.__setattr__(self, "setup_id", setup_id)
        object.__setattr__(self, "end_bar", end_bar)


def _is_live_at(zone: ZoneCandidate, form_bar: int) -> bool:
    return zone.end_bar is None or form_bar < zone.end_bar


def is_zone_blocked(
    candidate: ZoneCandidate, admitted: Iterable[ZoneCandidate]
) -> bool:
    """Return whether an earlier admitted zone blocks formation under D-131.

    Supply zones already admitted earlier in formation order. A zone blocks
    only on the same side, while live at the candidate's formation close,
    if their closed price intervals in quote units intersect.
    """
    return any(
        zone.side == candidate.side
        and _is_live_at(zone, candidate.form_bar)
        and candidate.bottom <= zone.top
        and zone.bottom <= candidate.top
        for zone in admitted
    )


def filter_live_zones(candidates: Iterable[ZoneCandidate]) -> tuple[ZoneCandidate, ...]:
    """Return formed zones from one versioned hypothesis in formation order.

    A live same-side zone blocks a later candidate whose closed interval
    intersects its own. Raise ValueError for a repeated setup ID.
    """
    ordered = sorted(
        candidates, key=lambda zone: (zone.form_bar, zone.origin_bar, zone.setup_id)
    )
    live_by_side: dict[Direction, list[ZoneCandidate]] = {"long": [], "short": []}
    formed: list[ZoneCandidate] = []
    seen: set[int] = set()
    for candidate in ordered:
        if candidate.setup_id in seen:
            raise ValueError(f"duplicate setup_id {candidate.setup_id!r}")
        seen.add(candidate.setup_id)
        live = [
            zone
            for zone in live_by_side[candidate.side]
            if _is_live_at(zone, candidate.form_bar)
        ]
        live_by_side[candidate.side] = live
        if is_zone_blocked(candidate, live):
            continue
        formed.append(candidate)
        live.append(candidate)
    return tuple(formed)


def first_touch_end_bar(
    candles: Candles, intent: CardIntent, config: SimConfig
) -> int | None:
    """Return the first executable touch row of an armed card order, if any.

    Candles contain bid OHLC prices. Use intent.bar as the arming row and the
    simulator's grid, per-row spread, and pending life. This returns a touch
    bar even if execution would skip or reject the order. The caller supplies
    any earlier card cancel, expiry or life end when setting the zone end bar.
    Raise ValueError for an invalid arming index or missing grid precision.
    """
    length = len(candles.ts)
    digits = config.digits
    _validate_intent(intent, length, digits)
    assert digits is not None

    level = intent.entry_level
    if level is not None:
        level = round_order_level(
            level, digits=digits, direction=intent.direction, role="entry"
        )
    # The simulator predicate reads only the intent and executable entry level.
    order = _Order(intent, 0, intent.stop_level, level)
    life = (
        1 if intent.kind == "market" else intent.pending_bars or config.max_pending_bars
    )
    for index in range(intent.bar + 1, min(intent.bar + life + 1, length)):
        bar = _Bar(
            index,
            float(candles.open[index]),
            float(candles.high[index]),
            float(candles.low[index]),
            float(candles.close[index]),
            0.0,  # ATR plays no part in an entry touch.
            config.costs.spread_at(index),
        )
        quote = bar.card_quote(digits, ask=intent.direction == "long")
        if _entry_price(order, quote, digits) is not None:
            return index
    return None
