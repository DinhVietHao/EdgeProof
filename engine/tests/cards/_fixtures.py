"""Synthetic OHLC sequences with the raw labels expected by the engine clock."""

from collections.abc import Iterator, Sequence
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
from engine.data import Candles
from engine.sim import Direction
from numpy.typing import NDArray

type Bar = tuple[float, float, float, float]

BASE: tuple[Bar, ...] = ((9, 12, 8, 12), (9, 11, 7, 7)) * 7
UP_BAR: Bar = (11, 15, 9, 12)
SIDES: tuple[Direction, ...] = ("long", "short")
_ET = ZoneInfo("America/New_York")
_ATHENS = ZoneInfo("Europe/Athens")
_START = datetime(2024, 10, 28, 17, tzinfo=_ET)


def _market_hours(start: datetime) -> Iterator[datetime]:
    now = start.astimezone(UTC)
    while True:
        et = now.astimezone(_ET)
        day, hour = et.weekday(), et.hour
        if day < 4 or day == 4 and hour < 17 or day == 6 and hour >= 18:
            yield now.astimezone(_ATHENS).replace(tzinfo=None)
        now += timedelta(hours=1)


def candles(
    bars: Sequence[Bar] | NDArray[np.float64],
    side: Direction = "long",
    start: datetime = _START,
) -> Candles:
    prices = np.asarray(bars, dtype=float).reshape(-1, 4)
    if side == "short":
        prices = 100 - prices[:, [0, 2, 1, 3]]
    labels = _market_hours(start)
    return Candles(
        np.array([next(labels) for _ in prices], dtype="datetime64[m]"),
        prices[:, 0],
        prices[:, 1],
        prices[:, 2],
        prices[:, 3],
        np.ones(len(prices)),
        "unknown",
        None,
        "",
    )
