"""Synthetic execution rows and supplied evidence for the fixed @R12 family."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
from engine.cards import (
    BATCH2_FAMILY,
    Batch2BaselineEvidence,
    Batch2BookClaimPart,
    Batch2TwinPEvidence,
    Batch2Verdict,
    Batch2VerdictInput,
    batch2_verdicts,
)
from engine.data import Candles
from engine.sim import CardIntent, ExitFill, TradeRecord

from ._fixtures import Bar, candles

SUBJECT = "H-045@R12"
H059 = "H-059@R12"
NO_CLAIM = ("H-045B@R12", "H-055C@R12", "H-055R@R12", "H-056C@R12")
REPLAYS = 2_000
QUIET: Bar = (100.0, 101.0, 99.0, 100.0)
TP: Bar = (100.0, 110.0, 99.0, 106.0)


def raw_candles(labels: Sequence[str], bars: Sequence[Bar] | None = None) -> Candles:
    """Make H1 candles with explicit raw feed bar-open labels."""
    source = candles(bars if bars is not None else (QUIET,) * len(labels))
    return replace(source, ts=np.array(labels, dtype="datetime64[m]"))


def annual_candles(first: int = 2004, last: int = 2027) -> Candles:
    """Place one observed H1 candle on the first Monday of each February."""
    labels = []
    for year in range(first, last + 1):
        february = date(year, 2, 1)
        monday = february + timedelta(days=(-february.weekday()) % 7)
        labels.append(f"{monday.isoformat()}T12:00")
    return raw_candles(labels)


def trade(fill_bar: int, net_r: float) -> TradeRecord[CardIntent]:
    """Build a closed CardIntent trade at the specified bar and net R."""
    shortfall = net_r < 0
    intent = CardIntent(0, "long", "market", None, 95.0, 0.01, target_price=110.0)
    exit_fill = ExitFill(
        fill_bar,
        95.0 if shortfall else 110.0,
        1.0,
        "sl" if shortfall else "tp",
        net_r,
        0.0,
        net_r,
    )
    return TradeRecord(
        intent, fill_bar, 100.0, 1.0, 95.0, (exit_fill,), 0.0, net_r, 1.0, net_r, 0.0, 1
    )


def yearly_trades(
    source: Candles, returns: Mapping[int, Sequence[float]]
) -> tuple[TradeRecord[CardIntent], ...]:
    """Assign synthetic trade returns to the annual fixture's H1 candles."""
    return tuple(
        trade(fill_bar, net_r)
        for fill_bar, timestamp in enumerate(source.ts)
        for net_r in returns.get(int(str(timestamp)[:4]), ())
    )


def passing_trades(source: Candles) -> tuple[TradeRecord[CardIntent], ...]:
    """Build 100 positive trades across eight qualifying years including 2023."""
    returns = {year: [1.0] * 10 for year in range(2012, 2019)}
    returns[2023] = [1.0] * 30
    return yearly_trades(source, returns)


def supplied(hypothesis_id: str = SUBJECT) -> Batch2VerdictInput:
    """Build an @R12 input with empty trades and supplied V4, V5 and hook evidence."""
    return Batch2VerdictInput(
        hypothesis_id=hypothesis_id,
        cost_x1=(),
        cost_x2=(),
        baseline=Batch2BaselineEvidence(count=0, replicates=REPLAYS),
        book_claim=(
            "not_applicable"
            if hypothesis_id in NO_CLAIM
            else (Batch2BookClaimPart("claim part", "pass"),)
        ),
        twin_p=Batch2TwinPEvidence("pass") if hypothesis_id == H059 else None,
    )


def family_with(*overrides: Batch2VerdictInput) -> tuple[Batch2VerdictInput, ...]:
    """Supply all 20 IDs with any explicitly replaced inputs."""
    by_id = {item.hypothesis_id: item for item in overrides}
    return tuple(
        by_id.get(hypothesis_id, supplied(hypothesis_id))
        for hypothesis_id in BATCH2_FAMILY
    )


def evaluate(source: Candles, item: Batch2VerdictInput) -> Batch2Verdict:
    """Evaluate the full family and return the result for the supplied input."""
    return batch2_verdicts(source, family_with(item))[
        BATCH2_FAMILY.index(item.hypothesis_id)
    ]
