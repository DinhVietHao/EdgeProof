"""Batch-1 signals, runs, verdicts, reports and H-001 swing state."""

from collections.abc import Iterable

from engine.cards._baseline import (
    CardBaselineReplicate,
    CardBaselineResult,
    card_baseline,
)
from engine.cards._batch2_midzone import build_batch2_midzone_input
from engine.cards._batch2_quasimodo import (
    Batch2QuasimodoFamily,
    build_batch2_quasimodo_inputs,
)
from engine.cards._batch2_report import render_batch2_json, render_batch2_markdown
from engine.cards._batch2_sample import Batch2SampleRule
from engine.cards._batch2_verdict import (
    BATCH2_FAMILY,
    Batch2BaselineEvidence,
    Batch2BookClaimPart,
    Batch2TwinPEvidence,
    Batch2TwinPResult,
    Batch2Verdict,
    Batch2VerdictCheck,
    Batch2VerdictInput,
    batch2_verdicts,
)
from engine.cards._book_claims import (
    BookClaimCounts,
    BookClaimPopulation,
    BookClaimReversalSplit,
    CardBookClaim,
    card_book_claim,
)
from engine.cards._congestion import _congestions, _failed_breakouts, _retests
from engine.cards._pullback import (
    _failed_trend_bars,
    _matching_patterns,
    _visible_pivot_prices,
)
from engine.cards._run import (
    CardRun,
    CardRunCounters,
    CardTrade,
    card_costs,
    card_sim_config,
    run_card,
)
from engine.cards._swing import Pivot, SwingSeries, swing_series
from engine.cards._types import (
    Batch1Signals,
    Card,
    CardSignal,
    Zone,
    _Prices,
    _SideBars,
)
from engine.cards._validation import (
    CardReport,
    CardReportInput,
    DrawPoolCounts,
    ReportCostPreset,
    ReportDataset,
    ReportProvenance,
    ReportRuntime,
    ValidationReport,
    assemble_validation_report,
)
from engine.cards._validation_render import (
    render_validation_json,
    render_validation_markdown,
)
from engine.cards._verdict import (
    BookClaimStatus,
    CardVerdict,
    CardVerdictInput,
    CostStressReport,
    HolmResult,
    QualifyingYearsCheck,
    RecentYearsCheck,
    SampleRule,
    VerdictCheck,
    VerdictStatus,
    YearlyStability,
    YearResult,
    card_verdicts,
)
from engine.clock import build_h4
from engine.data import Candles
from engine.indicators import atr

__all__ = [
    "BATCH2_FAMILY",
    "Batch1Signals",
    "Batch2BaselineEvidence",
    "Batch2BookClaimPart",
    "Batch2QuasimodoFamily",
    "Batch2SampleRule",
    "Batch2TwinPEvidence",
    "Batch2TwinPResult",
    "Batch2Verdict",
    "Batch2VerdictCheck",
    "Batch2VerdictInput",
    "BookClaimCounts",
    "BookClaimPopulation",
    "BookClaimReversalSplit",
    "BookClaimStatus",
    "Card",
    "CardBaselineReplicate",
    "CardBaselineResult",
    "CardBookClaim",
    "CardReport",
    "CardReportInput",
    "CardRun",
    "CardRunCounters",
    "CardSignal",
    "CardTrade",
    "CardVerdict",
    "CardVerdictInput",
    "CostStressReport",
    "DrawPoolCounts",
    "HolmResult",
    "Pivot",
    "QualifyingYearsCheck",
    "RecentYearsCheck",
    "ReportCostPreset",
    "ReportDataset",
    "ReportProvenance",
    "ReportRuntime",
    "SampleRule",
    "SwingSeries",
    "ValidationReport",
    "VerdictCheck",
    "VerdictStatus",
    "YearResult",
    "YearlyStability",
    "Zone",
    "assemble_validation_report",
    "batch1_signals",
    "batch2_verdicts",
    "build_batch2_midzone_input",
    "build_batch2_quasimodo_inputs",
    "card_baseline",
    "card_book_claim",
    "card_costs",
    "card_sim_config",
    "card_verdicts",
    "render_batch2_json",
    "render_batch2_markdown",
    "render_validation_json",
    "render_validation_markdown",
    "run_card",
    "swing_series",
]


def _collect_signals(
    long: Iterable[CardSignal], short: Iterable[CardSignal]
) -> tuple[tuple[CardSignal, ...], int]:
    buys = {signal.signal_index: signal for signal in long}
    sells = {signal.signal_index: signal for signal in short}
    conflicts = buys.keys() & sells.keys()
    # Stable sorting keeps longs before shorts at the same index.
    signals = sorted((*buys.values(), *sells.values()), key=lambda s: s.signal_index)
    return tuple(signals), len(conflicts)


def batch1_signals(candles: Candles) -> Batch1Signals:
    """Return candle-only signals, zone history, H1 swing and side-conflict counts.

    Candles are chronological XAU H1 bid OHLCV with raw feed timestamp labels.
    Prices in signals and zones use the input units. Raise ValueError for an
    invalid clock label, H1 chronology, or invalid ATR price inputs.
    """
    h1 = swing_series(candles.high, candles.low, candles.close)
    volatility = atr(candles.high, candles.low, candles.close)
    h4 = build_h4(candles)
    swing_h4 = swing_series(
        [bar.high for bar in h4.h4],
        [bar.low for bar in h4.h4],
        [bar.close for bar in h4.h4],
    )
    lows = _visible_pivot_prices(swing_h4.pivot_lows, h4.last_closed_h4)
    highs = -_visible_pivot_prices(swing_h4.pivot_highs, h4.last_closed_h4)
    long = _SideBars("long", _Prices.for_side(candles, "long"), h1, volatility)
    short = _SideBars("short", _Prices.for_side(candles, "short"), h1, volatility)
    congestions = tuple(_congestions(long.prices))
    zones, buy_retests, sell_retests = _retests(long, short, congestions)
    collected: dict[Card, tuple[tuple[CardSignal, ...], int]] = {
        "H-041": _collect_signals(
            _failed_breakouts(long, congestions), _failed_breakouts(short, congestions)
        ),
        "H-042": _collect_signals(buy_retests, sell_retests),
        "H-043": _collect_signals(_failed_trend_bars(long), _failed_trend_bars(short)),
        "H-044A": _collect_signals(
            _matching_patterns(long, "H-044A", lows),
            _matching_patterns(short, "H-044A", highs),
        ),
        "H-044B": _collect_signals(
            _matching_patterns(long, "H-044B", lows),
            _matching_patterns(short, "H-044B", highs),
        ),
    }
    return Batch1Signals(
        {card: signals for card, (signals, _) in collected.items()},
        zones,
        h1,
        {card: conflicts for card, (_, conflicts) in collected.items()},
    )
