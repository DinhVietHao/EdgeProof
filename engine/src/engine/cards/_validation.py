"""Assemble frozen validation reports from completed card results."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

from engine.cards._baseline import CardBaselineResult
from engine.cards._book_claims import CardBookClaim
from engine.cards._run import (
    _ANNUAL_LONG_SWAP,
    _DAYS_PER_YEAR,
    _WEDNESDAY_NIGHTS,
    CardRun,
    CardRunCounters,
)
from engine.cards._verdict import CardVerdict
from engine.sim import SimConfig


@dataclass(frozen=True, slots=True)
class ReportDataset:
    """Identify the data by SHA-256, row count and raw feed timestamp labels."""

    sha256: str
    row_count: int
    first_timestamp: str
    last_timestamp: str


@dataclass(frozen=True, slots=True)
class ReportRuntime:
    """Identify the Git revision and installed engine, Python and NumPy versions."""

    git_commit: str
    engine_version: str
    python_version: str
    numpy_version: str


@dataclass(frozen=True, slots=True)
class ReportCostPreset:
    """Describe D-089 costs in price units, account units per lot and annual rate.

    Spread is absent when it varies by bar. Contract size is in units per lot.
    """

    spread: float | None
    slippage: float
    commission_per_lot: float
    contract_size: float
    swap_short_per_lot: float
    annual_long_swap_rate: float
    swap_days_per_year: int
    wednesday_swap_multiplier: int

    @classmethod
    def from_config(cls, config: SimConfig) -> ReportCostPreset:
        """Describe the supplied D-089 config, with spread present if flat."""
        costs = config.costs
        rates = costs.spread
        spread: float | None = None
        if isinstance(rates, np.ndarray):
            spread = (
                float(rates[0]) if rates.size and np.all(rates == rates[0]) else None
            )
        else:
            spread = float(rates)
        return cls(
            spread,
            float(costs.slippage),
            float(costs.commission_per_lot),
            float(config.contract_size),
            float(costs.swap_at(0, "short")),
            _ANNUAL_LONG_SWAP,
            _DAYS_PER_YEAR,
            _WEDNESDAY_NIGHTS,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ReportProvenance:
    """Identify one batch, ordered family, execution parameters and disclosures."""

    batch_id: str
    dataset: ReportDataset
    runtime: ReportRuntime
    family: tuple[str, ...]
    rules_package: str
    root_seed: int
    k: int
    cost_x1: ReportCostPreset
    cost_x2_factor: float
    superseded_versions: tuple[str, ...]
    declared_notes: tuple[str, ...]

    @property
    def m(self) -> int:
        """Return the number of declared hypothesis versions."""
        return len(self.family)

    @property
    def card_version_tags(self) -> tuple[str, ...]:
        """Return the version suffix for each family entry in declaration order."""
        return tuple("@" + hypothesis.partition("@")[2] for hypothesis in self.family)


@dataclass(frozen=True, slots=True)
class CardReportInput:
    """Supply completed ×1 and ×2 runs, baseline replays and book-claim results."""

    cost_x1: CardRun
    cost_x2: CardRun
    baseline: CardBaselineResult
    book_claim: CardBookClaim


@dataclass(frozen=True, slots=True)
class DrawPoolCounts:
    """Give the requested draw and available control counts for one side."""

    draw: int
    pool: int


@dataclass(frozen=True, slots=True)
class CardReport:
    """Retain one card's verdict, supporting results, counters and limitations."""

    verdict: CardVerdict
    baseline: CardBaselineResult
    book_claim: CardBookClaim
    counters_x1: CardRunCounters
    counters_x2: CardRunCounters
    long_controls: DrawPoolCounts
    short_controls: DrawPoolCounts
    gap_years: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Hold immutable provenance and card evidence in declared family order."""

    provenance: ReportProvenance
    cards: tuple[CardReport, ...]
    flat_cost_note: str | None


def _card_report(item: CardReportInput, verdict: CardVerdict) -> CardReport:
    baseline = item.baseline
    card = verdict.hypothesis_id.partition("@")[0]
    if baseline.card != card or item.book_claim.card != card:
        raise ValueError(
            f"baseline or book claim does not match {verdict.hypothesis_id!r}"
        )
    if item.book_claim.status != verdict.book_claim:
        raise ValueError(f"book claim status does not match {verdict.hypothesis_id!r}")
    return CardReport(
        verdict,
        baseline,
        item.book_claim,
        item.cost_x1.counters,
        item.cost_x2.counters,
        DrawPoolCounts(int(baseline.n_long), int(baseline.pool_long)),
        DrawPoolCounts(int(baseline.n_short), int(baseline.pool_short)),
        tuple(year.year for year in verdict.yearly.years if year.gap),
    )


def _flat_cost_note(costs: ReportCostPreset) -> str | None:
    if costs.spread is None:
        return None
    return (
        "×1 spread and slippage are constant across all bars "
        f"(spread {costs.spread!r}, slippage {costs.slippage!r}, in price units)."
    )


def assemble_validation_report(
    inputs: Mapping[str, CardReportInput],
    verdicts: Sequence[CardVerdict],
    provenance: ReportProvenance,
) -> ValidationReport:
    """Return a frozen report from precomputed results keyed by versioned ID.

    Verdicts follow the declared family order. Raise ValueError for duplicate or
    mismatched IDs, a book-claim status that differs from the supplied verdict,
    or ×1 slippage that is not a finite real scalar in price units.
    """
    slippage: object = provenance.cost_x1.slippage
    if (
        not isinstance(slippage, Real)
        or isinstance(slippage, (bool, np.timedelta64))
        or not isfinite(slippage)
    ):
        raise ValueError(
            f"cost_x1.slippage must be a finite real scalar, got {slippage!r}"
        )
    family = provenance.family
    if len(set(family)) != len(family) or inputs.keys() != set(family):
        raise ValueError(f"report inputs must match the unique family IDs: {family!r}")
    if tuple(verdict.hypothesis_id for verdict in verdicts) != family:
        raise ValueError(f"report verdicts must follow the declared family: {family!r}")
    cards = tuple(
        _card_report(inputs[verdict.hypothesis_id], verdict) for verdict in verdicts
    )
    return ValidationReport(provenance, cards, _flat_cost_note(provenance.cost_x1))
