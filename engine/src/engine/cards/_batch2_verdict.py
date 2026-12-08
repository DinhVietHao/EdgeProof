"""Evaluate the fixed @R12 verdict family from supplied trade and check evidence."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from engine.cards._batch2_sample import (
    Batch2SampleRule,
    _SampleReason,
    _validate_trade_returns,
    _window_cost_stress,
    _window_returns,
    _window_sample_rule,
    _window_yearly_stability,
)
from engine.cards._verdict import (
    _STATUS_ORDER,
    CostStressReport,
    HolmResult,
    VerdictCheck,
    VerdictStatus,
    YearlyStability,
    _gap_years,
    _holm_results,
    _HolmPValue,
    _session_years,
)
from engine.clock import build_h4
from engine.data import Candles
from engine.sim import CardIntent, TradeRecord

BATCH2_FAMILY = (
    "H-045@R12",
    "H-045B@R12",
    "H-045D@R12",
    "H-045E@R12",
    "H-046@R12",
    "H-054A@R12",
    "H-054B@R12",
    "H-055@R12",
    "H-055B@R12",
    "H-055C@R12",
    "H-055R@R12",
    "H-055L@R12",
    "H-055V@R12",
    "H-055D1@R12",
    "H-056@R12",
    "H-056C@R12",
    "H-056V@R12",
    "H-058@R12",
    "H-058V@R12",
    "H-059@R12",
)
_BASELINE_REPLICATES = 2_000
_V5_NOT_APPLICABLE = frozenset(("H-045B@R12", "H-055C@R12", "H-055R@R12", "H-056C@R12"))
_TWIN_P_HYPOTHESIS = "H-059@R12"

type Batch2VerdictCheck = VerdictCheck | Literal["twin_p"]
type _PartStatus = VerdictStatus | Literal["report_only"]
type _BookClaimStatus = _PartStatus | Literal["not_applicable"]
type _BookClaim = tuple[Batch2BookClaimPart, ...] | Literal["not_run", "not_applicable"]
type _EvidenceFields = tuple[tuple[str, str | int | float | bool | None], ...]


@dataclass(frozen=True, slots=True)
class Batch2BaselineEvidence:
    """Supply the exceedance count and number of completed ×1 baseline replays."""

    count: int
    replicates: int
    blocked: bool = False
    inconclusive: bool = False


@dataclass(frozen=True, slots=True)
class Batch2BookClaimPart:
    """Supply one pre-evaluated V5 part with optional named evidence fields."""

    name: str
    status: _PartStatus
    evidence: _EvidenceFields = ()


@dataclass(frozen=True, slots=True)
class Batch2TwinPEvidence:
    """Supply the H-059 twin-P check status with optional named evidence fields."""

    status: VerdictStatus | Literal["not_run"]
    evidence: _EvidenceFields = ()


@dataclass(frozen=True, slots=True)
class Batch2TwinPResult:
    """Preserve supplied H-059 evidence and report its effective verdict status."""

    supplied: Batch2TwinPEvidence
    status: VerdictStatus


@dataclass(frozen=True, slots=True, kw_only=True)
class Batch2VerdictInput:
    """Supply one @R12 ID with closed trades for ×1 and ×2 and V4/V5 evidence.

    Trade fill bars are zero-based indices into the execution H1 candles.
    H-059 also supplies the twin-P item, with `not_run` for a missing comparison.
    """

    hypothesis_id: str
    cost_x1: tuple[TradeRecord[CardIntent], ...]
    baseline: Batch2BaselineEvidence
    book_claim: _BookClaim
    cost_x2: tuple[TradeRecord[CardIntent], ...]
    twin_p: Batch2TwinPEvidence | None = None


@dataclass(frozen=True, slots=True)
class Batch2Verdict:
    """Report one @R12 verdict with all checks at its severity in check order."""

    hypothesis_id: str
    sample: Batch2SampleRule
    yearly: YearlyStability
    holm: HolmResult
    book_claim: _BookClaim
    book_claim_status: _BookClaimStatus
    twin_p: Batch2TwinPResult | None
    cost_stress: CostStressReport
    verdict: VerdictStatus
    deciding_checks: tuple[Batch2VerdictCheck, ...]
    reason: _SampleReason | None


def _ordered_inputs(
    inputs: Sequence[Batch2VerdictInput],
) -> tuple[Batch2VerdictInput, ...]:
    by_id: dict[str, Batch2VerdictInput] = {}
    for item in inputs:
        hypothesis_id = item.hypothesis_id
        if hypothesis_id not in BATCH2_FAMILY:
            raise ValueError(
                f"hypothesis input outside the @R12 family: {hypothesis_id!r}"
            )
        if hypothesis_id in by_id:
            raise ValueError(f"duplicate @R12 hypothesis input: {hypothesis_id!r}")
        by_id[hypothesis_id] = item
    missing = [
        hypothesis_id for hypothesis_id in BATCH2_FAMILY if hypothesis_id not in by_id
    ]
    if missing:
        raise ValueError(f"missing @R12 hypothesis inputs: {missing!r}")
    return tuple(by_id[hypothesis_id] for hypothesis_id in BATCH2_FAMILY)


def _baseline_p(item: Batch2VerdictInput, sample: Batch2SampleRule) -> _HolmPValue:
    baseline = item.baseline
    replicates = baseline.replicates
    count = baseline.count
    hypothesis_id = item.hypothesis_id
    flags = f"blocked={baseline.blocked}, inconclusive={baseline.inconclusive}"
    if type(replicates) is not int or replicates < 0:
        raise ValueError(
            f"{hypothesis_id}: invalid baseline replicate count {replicates!r} "
            f"for {flags}"
        )
    if type(count) is not int or not 0 <= count <= replicates:
        raise ValueError(
            f"{hypothesis_id}: invalid baseline exceedance count {count!r} "
            f"with {replicates} replicates for {flags}"
        )
    expected_replicates = 0 if baseline.inconclusive else _BASELINE_REPLICATES
    if not baseline.blocked and replicates != expected_replicates:
        raise ValueError(
            f"{hypothesis_id}: expected {expected_replicates} baseline replicates, "
            f"got {replicates} for {flags}"
        )
    exact_p = Fraction(1 + count, 1 + replicates)
    forced = (
        baseline.blocked or baseline.inconclusive or sample.status == "inconclusive"
    )
    return Fraction(1) if forced else exact_p, float(exact_p), forced, hypothesis_id


def _book_claim_status(item: Batch2VerdictInput) -> _BookClaimStatus:
    claim = item.book_claim
    hypothesis_id = item.hypothesis_id
    if hypothesis_id in _V5_NOT_APPLICABLE and claim != "not_applicable":
        raise ValueError(f"{hypothesis_id}: V5 requires not_applicable")
    if claim == "not_applicable":
        if hypothesis_id not in _V5_NOT_APPLICABLE:
            raise ValueError(f"{hypothesis_id}: V5 does not allow not_applicable")
        return claim
    if claim == "not_run":
        return "inconclusive"
    if not claim:
        raise ValueError(f"{hypothesis_id}: empty V5 parts, supply parts or not_run")
    deciding = [part.status for part in claim if part.status != "report_only"]
    return min(deciding, key=_STATUS_ORDER.index) if deciding else "report_only"


def _twin_p_result(
    item: Batch2VerdictInput, sample: Batch2SampleRule
) -> Batch2TwinPResult | None:
    supplied = item.twin_p
    if item.hypothesis_id != _TWIN_P_HYPOTHESIS:
        if supplied is not None:
            raise ValueError(f"{item.hypothesis_id}: twin P only applies to H-059@R12")
        return None
    if supplied is None:
        raise ValueError(f"{item.hypothesis_id}: supply a twin P status or not_run")
    status = (
        "inconclusive"
        if supplied.status == "not_run" or sample.status == "inconclusive"
        else supplied.status
    )
    return Batch2TwinPResult(supplied, status)


def _card_verdict(
    item: Batch2VerdictInput,
    sample: Batch2SampleRule,
    yearly: YearlyStability,
    holm: HolmResult,
    stress: CostStressReport,
) -> Batch2Verdict:
    book = _book_claim_status(item)
    twin_p = _twin_p_result(item, sample)
    checks: dict[Batch2VerdictCheck, VerdictStatus] = {
        "V2": sample.status,
        "V3": yearly.status,
        "V4": holm.status,
    }
    if book != "report_only" and book != "not_applicable":
        checks["V5"] = book
    if twin_p is not None:
        checks["twin_p"] = twin_p.status
    verdict = min(checks.values(), key=_STATUS_ORDER.index)
    deciding = tuple(check for check, status in checks.items() if status == verdict)
    return Batch2Verdict(
        item.hypothesis_id,
        sample,
        yearly,
        holm,
        item.book_claim,
        book,
        twin_p,
        stress,
        verdict,
        deciding,
        sample.reason if "V2" in deciding else None,
    )


def batch2_verdicts(
    candles: Candles, inputs: Sequence[Batch2VerdictInput]
) -> tuple[Batch2Verdict, ...]:
    """Evaluate exactly one input per @R12 ID and return family-ordered results.

    Supply full execution H1 candles with raw feed labels and trades indexed
    into those candles. Raise ValueError for a family mismatch, a nonfinite
    trade return, invalid candles or fills, or invalid V4/V5/twin-P evidence.
    """
    ordered = _ordered_inputs(inputs)
    for item in ordered:
        _validate_trade_returns(candles, item.hypothesis_id, "×1", item.cost_x1)
        _validate_trade_returns(candles, item.hypothesis_id, "×2", item.cost_x2)
    if not len(candles.ts):
        raise ValueError("batch-2 verdicts require at least one H1 bar")
    session_dates = build_h4(candles).session_dates
    bar_years = _session_years(session_dates)
    gap_years = _gap_years(candles, bar_years)
    primary = [_window_returns(item.cost_x1, session_dates) for item in ordered]
    samples = [_window_sample_rule(returns) for returns in primary]
    p_values = [
        _baseline_p(item, sample) for item, sample in zip(ordered, samples, strict=True)
    ]
    holm = _holm_results(p_values)
    return tuple(
        _card_verdict(
            item,
            sample,
            _window_yearly_stability(returns, bar_years, gap_years),
            holm[item.hypothesis_id],
            _window_cost_stress(_window_returns(item.cost_x2, session_dates)),
        )
        for item, sample, returns in zip(ordered, samples, primary, strict=True)
    )
