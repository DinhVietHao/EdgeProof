"""Evaluate card verdicts over one declared family."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, timedelta
from fractions import Fraction
from itertools import pairwise
from math import inf, isqrt
from sys import float_info
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import NDArray

from engine.cards._baseline import CardBaselineResult, _score_returns, _scored_trades
from engine.cards._run import CardRun
from engine.clock import build_h4, raw_to_et, session_dates_at
from engine.data import Candles
from engine.multiple_testing import exact_holm
from engine.sim import StopIntent, TradeRecord

_MIN_SAMPLE = 100
_SAMPLE_SD_MULTIPLIER = 2
_SQRT_BIT_WIDTH = 2 * float_info.mant_dig + 3
_MIN_YEAR_TRADES = 10
_MIN_QUALIFYING_YEARS = 8
_POSITIVE_YEAR_NUMERATOR = 3
_POSITIVE_YEAR_DENOMINATOR = 5
_RECENT_YEARS = 3
_GAP_LIMIT = timedelta(hours=96)
_NUMPY_EPOCH_YEAR = 1970
_HOLM_ALPHA = Fraction(1, 20)
_STATUS_ORDER = ("fail", "inconclusive", "pass")

type VerdictStatus = Literal["pass", "fail", "inconclusive"]
type BookClaimStatus = VerdictStatus | Literal["report_only", "not_run"]
type VerdictCheck = Literal["V2", "V3", "V4", "V5"]
type _HolmPValue = tuple[Fraction, float, bool, str]


@dataclass(frozen=True, slots=True)
class CardVerdictInput:
    """Supply one versioned hypothesis, its ×1 and ×2 runs, and V4/V5 inputs.

    Both runs and the ×1 baseline are from the evaluation candles.
    """

    hypothesis_id: str
    cost_x1: CardRun
    baseline: CardBaselineResult
    book_claim: BookClaimStatus
    cost_x2: CardRun


@dataclass(frozen=True, slots=True)
class SampleRule:
    """Give the ×1 trade count, mean and sample SD in R, threshold and status.

    Required n is the larger of the trade-count and precision thresholds.
    It is absent when the mean is nonpositive or the sample SD is undefined.
    """

    n: int
    m: float | None
    sd: float | None
    required_n: float | None
    status: VerdictStatus


@dataclass(frozen=True, slots=True)
class YearResult:
    """Summarize a session year with its ×1 trade count and mean net R."""

    year: int
    n: int
    m: float | None
    complete: bool
    qualifying: bool
    positive: bool
    gap: bool


@dataclass(frozen=True, slots=True)
class QualifyingYearsCheck:
    """Record the qualifying and positive qualifying year counts and status."""

    qualifying: int
    positive: int
    status: VerdictStatus


@dataclass(frozen=True, slots=True)
class RecentYearsCheck:
    """Record the recent pool's trade count, mean net R and status."""

    n: int
    m: float | None
    status: VerdictStatus


@dataclass(frozen=True, slots=True)
class YearlyStability:
    """Give chronological year rows, both stability checks and their worst status."""

    years: tuple[YearResult, ...]
    qualifying_years: QualifyingYearsCheck
    recent_years: RecentYearsCheck
    status: VerdictStatus


@dataclass(frozen=True, slots=True)
class HolmResult:
    """Give raw and used p, one-based Holm rank, adjusted p and status."""

    raw_p: float
    p_used: float
    rank: int
    adjusted_p: float
    status: VerdictStatus


@dataclass(frozen=True, slots=True)
class CostStressReport:
    """Report the ×2 SL/TP count and mean net R."""

    n: int
    m: float | None


@dataclass(frozen=True, slots=True)
class CardVerdict:
    """Give one version's evidence, verdict and checks attaining that verdict."""

    hypothesis_id: str
    sample: SampleRule
    yearly: YearlyStability
    holm: HolmResult
    book_claim: BookClaimStatus
    book_claim_status: VerdictStatus | Literal["report_only"]
    cost_stress: CostStressReport
    verdict: VerdictStatus
    deciding_checks: tuple[VerdictCheck, ...]


def _nonnegative_report_float(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError:
        return inf


def _sqrt_report_float(value: Fraction) -> float:
    """Round the square root of a nonnegative fraction to binary64.

    Return infinity when the correctly rounded result exceeds the finite range.
    """
    numerator, denominator = value.numerator, value.denominator
    # CPython statistics.stdev uses round-to-odd with at least two extra bits
    # to preserve the side of each float midpoint through the final rounding.
    shift = (numerator.bit_length() - denominator.bit_length() - _SQRT_BIT_WIDTH) // 2
    if shift >= 0:
        denominator <<= 2 * shift
    else:
        numerator <<= -2 * shift

    root = isqrt(numerator // denominator)
    rounded = root | (root * root * denominator != numerator)
    try:
        return (rounded << shift) / 1 if shift >= 0 else rounded / (1 << -shift)
    except OverflowError:
        return inf


def _sample_rule(returns: Sequence[float]) -> SampleRule:
    n = len(returns)
    if not n:
        return SampleRule(n, None, None, None, "inconclusive")

    exact = tuple(map(Fraction, returns))
    mean = sum(exact, Fraction()) / n
    deviations = (value - mean for value in exact)
    sum_squared = sum((deviation * deviation for deviation in deviations), Fraction())
    variance = sum_squared / (n - 1) if n > 1 else None
    sd = _sqrt_report_float(variance) if variance is not None else None
    reported_mean = float(mean)
    if mean <= 0:
        return SampleRule(n, reported_mean, sd, None, "fail")
    if variance is None:
        return SampleRule(n, reported_mean, sd, None, "inconclusive")

    # The sample precision threshold is n >= 4 * (sd / mean) ** 2.
    mean_squared = mean * mean
    scaled_variance = _SAMPLE_SD_MULTIPLIER**2 * variance
    meets_threshold = n >= _MIN_SAMPLE and n * mean_squared >= scaled_variance
    status: VerdictStatus = "pass" if meets_threshold else "inconclusive"
    required_n = max(Fraction(_MIN_SAMPLE), scaled_variance / mean_squared)
    return SampleRule(
        n, reported_mean, sd, _nonnegative_report_float(required_n), status
    )


def _session_years(dates: NDArray[np.datetime64]) -> NDArray[np.int64]:
    return dates.astype("datetime64[Y]").astype(np.int64) + _NUMPY_EPOCH_YEAR


def _gap_years(candles: Candles, bar_years: NDArray[np.int64]) -> frozenset[int]:
    et = ZoneInfo("America/New_York")
    opens = (
        raw_to_et(label).replace(tzinfo=et).astimezone(UTC) for label in candles.ts
    )
    # Compare elapsed time across DST changes and assign gaps to the later bar.
    return frozenset(
        int(year)
        for (earlier, later), year in zip(pairwise(opens), bar_years[1:], strict=True)
        if later - earlier > _GAP_LIMIT
    )


def _year_result(
    year: int, returns: Sequence[float], *, complete: bool, gap: bool
) -> YearResult:
    total = _exact_sum(returns)
    n = len(returns)
    return YearResult(
        year,
        n,
        float(total / n) if n else None,
        complete,
        complete and n >= _MIN_YEAR_TRADES,
        total > 0,
        gap,
    )


def _qualifying_years(years: Sequence[YearResult]) -> QualifyingYearsCheck:
    qualifying = sum(year.qualifying for year in years)
    positive = sum(year.qualifying and year.positive for year in years)
    if qualifying < _MIN_QUALIFYING_YEARS:
        status: VerdictStatus = "inconclusive"
    elif _POSITIVE_YEAR_DENOMINATOR * positive < _POSITIVE_YEAR_NUMERATOR * qualifying:
        status = "fail"
    else:
        status = "pass"
    return QualifyingYearsCheck(qualifying, positive, status)


def _recent_years(returns: Sequence[float]) -> RecentYearsCheck:
    total = _exact_sum(returns)
    n = len(returns)
    if n < _MIN_YEAR_TRADES:
        status: VerdictStatus = "inconclusive"
    else:
        status = "pass" if total > 0 else "fail"
    return RecentYearsCheck(n, float(total / n) if n else None, status)


def _exact_sum(returns: Sequence[float]) -> Fraction:
    return sum(map(Fraction, returns), Fraction())


def _yearly_stability(
    trades: Sequence[TradeRecord[StopIntent]],
    session_dates: NDArray[np.datetime64],
    bar_years: NDArray[np.int64],
    gap_years: frozenset[int],
) -> YearlyStability:
    indices = np.array([trade.fill_bar for trade in trades], dtype=np.intp)
    fill_years = _session_years(session_dates_at(session_dates, indices))
    by_year: dict[int, list[float]] = defaultdict(list)
    recent_returns = []
    first, last = int(bar_years[0]), int(bar_years[-1])
    complete_years = range(first + 1, last)
    recent_years = complete_years[-_RECENT_YEARS:]
    for trade, fill_year in zip(trades, fill_years, strict=True):
        year = int(fill_year)
        by_year[year].append(trade.r_multiple)
        if year in recent_years:
            recent_returns.append(trade.r_multiple)

    years = tuple(
        _year_result(
            year,
            by_year.get(year, ()),
            complete=year in complete_years,
            gap=year in gap_years,
        )
        for year in range(first, last + 1)
    )
    qualifying = _qualifying_years(years)
    recent = _recent_years(recent_returns)
    status = min(qualifying.status, recent.status, key=_STATUS_ORDER.index)
    return YearlyStability(years, qualifying, recent, status)


def _ordered_inputs(
    family: Sequence[str], inputs: Sequence[CardVerdictInput]
) -> tuple[CardVerdictInput, ...]:
    family_ids = set(family)
    if len(family_ids) != len(family):
        raise ValueError("duplicate hypothesis ids in family")

    by_id: dict[str, CardVerdictInput] = {}
    for item in inputs:
        if item.hypothesis_id in by_id:
            raise ValueError(f"duplicate hypothesis input: {item.hypothesis_id!r}")
        if item.hypothesis_id not in family_ids:
            raise ValueError(
                f"hypothesis input outside the family: {item.hypothesis_id!r}"
            )
        by_id[item.hypothesis_id] = item
    missing = [hypothesis_id for hypothesis_id in family if hypothesis_id not in by_id]
    if missing:
        raise ValueError(f"missing hypothesis inputs: {missing!r}")
    return tuple(by_id[hypothesis_id] for hypothesis_id in family)


def _holm(
    inputs: Sequence[CardVerdictInput], samples: Sequence[SampleRule]
) -> dict[str, HolmResult]:
    p_values = []
    for item, sample in zip(inputs, samples, strict=True):
        raw_p = item.baseline.p
        if not 0 <= raw_p <= 1:
            raise ValueError(
                f"invalid baseline p for {item.hypothesis_id!r}: {raw_p!r}"
            )
        forced = (
            item.baseline.blocked
            or item.baseline.inconclusive
            or sample.status == "inconclusive"
        )
        exact_p = Fraction(1 + item.baseline.count, 1 + len(item.baseline.replicates))
        p_values.append(
            (Fraction(1) if forced else exact_p, raw_p, forced, item.hypothesis_id)
        )
    return _holm_results(p_values)


def _holm_results(p_values: Sequence[_HolmPValue]) -> dict[str, HolmResult]:
    adjustments = exact_holm([row[0] for row in p_values], _HOLM_ALPHA)
    ranked = sorted(
        zip(adjustments, p_values, strict=True), key=lambda row: row[0].rank
    )
    results = {}
    for holm, (p_used, raw_p, forced, hypothesis_id) in ranked:
        status: VerdictStatus = "pass" if holm.reject else "fail"
        results[hypothesis_id] = HolmResult(
            raw_p,
            float(p_used),
            holm.rank,
            float(holm.adjusted_p),
            "inconclusive" if forced else status,
        )
    return results


def _card_verdict(
    item: CardVerdictInput,
    sample: SampleRule,
    yearly: YearlyStability,
    holm: HolmResult,
) -> CardVerdict:
    book = "inconclusive" if item.book_claim == "not_run" else item.book_claim
    checks: dict[VerdictCheck, VerdictStatus] = {
        "V2": sample.status,
        "V3": yearly.status,
        "V4": holm.status,
    }
    if book != "report_only":
        checks["V5"] = book
    verdict = min(checks.values(), key=_STATUS_ORDER.index)
    deciding = tuple(check for check, status in checks.items() if status == verdict)
    stress_mean, stress_n = _score_returns(
        [trade.r_multiple for trade in _scored_trades(item.cost_x2)]
    )
    return CardVerdict(
        item.hypothesis_id,
        sample,
        yearly,
        holm,
        item.book_claim,
        book,
        CostStressReport(stress_n, stress_mean),
        verdict,
        deciding,
    )


def card_verdicts(
    candles: Candles, family: Sequence[str], inputs: Sequence[CardVerdictInput]
) -> tuple[CardVerdict, ...]:
    """Return card verdicts in family declaration order for shared H1 candles.

    Supply one ×1 card run, baseline, book status and ×2 card run per
    hypothesis ID. Apply Holm to the complete declared family.
    Raise ValueError for duplicate or mismatched IDs, invalid p values,
    or invalid candles or fill indices.
    """
    ordered = _ordered_inputs(family, inputs)
    if not ordered:
        return ()
    if not len(candles.ts):
        raise ValueError("card verdicts require at least one H1 bar")

    session_dates = build_h4(candles).session_dates
    bar_years = _session_years(session_dates)
    gaps = _gap_years(candles, bar_years)
    scored = [tuple(_scored_trades(item.cost_x1)) for item in ordered]
    samples = [
        _sample_rule([trade.r_multiple for trade in trades]) for trades in scored
    ]
    holm = _holm(ordered, samples)
    return tuple(
        _card_verdict(
            item,
            sample,
            _yearly_stability(trades, session_dates, bar_years, gaps),
            holm[item.hypothesis_id],
        )
        for item, trades, sample in zip(ordered, scored, samples, strict=True)
    )
