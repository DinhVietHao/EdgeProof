"""Encode and jointly validate family v2 portfolio observations."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from fractions import Fraction
from typing import cast

from engine.screening import HOLDOUT_START_MS, runner
from engine.screening.accounting import ScenarioResult
from engine.screening.clock import D1Bar, session_bin
from engine.screening.family_v2 import (
    PORTFOLIO_ID,
    PORTFOLIO_MEMBERS,
    SLOT_ID_V2,
    NullInputs,
    parse_null_v2,
    rule_definition_v2,
    v2_calendars,
)
from engine.screening.family_v2_portfolio import Member, PortfolioScore, PortfolioScores
from engine.screening.inference import _MIN_INTERVALS, ScoreWindow
from engine.screening.rules import Rule
from engine.screening.runner import Provenance, _nonnegative, _object

MEMBERS = PORTFOLIO_MEMBERS[PORTFOLIO_ID]
CAVEATS = (
    (
        "null_regime_drift",
        "Regime drift across years can break exchangeability of "
        "joint portfolio blocks within quarter-of-year and ordered availability masks.",
    ),
    (
        "lookback_spans_quarters",
        "R2 lookbacks cross quarter boundaries. Joint block "
        "swaps change member position persistence, carry and flip costs.",
    ),
    (
        "mask_merges_skip_undefined",
        "Each member mask combines skipped month-ends and undefined lookbacks.",
    ),
    (
        "orbit_size_not_exchangeability",
        "The 780-assignment floor measures joint "
        "orbit size. It cannot establish exchangeability.",
    ),
    (
        "lookback_conservative",
        "The quarter-block null is conservative when lookbacks "
        "span the same quarter of the prior year.",
    ),
)
_PRIORITY = ("upstream_inconclusive", "no_mark", "short_sample")
_ACCOUNTING = ("missing_mark", "missing_terminal_mark", "nonpositive_stressed_fill")

type Fields = dict[str, object]
type Contract = tuple[Callable[[object], Fraction], Fields]


def window() -> ScoreWindow:
    """Return the pinned scoring window in UTC ms or raise ValueError on drift."""
    first = date.fromisoformat(str(rule_definition_v2()["first_key"]))
    return ScoreWindow(session_bin(first).close_ms, HOLDOUT_START_MS)


def _identity() -> Fields:
    return {
        "schema": "edgeproof-screen-family-v2-outcome-v1",
        "slot_id": SLOT_ID_V2,
        "rule": Rule.R2.value,
        "portfolio_id": PORTFOLIO_ID,
        "window": runner._window_fields(window()),
        "caveats": list(dict(CAVEATS)),
    }


def _issues(member: Member, scenario: ScenarioResult) -> list[Fields]:
    # Flat books can lack a mark with no accounting issue. Preserve the
    # score-level evidence needed to reconstruct priority without price rows.
    if scenario.issues:
        return [asdict(issue) for issue in scenario.issues]
    points = member.result.checkpoints
    for point in points:
        if point.mark is None:
            return [{"reason": "no_mark", "timestamp_ms": point.timestamp_ms}]
    if len(points) - 1 < _MIN_INTERVALS:
        return [{"reason": "short_sample", "timestamp_ms": points[-1].timestamp_ms}]
    return []


def diagnostics(member: Member, bars: Sequence[D1Bar]) -> Fields:
    """Summarize a member's bid bars, candidates, execution and scenario issues."""
    counts = Counter(record.status for record in member.records)
    return {
        "instrument": member.swap.instrument.value,
        "bars": {"total": len(bars), "eligible": sum(bar.eligible for bar in bars)},
        "rule_records": {key: counts[key] for key in runner._RULE_COUNTS},
        "execution": runner._execution_payload(member.result),
        "x1_issues": _issues(member, member.result.x1),
        "x2_issues": _issues(member, member.result.x2),
    }


def _scenario(score: PortfolioScore) -> Fields:
    fields = runner._score_payload(score, ())
    del fields["issues"]
    fields["member"] = score.member.value if score.member else None
    return fields


def provenance_fields(code: Provenance) -> dict[str, str]:
    """Return the v2 wire names for recorded code and runtime versions."""
    return {
        "commit": code.commit,
        "engine_version": code.engine_version,
        "python": code.python_version,
    }


def encode(
    code: Provenance,
    members: Sequence[Fields],
    scores: PortfolioScores,
    null: NullInputs,
) -> Fields:
    """Build an outcome from exact scores and counts, rejecting invalid nulls."""
    if null.observed_status != scores.x1.status:
        raise ValueError("joint null observed status differs from x1")
    return {
        **_identity(),
        "provenance": provenance_fields(code),
        "members": list(members),
        "x1": _scenario(scores.x1),
        "x2": _scenario(scores.x2),
        "null": {
            "p": null.p,
            "reason": null.reason,
            "assignments": null.orbit,
            "exceedances": null.b,
            "config": null.null_config,
        },
    }


@dataclass(frozen=True)
class Observation:
    """A validated ledger observation with exact scores and probability."""

    code: Provenance
    scores: PortfolioScores
    p: Fraction


def _issue_reason(value: object) -> str | None:
    if type(value) is not list:
        raise ValueError(f"expected member issues array, got {value!r}")
    if not value:
        return None
    for item in value:
        issue = _object(item, ("reason", "timestamp_ms"))
        _nonnegative(issue["timestamp_ms"], "timestamp_ms")
        reason = issue["reason"]
        if len(value) == 1 and reason in ("no_mark", "short_sample"):
            return str(reason)
        if reason not in _ACCOUNTING:
            raise ValueError(f"invalid member issue {reason!r}")
    return "upstream_inconclusive"


@dataclass(frozen=True)
class _Evidence:
    fills: int
    x1: str | None
    x2: str | None


def _member(value: object, index: int) -> _Evidence:
    fields = _object(
        value,
        ("instrument", "bars", "rule_records", "execution", "x1_issues", "x2_issues"),
    )
    name = MEMBERS[index]
    if fields["instrument"] != name.value:
        raise ValueError(f"expected {name}, got {fields['instrument']!r}")
    runner._check_counts(fields["bars"], runner._BAR_COUNTS)
    runner._check_counts(fields["rule_records"], runner._RULE_COUNTS)
    runner._check_execution(fields["execution"])
    bars = cast(dict[str, int], fields["bars"])
    records = cast(dict[str, int], fields["rule_records"])
    execution = cast(dict[str, int], fields["execution"])
    sessions = v2_calendars()[name]
    if bars["total"] != len(sessions) or bars["eligible"] > bars["total"]:
        raise ValueError(f"{name} invalid bars {bars}")
    start = window().start_ms
    expected = sum(s.is_month_end and s.interval.close_ms >= start for s in sessions)
    if sum(records.values()) != expected:
        raise ValueError(f"{name} invalid rule records {records}")
    events = sum(execution[k] for k in ("fills", "expired", "split_end", "no_orders"))
    if (
        events != records["decided"]
        or execution["zero_spread_fills"] > execution["fills"]
    ):
        raise ValueError(f"{name} invalid execution {execution}")
    return _Evidence(
        execution["fills"],
        _issue_reason(fields["x1_issues"]),
        _issue_reason(fields["x2_issues"]),
    )


def _parse_scenario(
    value: object, evidence: list[_Evidence], scenario: str
) -> PortfolioScore:
    fields = _object(value, ("status", "score", "display", "reason", "member"))
    reasons = [m.x1 if scenario == "x1" else m.x2 for m in evidence]
    member = None
    expected = next((reason for reason in _PRIORITY if reason in reasons), None)
    if expected:
        member = MEMBERS[reasons.index(expected)]
    elif not any(m.fills for m in evidence):
        expected = "no_fill"
    if fields["reason"] != expected or fields["member"] != member:
        raise ValueError(f"{scenario} expected reason {expected} and member {member}")
    scenario_fields = {k: v for k, v in fields.items() if k != "member"}
    score = runner._parse_score({**scenario_fields, "issues": []})
    return PortfolioScore(score.score, score.reason, member)


def _probability(value: object, x1: PortfolioScore, contract: Contract) -> Fraction:
    parser, config = contract
    fields = _object(value, ("p", "reason", "assignments", "exceedances", "config"))
    p = parser(fields["p"])
    inputs = NullInputs(
        x1.status,
        fields["reason"],
        fields["p"],
        fields["exceedances"],
        fields["assignments"],
        fields["config"],
    )
    if parse_null_v2(inputs) != p or fields["config"] != config:
        raise ValueError("null differs from the reserved probability contract")
    return p


def parse(payload: object, contract: Contract) -> Observation:
    """Validate a payload against the verified family or raise a slot ValueError."""
    try:
        return _parse(payload, contract)
    except ValueError as error:
        raise ValueError(f"invalid outcome for {SLOT_ID_V2}: {error}") from error


def _parse(payload: object, contract: Contract) -> Observation:
    identity = _identity()
    fields = _object(payload, (*identity, "provenance", "members", "x1", "x2", "null"))
    for key, expected in identity.items():
        if fields[key] != expected:
            raise ValueError(f"invalid {key}: {fields[key]!r}")
    code = _object(fields["provenance"], ("commit", "engine_version", "python"))
    runner._validate_provenance(code["commit"], code["engine_version"], code["python"])
    provenance = Provenance(
        str(code["commit"]), str(code["engine_version"]), str(code["python"])
    )
    members = fields["members"]
    if type(members) is not list or len(members) != len(MEMBERS):
        raise ValueError("expected the ordered portfolio members")
    evidence = [_member(item, i) for i, item in enumerate(members)]
    scores = PortfolioScores(
        _parse_scenario(fields["x1"], evidence, "x1"),
        _parse_scenario(fields["x2"], evidence, "x2"),
    )
    return Observation(
        provenance, scores, _probability(fields["null"], scores.x1, contract)
    )
