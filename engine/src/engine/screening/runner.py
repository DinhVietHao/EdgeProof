"""Extract in-sample quotes, run the registered screening slots, and report."""

import argparse
import errno
import os
import re
import subprocess
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from fractions import Fraction
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from typing import Literal, TypedDict, cast

from engine.screening import HOLDOUT_START_MS
from engine.screening.accounting import Inconclusive, ScreeningResult, account_screening
from engine.screening.clock import (
    SCHEDULE_VERSION,
    BarWindow,
    build_d1_bars,
    session_calendar,
    session_key,
)
from engine.screening.data import (
    _MANIFEST_LINE,
    SWAP_SNAPSHOT_SHA256,
    Instrument,
    M1Pair,
    SwapSpec,
    extract_is,
    load_swap_snapshot,
    pair_minutes,
    read_is,
    source_path,
)
from engine.screening.family_v2 import (
    FAMILY_ID_V2,
    null_config_v2,
    parse_probability_v2,
)
from engine.screening.inference import (
    BlockNullResult,
    ObservedScores,
    ScenarioScore,
    ScoreReason,
    ScoreWindow,
    block_null,
    build_replay_tape,
    family_holm,
    promote,
    score_observed,
    score_window,
)
from engine.screening.ledger import (
    FAMILY_ID,
    FAMILY_V1_OUTCOME_SCHEMA,
    LedgerEvent,
    LedgerRecord,
    VerifiedLedger,
    _canonical,
    append_event,
    family_manifest,
    verify_ledger,
)
from engine.screening.rules import (
    Rule,
    RuleCalendar,
    RuleStatus,
    evaluate_rule,
    permitted_first_key,
    rule_instruments,
)

_EXTRACT_DIR = "is-extracts"
_IS_MANIFEST = "IS-MANIFEST.sha256"
_SOURCE_MANIFEST = Path("dukascopy", "MANIFEST.sha256")
_SWAP_PATH = Path("swaps", "edgeproof-swaps-20261210-1003-v2.tsv")
_LAST_KEY = session_key(HOLDOUT_START_MS - 1)
_COMMIT = re.compile(r"[0-9a-f]{40}")
_HEX_SCORE = re.compile(r"(?:0x0/0x1|-?0x[1-9a-f][0-9a-f]*/0x[1-9a-f][0-9a-f]*)")
_SCORE_ABS_LIMIT = 10**6
_DECIMAL_PROBABILITY = re.compile(r"-?[0-9]+(/[1-9][0-9]*)?")
_MAX_PROBABILITY_LENGTH = 9
_IS_LINE = re.compile(rb"([0-9a-f]{64})  ([^\r\n]+)\n")
_OUTCOME_SCHEMA = FAMILY_V1_OUTCOME_SCHEMA
_DRAWS = 999
_MIN_ORBIT = 780
_CAVEATS = (
    (
        "null_regime_drift",
        "The quarter-block null assumes target blocks are exchangeable across years "
        "within quarter-of-year and availability mask; regime drift across years "
        "can violate this.",
    ),
    (
        "lookback_spans_quarters",
        "R1–R3 lookbacks span quarter boundaries, so block swaps change position "
        "persistence and carry and flip costs.",
    ),
    (
        "mask_merges_skip_undefined",
        "The availability mask merges skipped month-ends and undefined lookbacks.",
    ),
    (
        "orbit_size_not_exchangeability",
        "The 780-assignment floor measures orbit size, not exchangeability.",
    ),
)
_CAVEAT_IDS = tuple(key for key, _ in _CAVEATS)
_BAR_COUNTS = ("total", "eligible")
_RULE_COUNTS: tuple[RuleStatus, ...] = (
    "decided",
    "skipped_month_end",
    "undefined_lookback",
)
_EXECUTION_COUNTS = ("fills", "zero_spread_fills", "expired", "split_end", "no_orders")

type _Side = Literal["bid", "ask"]
type _RunStatus = Literal["recorded", "already_recorded"]
_SIDES: tuple[_Side, ...] = ("bid", "ask")


@dataclass(frozen=True, slots=True)
class Provenance:
    """The clean Git commit and engine and Python versions injected into a run."""

    commit: str
    engine_version: str
    python_version: str


class _Slot(TypedDict):
    slot_id: str
    status: str


class _Definition(TypedDict):
    rule: str
    instrument: str
    first_key: str


class _DefinedSlot(_Slot):
    definition: _Definition
    sha256: str


@dataclass(frozen=True, slots=True)
class _Trial:
    rule: Rule
    calendar: RuleCalendar
    bars: BarWindow
    score: ScoreWindow
    fingerprint: str


def _extract_path(instrument: Instrument, side: _Side) -> Path:
    return Path(instrument, f"{instrument}-m1-{side}-is-v1.csv")


def _feeds() -> list[tuple[Path, Instrument, _Side]]:
    instruments = {instrument for rule in Rule for instrument in rule_instruments(rule)}
    return sorted(
        [
            (_extract_path(instrument, side), instrument, side)
            for instrument in instruments
            for side in _SIDES
        ],
        key=lambda entry: entry[0].as_posix().encode("ascii"),
    )


def _exists(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


@contextmanager
def _descriptor(path: Path, flags: int, mode: int = 0o644) -> Iterator[int]:
    fd = os.open(path, flags, mode)
    try:
        yield fd
    except BaseException:
        with suppress(OSError):
            os.close(fd)
        raise
    else:
        os.close(fd)


def _write_exclusive(path: Path, content: bytes, *, sync: bool = False) -> None:
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW
    with _descriptor(path, flags) as fd:
        if os.write(fd, content) != len(content):
            raise OSError(errno.EIO, "short write", path)
        if sync:
            os.fsync(fd)
    if sync:
        with _descriptor(path.parent, os.O_RDONLY | os.O_DIRECTORY) as directory:
            os.fsync(directory)


def extract(data_dir: Path) -> None:
    """Write new IS extracts and their manifest to the injected data directory.

    Raise ValueError for existing destinations or invalid source contents.
    Propagate I/O errors and leave any previously completed files in place.
    """
    root = data_dir / _EXTRACT_DIR
    manifest = root / _IS_MANIFEST
    feeds = _feeds()
    destinations = [root / relative for relative, _, _ in feeds]
    if existing := [str(path) for path in (*destinations, manifest) if _exists(path)]:
        raise ValueError(f"extract destinations already exist: {', '.join(existing)}")

    root.mkdir(mode=0o755, parents=True, exist_ok=True)
    lines = []
    for relative, instrument, side in feeds:
        destination = root / relative
        destination.parent.mkdir(mode=0o755, exist_ok=True)
        digest = extract_is(
            source_path(data_dir, instrument, side),
            instrument,
            data_dir / _SOURCE_MANIFEST,
            destination,
        )
        lines.append(f"{digest}  {relative.as_posix()}\n")
    _write_exclusive(manifest, "".join(lines).encode("ascii"), sync=True)


def _extract_digests(root: Path) -> dict[str, str]:
    manifest = root / _IS_MANIFEST
    lines = manifest.read_bytes().splitlines(keepends=True)
    feeds = _feeds()
    digests = {}
    for number, (relative, _, _) in enumerate(feeds, 1):
        line = lines[number - 1] if number <= len(lines) else b""
        match = _IS_LINE.fullmatch(line)
        if match is None or match[2] != relative.as_posix().encode("ascii"):
            raise ValueError(f"{manifest}: line {number}: expected {relative}")
        digests[relative.name] = match[1].decode("ascii")
    if len(lines) > len(feeds):
        raise ValueError(f"{manifest}: line {len(feeds) + 1}: unexpected entry")
    for relative, _, _ in feeds:
        path = root / relative
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != digests[relative.name]:
            raise ValueError(f"{path}: SHA256 mismatch")
    return digests


def _source_digests(data_dir: Path) -> dict[str, str]:
    manifest = data_dir / _SOURCE_MANIFEST
    wanted = {source_path(data_dir, ins, side).name for _, ins, side in _feeds()}
    digests = {}
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        match = _MANIFEST_LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"{manifest}: line {number}: invalid SHA256 entry")
        basename = Path(match[2]).name
        if basename not in wanted:
            continue
        if basename in digests:
            raise ValueError(f"{manifest}: line {number}: duplicate {basename}")
        digests[basename] = match[1].lower()
    if missing := wanted - digests.keys():
        raise ValueError(
            f"{manifest}: missing entries for {', '.join(sorted(missing))}"
        )
    return digests


def _window_fields(window: ScoreWindow) -> dict[str, int]:
    return {
        "score_start_ms": window.start_ms,
        "split_start_ms": window.split.start_ms,
        "split_end_ms": window.split.end_ms,
    }


def _fingerprint(
    slot: _DefinedSlot,
    window: ScoreWindow,
    provenance: Provenance,
    source: dict[str, str],
    extracts: dict[str, str],
) -> str:
    return sha256(
        _canonical(
            {
                "schema": "edgeproof-trial-fp-v1",
                "slot_id": slot["slot_id"],
                "code": {
                    "commit": provenance.commit,
                    "engine_version": provenance.engine_version,
                },
                "data": {
                    "cut_ms": HOLDOUT_START_MS,
                    "source_sha256": source,
                    "is_extract_sha256": extracts,
                },
                "slice": {
                    "schedule_version": SCHEDULE_VERSION,
                    "rule_def_sha256": slot["sha256"],
                    "first_key": slot["definition"]["first_key"],
                    **_window_fields(window),
                },
                "cost": {
                    "version": "edgeproof-screen-cost-v1",
                    "swap_sha256": SWAP_SNAPSHOT_SHA256,
                },
                "null": _null_config_v1(),
            }
        )
    ).hexdigest()


@contextmanager
def _slot_context(slot_id: str) -> Iterator[None]:
    try:
        yield
    except BaseException as error:
        error.add_note(f"slot {slot_id}")
        raise


def _calendar(
    instrument: Instrument, cache: dict[Instrument, RuleCalendar]
) -> RuleCalendar:
    if instrument not in cache:
        sessions = session_calendar(
            instrument, permitted_first_key(instrument), _LAST_KEY
        )
        cache[instrument] = RuleCalendar(instrument, _LAST_KEY, sessions)
    return cache[instrument]


def _trials(
    manifest: dict[str, object],
    data_dir: Path,
    provenance: Provenance,
    source: dict[str, str],
    extracts: dict[str, str],
) -> dict[str, _Trial]:
    # family_manifest() owns and constructs the declaration schema.
    slots = cast(list[_Slot], manifest["slots"])
    calendars: dict[Instrument, RuleCalendar] = {}
    trials = {}
    for entry in slots:
        if entry["status"] != "defined":
            continue
        slot = cast(_DefinedSlot, entry)
        slot_id = slot["slot_id"]
        with _slot_context(slot_id):
            rule = Rule(slot["definition"]["rule"])
            instrument = Instrument(slot["definition"]["instrument"])
            first = permitted_first_key(instrument)
            calendar = _calendar(instrument, calendars)
            window = score_window(rule, calendar, HOLDOUT_START_MS)
            source_names = [
                source_path(data_dir, instrument, side).name for side in _SIDES
            ]
            extract_names = [_extract_path(instrument, side).name for side in _SIDES]
            fingerprint = _fingerprint(
                slot,
                window,
                provenance,
                {name: source[name] for name in source_names},
                {name: extracts[name] for name in extract_names},
            )
            bars = BarWindow(first, _LAST_KEY, HOLDOUT_START_MS, in_sample=True)
            trials[slot_id] = _Trial(rule, calendar, bars, window, fingerprint)
    return trials


def _paired(root: Path, instrument: Instrument) -> Iterator[M1Pair]:
    return pair_minutes(
        read_is(root / _extract_path(instrument, "bid"), instrument),
        read_is(root / _extract_path(instrument, "ask"), instrument),
    )


def _check_score_domain(score: Fraction | None) -> None:
    if score is not None and not abs(score) < _SCORE_ABS_LIMIT:
        raise ValueError(f"exact score must satisfy abs(score) < {_SCORE_ABS_LIMIT}")


def _encode_exact_score(score: Fraction) -> str:
    return f"{score.numerator:#x}/{score.denominator:#x}"


def _score_payload(
    score: ScenarioScore, issues: tuple[Inconclusive, ...]
) -> dict[str, object]:
    _check_score_domain(score.score)
    return {
        "status": score.status,
        "score": _encode_exact_score(score.score) if score.score is not None else None,
        "display": score.display,
        "reason": score.reason,
        "issues": [asdict(issue) for issue in issues],
    }


def _execution_payload(result: ScreeningResult) -> dict[str, object]:
    expiries = Counter(event.reason for event in result.expiries)
    return {
        "fills": len(result.fills),
        "zero_spread_fills": sum(fill.zero_spread for fill in result.fills),
        "expired": expiries["expired"],
        "split_end": expiries["split_end"],
        "no_orders": len(result.no_orders),
        "wait_ms_max": max((fill.wait_ms for fill in result.fills), default=None),
    }


def _null_payload(null: BlockNullResult) -> dict[str, object]:
    return {
        "p": str(null.p),
        "reason": null.reason,
        "assignments": null.assignments,
        "exceedances": null.exceedances,
    }


def _evaluate(
    slot_id: str,
    trial: _Trial,
    root: Path,
    swap: SwapSpec,
    provenance: Provenance,
) -> dict[str, object]:
    instrument = trial.calendar.instrument
    bid = read_is(root / _extract_path(instrument, "bid"), instrument)
    bars = build_d1_bars(instrument, bid, trial.bars).bars
    window = trial.score
    evaluation = evaluate_rule(trial.rule, trial.calendar, bars, window.split)
    result = account_screening(
        window.split,
        swap,
        evaluation.decisions,
        _paired(root, instrument),
    )
    observed = score_observed(window, result)
    tape = build_replay_tape(
        window,
        swap,
        (decision.timestamp_ms for decision in evaluation.decisions),
        _paired(root, instrument),
    )
    null = block_null(tape, evaluation.records, observed.x1, trial.fingerprint)
    counts = Counter(record.status for record in evaluation.records)
    return {
        "schema": _OUTCOME_SCHEMA,
        "slot_id": slot_id,
        "rule": trial.rule.value,
        "instrument": instrument.value,
        "provenance": asdict(provenance),
        "window": _window_fields(window),
        "bars": {"total": len(bars), "eligible": sum(bar.eligible for bar in bars)},
        "rule_records": {status: counts[status] for status in _RULE_COUNTS},
        "execution": _execution_payload(result),
        "x1": _score_payload(observed.x1, result.x1.issues),
        "x2": _score_payload(observed.x2, result.x2.issues),
        "null": _null_payload(null),
        "caveats": list(_CAVEAT_IDS),
    }


def _check_reservation(ledger: VerifiedLedger, manifest: dict[str, object]) -> None:
    if not ledger.records:
        raise ValueError("ledger requires a family reservation at record 0")
    first = ledger.records[0]
    if first["event"] != "family_reserved" or _canonical(
        first["payload"]
    ) != _canonical(manifest):
        raise ValueError("ledger record 0 differs from the family reservation")


def _existing_outcomes(ledger: VerifiedLedger) -> dict[str, LedgerRecord]:
    return {
        record["slot_id"]: record
        for record in ledger.records
        if record["event"] == "outcome" and record["slot_id"] is not None
    }


def _validate_provenance(commit: object, engine: object, python: object) -> None:
    if type(commit) is not str or _COMMIT.fullmatch(commit) is None:
        raise ValueError(f"invalid commit {commit!r}")
    if type(engine) is not str or not engine or type(python) is not str or not python:
        raise ValueError(f"invalid engine or Python version: {engine!r}, {python!r}")


def _check_head(check_head: Callable[[], str] | None, commit: str) -> None:
    if check_head is not None and check_head() != commit:
        raise ValueError("Git HEAD changed during screening")


def run(
    data_dir: Path,
    ledger: Path,
    *,
    provenance: Provenance,
    clock: Callable[[], str],
    check_head: Callable[[], str] | None = None,
) -> dict[str, _RunStatus]:
    """Resume screening and return each defined slot's recording status.

    Inject the data directory, ledger path, UTC second clock and code provenance.
    If supplied, check_head must return the clean commit before each outcome.
    Raise ValueError for invalid inputs or conflicts and propagate I/O errors.
    """
    _validate_provenance(
        provenance.commit, provenance.engine_version, provenance.python_version
    )
    root = data_dir / _EXTRACT_DIR
    extracts = _extract_digests(root)
    sources = _source_digests(data_dir)
    swap = load_swap_snapshot(data_dir / _SWAP_PATH)

    manifest = family_manifest()
    trials = _trials(manifest, data_dir, provenance, sources, extracts)

    try:
        verified = verify_ledger(ledger)
    except FileNotFoundError:
        verified = VerifiedLedger(())
    if verified.records:
        _check_reservation(verified, manifest)
    existing = _existing_outcomes(verified)
    for slot_id, record in existing.items():
        trial = trials.get(slot_id)
        if trial is None or record["fingerprint"] != trial.fingerprint:
            error = ValueError(f"fingerprint conflict for {slot_id}")
            error.add_note(f"slot {slot_id}")
            raise error
    if not verified.records:
        append_event(ledger, LedgerEvent("family_reserved", manifest), clock=clock)

    statuses: dict[str, _RunStatus] = {}
    for slot_id, trial in trials.items():
        if slot_id in existing:
            statuses[slot_id] = "already_recorded"
            continue
        with _slot_context(slot_id):
            payload = _evaluate(
                slot_id, trial, root, swap[trial.calendar.instrument], provenance
            )
            _check_head(check_head, provenance.commit)
            event = LedgerEvent("outcome", payload, slot_id, trial.fingerprint)
            append_event(ledger, event, clock=clock)
        statuses[slot_id] = "recorded"
    return statuses


def _object(value: object, fields: Sequence[str]) -> dict[str, object]:
    if type(value) is not dict or value.keys() != set(fields):
        raise ValueError(f"expected object with fields {', '.join(fields)}")
    return value


def _nonnegative(value: object, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {field}: {value!r}")
    return value


def _decode_exact_score(value: object) -> Fraction:
    if type(value) is not str or _HEX_SCORE.fullmatch(value) is None:
        raise ValueError("invalid hexadecimal score")
    numerator, denominator = value.split("/")
    denominator_int = int(denominator, 16)
    exact = Fraction(int(numerator, 16), denominator_int)
    if exact.denominator != denominator_int:
        raise ValueError("hexadecimal score must be in lowest terms")
    return exact


def _null_config_v1() -> dict[str, object]:
    return {
        "version": "edgeproof-screen-null-v1",
        "domain": "EdgeProof/B-99-1/null/v1",
        "draws": _DRAWS,
        "min_orbit": _MIN_ORBIT,
    }


def probability_contract(
    ledger: VerifiedLedger,
) -> tuple[Callable[[object], Fraction], dict[str, object]]:
    """Return the reserved family's p parser and config or raise ValueError."""
    if not ledger.records:
        raise ValueError("ledger requires a family reservation at record 0")
    family = ledger.records[0]["family_id"]
    if family == FAMILY_ID_V2:
        return parse_probability_v2, null_config_v2()
    if family == FAMILY_ID:
        return _parse_probability, _null_config_v1()
    raise ValueError(f"unknown ledger family {family!r}")


def _parse_probability(value: object) -> Fraction:
    if type(value) is not str:
        raise ValueError("probability must be a decimal fraction string")
    if len(value) > _MAX_PROBABILITY_LENGTH:
        raise ValueError("probability string is too long")
    if _DECIMAL_PROBABILITY.fullmatch(value) is None:
        raise ValueError(f"invalid decimal probability {value!r}")
    exact = Fraction(value)
    if str(exact) != value:
        raise ValueError(f"noncanonical decimal probability {value!r}")
    return exact


def _parse_score(value: object) -> ScenarioScore:
    fields = _object(value, ("status", "score", "display", "reason", "issues"))
    stored_score = fields["score"]
    score = _decode_exact_score(stored_score) if stored_score is not None else None
    _check_score_domain(score)
    # ScenarioScore validates the reason and its consistency with the score.
    scenario = ScenarioScore(score, cast(ScoreReason | None, fields["reason"]))
    if fields["status"] != scenario.status or fields["display"] != scenario.display:
        raise ValueError("score status or display differs from the exact score")
    issues = fields["issues"]
    if type(issues) is not list:
        raise ValueError("score issues must be an array")
    if issues and scenario.reason != "upstream_inconclusive":
        raise ValueError("score issues require an upstream_inconclusive score")
    for value in issues:
        issue = _object(value, ("reason", "timestamp_ms"))
        if issue["reason"] not in (
            "missing_mark",
            "missing_terminal_mark",
            "nonpositive_stressed_fill",
        ):
            raise ValueError(f"invalid score issue reason {issue['reason']!r}")
        _nonnegative(issue["timestamp_ms"], "issue timestamp_ms")
    return scenario


def _parse_null(value: object, x1: ScenarioScore) -> Fraction:
    fields = _object(value, ("p", "reason", "assignments", "exceedances"))
    p = _parse_probability(fields["p"])
    reason = fields["reason"]
    if reason not in (
        None,
        "observed_inconclusive",
        "small_orbit",
        "null_invalid",
    ):
        raise ValueError(f"invalid null reason {reason!r}")
    if (x1.score is None) != (reason == "observed_inconclusive"):
        raise ValueError("null reason does not match x1 score status")
    exceedances_value = fields["exceedances"]
    if reason is not None and (p != 1 or exceedances_value is not None):
        raise ValueError("null reason requires p = 1 and null exceedances")
    assignments_value = fields["assignments"]
    if reason == "observed_inconclusive":
        if assignments_value is not None:
            raise ValueError("inconclusive observed score must have null assignments")
        return p

    assignments = _nonnegative(assignments_value, "null assignments")
    if (assignments < _MIN_ORBIT) != (reason == "small_orbit"):
        raise ValueError(
            f"null assignments {assignments} do not match reason {reason!r}"
        )
    if reason is None:
        exceedances = _nonnegative(exceedances_value, "null exceedances")
        if exceedances > _DRAWS or p != Fraction(1 + exceedances, 1 + _DRAWS):
            raise ValueError(
                f"invalid completed null p {p} with {exceedances} exceedances"
            )
    return p


def _check_counts(value: object, fields: Sequence[str]) -> None:
    for key, count in _object(value, fields).items():
        _nonnegative(count, key)


def _check_execution(value: object) -> None:
    fields = _object(value, (*_EXECUTION_COUNTS, "wait_ms_max"))
    for key in _EXECUTION_COUNTS:
        _nonnegative(fields[key], key)
    wait = fields["wait_ms_max"]
    if fields["fills"]:
        _nonnegative(wait, "wait_ms_max")
    elif wait is not None:
        raise ValueError("wait_ms_max must be null without fills")


def _parse_outcome(
    slot: _DefinedSlot, value: object
) -> tuple[ObservedScores, Fraction]:
    fields = _object(
        value,
        (
            "schema",
            "slot_id",
            "rule",
            "instrument",
            "provenance",
            "window",
            "bars",
            "rule_records",
            "execution",
            "x1",
            "x2",
            "null",
            "caveats",
        ),
    )
    if (
        fields["schema"] != _OUTCOME_SCHEMA
        or fields["slot_id"] != slot["slot_id"]
        or fields["rule"] != slot["definition"]["rule"]
        or fields["instrument"] != slot["definition"]["instrument"]
        or fields["caveats"] != list(_CAVEAT_IDS)
    ):
        raise ValueError("wrong outcome schema, slot identity, or caveats")
    provenance = _object(
        fields["provenance"], ("commit", "engine_version", "python_version")
    )
    _validate_provenance(
        provenance["commit"], provenance["engine_version"], provenance["python_version"]
    )
    window = _object(
        fields["window"], ("score_start_ms", "split_start_ms", "split_end_ms")
    )
    score_window = ScoreWindow(
        _nonnegative(window["score_start_ms"], "score_start_ms"),
        _nonnegative(window["split_end_ms"], "split_end_ms"),
    )
    if (
        _nonnegative(window["split_start_ms"], "split_start_ms")
        != score_window.split.start_ms
    ):
        raise ValueError("split start does not match the score window")
    _check_counts(fields["bars"], _BAR_COUNTS)
    _check_counts(fields["rule_records"], _RULE_COUNTS)
    _check_execution(fields["execution"])
    scores = ObservedScores(_parse_score(fields["x1"]), _parse_score(fields["x2"]))
    return scores, _parse_null(fields["null"], scores.x1)


def _score_summary(score: ScenarioScore | None) -> dict[str, str | None]:
    return {
        "display": score.display if score is not None else None,
        "reason": score.reason if score is not None else None,
    }


def _parse_report_outcome(
    slot: _DefinedSlot, payload: object
) -> tuple[ObservedScores, Fraction]:
    try:
        return _parse_outcome(slot, payload)
    except ValueError as error:
        raise ValueError(f"invalid outcome for {slot['slot_id']}: {error}") from error


def report(ledger: Path, out: Path) -> None:
    """Write a new canonical report to out from the injected ledger path.

    Raise ValueError for invalid reservations or outcome payloads and propagate
    I/O errors, including a report destination that already exists.
    """
    verified = verify_ledger(ledger)
    manifest = family_manifest()
    _check_reservation(verified, manifest)
    slots = cast(list[_Slot], manifest["slots"])
    outcomes = _existing_outcomes(verified)
    observed = {}
    p_values = {}
    for slot in slots:
        slot_id = slot["slot_id"]
        if slot["status"] != "defined" or slot_id not in outcomes:
            continue
        observed[slot_id], p_values[slot_id] = _parse_report_outcome(
            cast(_DefinedSlot, slot),
            outcomes[slot_id]["payload"],
        )

    adjustments = family_holm(p_values)
    summaries = []
    for slot in slots:
        slot_id = slot["slot_id"]
        scores = observed.get(slot_id)
        holm = adjustments[slot_id]
        summaries.append(
            {
                "slot_id": slot_id,
                "status": slot["status"],
                "recorded": scores is not None,
                "x1": _score_summary(scores.x1 if scores is not None else None),
                "x2": _score_summary(scores.x2 if scores is not None else None),
                "p": str(p_values.get(slot_id, Fraction(1))),
                "adjusted_p": str(holm.adjusted_p),
                "reject": holm.reject,
                "promoted": scores is not None and promote(scores, holm),
            }
        )
    payload = {
        "schema": "edgeproof-screen-report-v1",
        "ledger_head": verified.head,
        "complete": all(
            slot["slot_id"] in observed for slot in slots if slot["status"] == "defined"
        ),
        "slots": summaries,
        "caveats": dict(_CAVEATS),
    }
    _write_exclusive(out, _canonical(payload) + b"\n")


def _git(*args: str) -> str:
    return subprocess.run(
        [
            "git",
            "--no-optional-locks",
            "-C",
            str(Path(__file__).resolve().parent),
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _clean_head() -> str:
    if status := _git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError(
            f"screening requires a clean Git worktree. Dirty entries:\n{status}"
        )
    return _git("rev-parse", "HEAD")


def _utc_second() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI paths and dispatch, propagating validation and I/O errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract_parser = commands.add_parser("extract")
    extract_parser.add_argument("--data-dir", type=Path, required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--data-dir", type=Path, required=True)
    run_parser.add_argument("--ledger", type=Path, required=True)
    report_parser = commands.add_parser("report")
    report_parser.add_argument("--ledger", type=Path, required=True)
    report_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "extract":
        extract(args.data_dir)
    elif args.command == "run":
        provenance = Provenance(_clean_head(), version("engine"), python_version())
        statuses = run(
            args.data_dir,
            args.ledger,
            provenance=provenance,
            clock=_utc_second,
            check_head=_clean_head,
        )
        for slot_id, status in statuses.items():
            print(f"{slot_id} {status}")
    else:
        report(args.ledger, args.out)


if __name__ == "__main__":
    main()
