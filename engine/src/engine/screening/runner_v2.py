"""Reserve, extract, run and report the single family v2 portfolio slot."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from platform import python_version

from engine.multiple_testing import exact_holm
from engine.screening import HOLDOUT_START_MS, data, ledger, outcome_v2, rules, runner
from engine.screening.accounting import account_screening
from engine.screening.clock import BarWindow, D1Bar, build_d1_bars
from engine.screening.data import FX3_SOURCE_MANIFESTS, Instrument, SwapSpec
from engine.screening.execution import Decision
from engine.screening.family_v2 import (
    FAMILY_ID_V2,
    SLOT_ID_V2,
    null_config_v2,
    rule_definition_v2,
    v2_calendars,
)
from engine.screening.family_v2_portfolio import (
    Member,
    PortfolioScore,
    joint_null,
    score_portfolio,
)
from engine.screening.inference import ScoreWindow, promote
from engine.screening.ledger import (
    FAMILY_V2_MANIFEST,
    LedgerEvent,
    append_event_v2,
    family_manifest_v2,
    verify_ledger_v2,
)
from engine.screening.outcome_v2 import MEMBERS, Contract, Fields, Observation
from engine.screening.rules import Rule, RuleEvaluation
from engine.screening.runner import Provenance

_ROOT = "is-extracts-v2"
_DISCLOSURE = (
    "R2.fx7xau was chosen after reviewing v1 results on the same in-sample period "
    "(before 1640988000000). Five of eight members were also in v1. The two families "
    "declared 39 + 1 = 40 trials cumulatively. V2 tests one slot at alpha 1/20. "
    "Confirmation requires the holdout and a 3–6 month paper run."
)


def reserve(path: Path) -> None:
    """Append the declaration to a missing or empty ledger, else raise ValueError."""
    if runner._exists(path) and verify_ledger_v2(path).records:
        raise ValueError(f"ledger already reserved: {path}")
    event = LedgerEvent("family_reserved", family_manifest_v2())
    append_event_v2(path, event, clock=runner._utc_second)


def _feeds() -> list[tuple[Path, Instrument, runner._Side]]:
    return sorted(
        (runner._extract_path(name, side), name, side)
        for name in MEMBERS
        for side in runner._SIDES
    )


def _manifest(directory: Path, name: Instrument) -> Path:
    return directory / FX3_SOURCE_MANIFESTS.get(name, runner._SOURCE_MANIFEST)


def _root(directory: Path) -> Path:
    root = directory / _ROOT
    for path in (root, *(root / name for name in MEMBERS)):
        if path.is_symlink():
            raise ValueError(f"unexpected extract directory symlink: {path}")
    return root


def extract(data_dir: Path) -> None:
    """Write exclusive IS prefixes and a synced manifest or raise ValueError/OSError."""
    root = _root(data_dir)
    manifest = root / runner._IS_MANIFEST
    feeds = _feeds()
    paths = [root / relative for relative, _, _ in feeds]
    existing = [str(path) for path in (*paths, manifest) if runner._exists(path)]
    if existing:
        raise ValueError(f"extract destinations already exist: {', '.join(existing)}")
    lines = []
    for relative, name, side in feeds:
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
        digest = data.extract_is(
            data.source_path(data_dir, name, side),
            name,
            _manifest(data_dir, name),
            destination,
        )
        lines.append(f"{digest}  {relative.as_posix()}\n")
    runner._write_exclusive(manifest, "".join(lines).encode("ascii"), sync=True)


def _extract_digests(root: Path) -> dict[str, str]:
    manifest = root / runner._IS_MANIFEST
    feeds = _feeds()
    for path in (manifest, *(root / relative for relative, _, _ in feeds)):
        if path.is_symlink():
            raise ValueError(f"unexpected extract symlink: {path}")
    lines = manifest.read_bytes().splitlines(keepends=True)
    digests = {}
    for number, (relative, _, _) in enumerate(feeds, 1):
        line = lines[number - 1] if number <= len(lines) else b""
        match = runner._IS_LINE.fullmatch(line)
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


def _source_digests(directory: Path) -> dict[str, str]:
    digests = {}
    for _, name, side in _feeds():
        source = data.source_path(directory, name, side)
        lookup = (
            data._fx3_manifest_digest
            if name in FX3_SOURCE_MANIFESTS
            else data._manifest_digest
        )
        digests[source.name] = lookup(_manifest(directory, name), source).lower()
    return digests


def _groups(
    sources: dict[str, str], extracts: dict[str, str], window: ScoreWindow
) -> Fields:
    definition = rule_definition_v2()
    return {
        "schema": "edgeproof-trial-fp-v2",
        "slot_id": SLOT_ID_V2,
        "data": {
            "cut_ms": HOLDOUT_START_MS,
            "source_sha256": sources,
            "is_extract_sha256": extracts,
        },
        "slice": {
            "schedule_version": FAMILY_V2_MANIFEST.schedule_version,
            "rule_def_sha256": ledger._digest(definition),
            "first_key": definition["first_key"],
            **runner._window_fields(window),
        },
        "cost": {
            "version": FAMILY_V2_MANIFEST.cost_version,
            "swap_sha256": data.SWAP_SNAPSHOT_SHA256,
        },
        "null": null_config_v2(),
    }


def _fingerprint(groups: Fields, provenance: Provenance) -> str:
    code = {"commit": provenance.commit, "engine_version": provenance.engine_version}
    return ledger._digest({**groups, "code": code})


def _candidates(
    name: Instrument, bars: Sequence[D1Bar], window: ScoreWindow
) -> RuleEvaluation:
    sessions = v2_calendars()[name]
    # Validate bars against their anchored feed schedule. Only the shared
    # calendar supplies ordinals for the portfolio lookbacks.
    closes = rules._eligible_closes(runner._calendar(name, {}), bars)
    months = tuple(s for s in sessions if s.is_month_end)
    records = tuple(
        rules._candidate(
            f"{Rule.R2}.{name}",
            Rule.R2,
            session,
            rules._endpoint_keys(Rule.R2, sessions, months, i),
            closes,
        )
        for i, session in enumerate(months)
        if window.start_ms <= session.interval.close_ms <= window.end_ms
    )
    decisions = tuple(
        Decision(r.timestamp_ms, r.target_thirds)
        for r in records
        if r.target_thirds is not None
    )
    return RuleEvaluation(records, decisions)


def _evaluate_member(
    root: Path, swap: SwapSpec, window: ScoreWindow
) -> tuple[Member, Fields]:
    name = swap.instrument
    first = max(map(rules.permitted_first_key, MEMBERS))
    bounds = BarWindow(first, runner._LAST_KEY, HOLDOUT_START_MS)
    bid = data.read_is(root / runner._extract_path(name, "bid"), name)
    bars = build_d1_bars(name, bid, bounds).bars
    evaluation = _candidates(name, bars, window)
    result = account_screening(
        window.split, swap, evaluation.decisions, runner._paired(root, name)
    )
    member = Member(swap, result, evaluation.records, runner._paired(root, name))
    return member, outcome_v2.diagnostics(member, bars)


def _evaluate(
    root: Path,
    swaps: dict[Instrument, SwapSpec],
    window: ScoreWindow,
    code: Provenance,
    fingerprint: str,
) -> Fields:
    members = []
    diagnostics = []
    for name in MEMBERS:
        member, fields = _evaluate_member(root, swaps[name], window)
        members.append(member)
        diagnostics.append(fields)
    scores = score_portfolio(members)
    null = joint_null(members, fingerprint)
    return outcome_v2.encode(code, diagnostics, scores, null)


@dataclass(frozen=True)
class _Reservation:
    head: str | None
    contract: Contract
    observation: Observation | None
    fingerprint: str | None


def _read(path: Path) -> _Reservation:
    try:
        verified = verify_ledger_v2(path)
    except FileNotFoundError as error:
        raise ValueError(f"missing v2 reservation: {path}") from error
    runner._check_reservation(verified, family_manifest_v2())
    if verified.records[0]["family_id"] != FAMILY_ID_V2:
        raise ValueError(f"expected {FAMILY_ID_V2}")
    contract = runner.probability_contract(verified)
    record = runner._existing_outcomes(verified).get(SLOT_ID_V2)
    if record is None:
        return _Reservation(verified.head, contract, None, None)
    observation = outcome_v2.parse(record["payload"], contract)
    return _Reservation(verified.head, contract, observation, record["fingerprint"])


def _resume(groups: Fields, reservation: _Reservation) -> bool:
    if reservation.observation is None:
        return False
    if _fingerprint(groups, reservation.observation.code) != reservation.fingerprint:
        raise ValueError(f"fingerprint conflict for {SLOT_ID_V2}")
    return True


def run(data_dir: Path, path: Path) -> str:
    """Record the portfolio or resume it, raising ValueError on invalid inputs.

    Verify opaque files before the ledger. A recorded trial binds current inputs
    to its stored code version. Only new observations require the current HEAD.
    """
    root = _root(data_dir)
    extracts = _extract_digests(root)
    sources = _source_digests(data_dir)
    swaps = data.load_swap_snapshot(data_dir / runner._SWAP_PATH)
    with runner._slot_context(SLOT_ID_V2):
        window = outcome_v2.window()
        groups = _groups(sources, extracts, window)
        reservation = _read(path)
        if _resume(groups, reservation):
            return "already_recorded"
        code = Provenance(runner._clean_head(), version("engine"), python_version())
        runner._validate_provenance(
            code.commit, code.engine_version, code.python_version
        )
        fingerprint = _fingerprint(groups, code)
        payload = _evaluate(root, swaps, window, code, fingerprint)
        outcome_v2.parse(payload, reservation.contract)
        event = LedgerEvent("outcome", payload, SLOT_ID_V2, fingerprint)
        runner._check_head(runner._clean_head, code.commit)
        append_event_v2(path, event, clock=runner._utc_second)
        return "recorded"


def _summary(score: PortfolioScore | None) -> Fields:
    member = score.member.value if score and score.member else None
    return {**runner._score_summary(score), "member": member}


def _report(reservation: _Reservation) -> Fields:
    total, size, alpha = ledger.family_v2_disclosure()
    observed = reservation.observation
    scores = observed.scores if observed else None
    p = observed.p if observed else Fraction(1)
    (holm,) = exact_holm((p,), alpha)
    provenance = None
    if observed:
        provenance = {
            **outcome_v2.provenance_fields(observed.code),
            "fingerprint": reservation.fingerprint,
        }
    return {
        "schema": "edgeproof-screen-report-v2",
        "ledger_head": reservation.head,
        "complete": observed is not None,
        "slot": {
            "slot_id": SLOT_ID_V2,
            "status": "defined",
            "recorded": observed is not None,
            "x1": _summary(scores.x1 if scores else None),
            "x2": _summary(scores.x2 if scores else None),
            "p": str(p),
            "adjusted_p": str(holm.adjusted_p),
            "reject": holm.reject,
            "promoted": scores is not None and promote(scores, holm),
        },
        "provenance": provenance,
        "caveats": dict(outcome_v2.CAVEATS),
        "disclosure": {
            "cumulative_trials": total,
            "v1_trials": total - size,
            "v2_family_size": size,
            "alpha": str(alpha),
            "selected_after_v1": True,
            "shared_members": [
                m.value for m in MEMBERS if m in rules.rule_instruments(Rule.R2)
            ],
            "text": _DISCLOSURE,
        },
    }


def report(path: Path, out: Path) -> None:
    """Write canonical JSON from a verified ledger or raise ValueError/OSError."""
    reservation = _read(path)
    if runner._exists(out):
        raise FileExistsError(f"report destination exists: {out}")
    runner._write_exclusive(out, ledger._canonical(_report(reservation)) + b"\n")


def main(argv: Sequence[str] | None = None) -> None:
    """Dispatch injected CLI paths, propagating content and I/O failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("reserve", "extract", "run", "report"):
        sub = commands.add_parser(command)
        if command != "extract":
            sub.add_argument("--ledger", type=Path, required=True)
        if command in ("extract", "run"):
            sub.add_argument("--data-dir", type=Path, required=True)
        if command == "report":
            sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "reserve":
        reserve(args.ledger)
    elif args.command == "extract":
        extract(args.data_dir)
    elif args.command == "run":
        print(SLOT_ID_V2, run(args.data_dir, args.ledger))
    else:
        report(args.ledger, args.out)


if __name__ == "__main__":
    main()
