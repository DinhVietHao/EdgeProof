"""Synthetic runner entry points, wire formats and failure ordering."""

import ast
import json
import os
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from datetime import date
from decimal import Decimal
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from random import Random
from stat import S_IMODE, S_ISDIR
from typing import NoReturn, cast

import pytest
from engine.screening import HOLDOUT_START_MS, MINUTE_MS, clock, data, runner
from engine.screening.accounting import ScenarioResult, ScreeningResult
from engine.screening.data import Instrument, M1Pair, M1Row
from engine.screening.execution import Fill
from engine.screening.inference import ObservedScores, ScenarioScore, ScoreWindow
from engine.screening.ledger import (
    LedgerEvent,
    LedgerRecord,
    _canonical,
    append_event,
    family_manifest,
    verify_ledger,
)

_PROVENANCE = runner.Provenance("a" * 40, "0.1.0", "3.14.10")
_HEADER = b"timestamp,open,high,low,close,volume\n"
_CUT_TAIL = b"1640988000000,poison\nnot-a-timestamp\n"
_FIRST = "R1.xauusd"
_FINGERPRINT = "07947a96bffeee5723ea0f04fc4d4e2c44f241b1237248c337491a947b5c5445"
_DECIMAL_DIGIT_LIMIT = 4300
_LARGE_SCORE_SIGNAL_KEY = date(2006, 12, 29)
_HALF_SPREAD_TICKS = 125
_SCORE_DOMAIN_CASES = [
    pytest.param(
        10**6 - Fraction(1, 10**6), "999999.999999", True, id="positive-inside"
    ),
    pytest.param(
        -(10**6) + Fraction(1, 10**6), "-999999.999999", True, id="negative-inside"
    ),
    pytest.param(Fraction(10**6), "1000000.000000", False, id="positive-limit"),
    pytest.param(Fraction(-(10**6)), "-1000000.000000", False, id="negative-limit"),
    pytest.param(
        Fraction(10**5000), "1" + "0" * 5000 + ".000000", False, id="huge-integer"
    ),
]


def _instant() -> str:
    return "2026-12-11T00:00:00Z"


def _slots() -> list[str]:
    slots = cast(list[dict[str, str]], family_manifest()["slots"])
    return [slot["slot_id"] for slot in slots if slot["status"] == "defined"]


def _prefix(side: str) -> bytes:
    price = "1.001" if side == "bid" else "1.002"
    return _HEADER + f"1640987940000,{price},{price},{price},{price},1\n".encode()


def _write_swaps(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path.parent.mkdir()
    template = dict.fromkeys(data._SWAP_HEADER, "0")
    template.update(
        currency_profit="USD",
        swap_mode_name="SYMBOL_SWAP_MODE_POINTS",
        trade_contract_size="1",
        point="0.001",
    )
    rows = [*(f"{key}\tfixture" for key in data._SWAP_METADATA), "\t".join(template)]
    for symbol in data._SWAP_SYMBOLS:
        rows.append("\t".join({**template, "name": symbol}.values()))
    raw = ("\r\n".join(rows) + "\r\n").encode()
    path.write_bytes(raw)
    # Run the real TSV parser and verify a synthetic pin without using owner data.
    monkeypatch.setattr(data, "_SWAP_SYMBOL_COUNT", len(data._SWAP_SYMBOLS))
    monkeypatch.setattr(data, "SWAP_SNAPSHOT_SHA256", sha256(raw).hexdigest())


@pytest.fixture
def fixture_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write synthetic sources and matching source manifest and swap data."""
    lines = []
    for _, instrument, side in runner._feeds():
        source = data.source_path(tmp_path, instrument, side)
        source.parent.mkdir(parents=True, exist_ok=True)
        body = _prefix(side) + _CUT_TAIL
        source.write_bytes(body)
        relative = source.relative_to(tmp_path / "dukascopy").as_posix()
        lines.append(f"{sha256(body).hexdigest()}  {relative}\n")
    (tmp_path / "dukascopy/MANIFEST.sha256").write_text(
        "".join(lines), encoding="ascii"
    )
    _write_swaps(tmp_path / "swaps/edgeproof-swaps-20261210-1003-v2.tsv", monkeypatch)
    return tmp_path


@pytest.fixture(scope="module")
def cached_counts() -> Callable[[Instrument, date], int]:
    """Memoize the real minute schedule across the synthetic runner cases."""
    return cache(clock.scheduled_minute_count)


@pytest.fixture
def real_calendar(
    monkeypatch: pytest.MonkeyPatch,
    cached_counts: Callable[[Instrument, date], int],
) -> None:
    """Use the actual schedule with memoized daily counts."""
    monkeypatch.setattr(clock, "scheduled_minute_count", cached_counts)


@pytest.fixture
def extracted(fixture_dir: Path) -> Path:
    """Extract all fixture sources through the runner."""
    runner.extract(fixture_dir)
    return fixture_dir


def _frozen_outcome() -> dict[str, object]:
    return {
        "schema": "edgeproof-screen-outcome-v2",
        "slot_id": "R1.xauusd",
        "rule": "R1",
        "instrument": "xauusd",
        "provenance": {
            "commit": "a" * 40,
            "engine_version": "0.1.0",
            "python_version": "3.14.10",
        },
        "window": {
            "score_start_ms": 1167429600000,
            "split_start_ms": 1167343200000,
            "split_end_ms": 1640988000000,
        },
        "bars": {"total": 4175, "eligible": 0},
        "rule_records": {
            "decided": 0,
            "skipped_month_end": 181,
            "undefined_lookback": 0,
        },
        "execution": {
            "fills": 0,
            "zero_spread_fills": 0,
            "expired": 0,
            "split_end": 0,
            "no_orders": 0,
            "wait_ms_max": None,
        },
        "x1": {
            "status": "inconclusive",
            "score": None,
            "display": None,
            "reason": "no_mark",
            "issues": [],
        },
        "x2": {
            "status": "inconclusive",
            "score": None,
            "display": None,
            "reason": "no_mark",
            "issues": [],
        },
        "null": {
            "p": "1",
            "reason": "observed_inconclusive",
            "assignments": None,
            "exceedances": None,
        },
        "caveats": [
            "null_regime_drift",
            "lookback_spans_quarters",
            "mask_merges_skip_undefined",
            "orbit_size_not_exchangeability",
        ],
    }


def _no_float(value: str) -> NoReturn:
    pytest.fail(f"unexpected float in canonical JSON: {value}")


class _OrderingSpy:
    def __init__(self, ledger: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.ledger = ledger
        self.trace: list[str] = []
        self.fingerprints: set[str] = set()
        self.readers: list[Iterator[M1Row]] = []
        for name in (
            "_extract_digests",
            "_source_digests",
            "load_swap_snapshot",
            "verify_ledger",
        ):
            self._spy_stage(name, monkeypatch)
        monkeypatch.setattr(runner, "_fingerprint", self.fingerprint)
        monkeypatch.setattr(runner, "append_event", self.append)
        monkeypatch.setattr(runner, "read_is", self.read)
        monkeypatch.setattr(runner, "pair_minutes", self.pair)
        monkeypatch.setattr(runner, "_clean_head", self.clean_head)

    def _spy_stage(self, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
        original = getattr(runner, name)

        def stage(path: Path) -> object:
            self.trace.append(name)
            return original(path)

        monkeypatch.setattr(runner, name, stage)

    def clean_head(self) -> str:
        self.trace.append("clean_head")
        return _PROVENANCE.commit

    def fingerprint(
        self,
        slot: runner._DefinedSlot,
        window: ScoreWindow,
        provenance: runner.Provenance,
        sources: dict[str, str],
        extracts: dict[str, str],
    ) -> str:
        self.trace.append(f"fingerprint:{slot['slot_id']}")
        self.fingerprints.add(slot["slot_id"])
        return _ORIGINAL_FINGERPRINT(slot, window, provenance, sources, extracts)

    def append(
        self, path: Path, event: LedgerEvent, *, clock: Callable[[], str]
    ) -> LedgerRecord:
        record = append_event(path, event, clock=clock)
        self.trace.append(f"append:{event.slot_id or event.event}")
        return record

    def _assert_preflight(self) -> None:
        assert self.fingerprints == set(_slots())
        first = verify_ledger(self.ledger).records[0]
        assert first["event"] == "family_reserved"
        assert first["payload"] == family_manifest()

    def read(self, path: Path, instrument: Instrument) -> Iterator[M1Row]:
        self._assert_preflight()
        self.trace.append(f"read:{path.name}")
        iterator = data.read_is(path, instrument)
        self.readers.append(iterator)
        return iterator

    def pair(self, bid: Iterable[M1Row], ask: Iterable[M1Row]) -> Iterator[M1Pair]:
        self._assert_preflight()
        assert bid is self.readers[-2] and ask is self.readers[-1]
        self.trace.append("pair")
        return data.pair_minutes(bid, ask)


_ORIGINAL_FINGERPRINT = runner._fingerprint


def _check_manifest(root: Path) -> None:
    expected = []
    for path in sorted(root.glob("*/*.csv")):
        prefix = _prefix(path.name.split("-")[2])
        assert path.read_bytes() == prefix
        expected.append(
            f"{sha256(prefix).hexdigest()}  {path.relative_to(root).as_posix()}\n"
        )
    manifest = root / "IS-MANIFEST.sha256"
    assert len(expected) == 16
    assert manifest.read_bytes() == "".join(expected).encode("ascii")


@pytest.mark.usefixtures("real_calendar")
def test_extract_run_report_with_preflight_spy_and_frozen_vectors(
    fixture_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the three CLI subcommands with synthetic quotes and a clock."""
    ledger, report = fixture_dir / "ledger.jsonl", fixture_dir / "report.json"
    runner.main(["extract", "--data-dir", str(fixture_dir)])
    _check_manifest(fixture_dir / "is-extracts")
    spy = _OrderingSpy(ledger, monkeypatch)
    monkeypatch.setattr(runner, "_utc_second", _instant)
    monkeypatch.setattr(runner, "version", lambda _: _PROVENANCE.engine_version)
    monkeypatch.setattr(runner, "python_version", lambda: _PROVENANCE.python_version)
    runner.main(["run", "--data-dir", str(fixture_dir), "--ledger", str(ledger)])
    (fixture_dir / "run-trace.json").write_text(json.dumps(spy.trace), encoding="utf-8")
    assert len({id(reader) for reader in spy.readers}) == 5 * 20
    calls = [entry for entry in spy.trace if entry.startswith(("read:", "pair"))]
    assert len(calls) == 7 * 20
    print(
        "spy: all 20 fingerprints and reservation preceded "
        "100 read_is and 40 pair_minutes calls"
    )
    records = verify_ledger(ledger).records
    assert [record["slot_id"] for record in records[1:]] == _slots()
    assert records[1]["fingerprint"] == _FINGERPRINT
    assert records[1]["payload"] == _frozen_outcome()
    for line in ledger.read_bytes().splitlines():
        json.loads(line, parse_float=_no_float, parse_constant=_no_float)
    runner.main(["report", "--ledger", str(ledger), "--out", str(report)])
    summary = json.loads(
        report.read_bytes(), parse_float=_no_float, parse_constant=_no_float
    )
    assert summary["complete"] is True
    assert summary["schema"] == "edgeproof-screen-report-v1"
    assert summary["ledger_head"] == records[-1]["record_hash"]
    assert len(summary["slots"]) == 39


def _large_score_quotes() -> Iterator[tuple[int, int]]:
    instrument = Instrument.XAUUSD
    sessions = clock.session_calendar(instrument, date(2006, 1, 1), date(2021, 12, 31))
    signal = next(
        session
        for session in sessions
        if session.interval.key == _LARGE_SCORE_SIGNAL_KEY
    )
    lookback = sessions[signal.ordinal - 252]
    mids = Random(99081).sample(range(650_000, 2_000_000), len(sessions))
    # Make just two bars eligible, with positive R1 momentum at the first signal.
    mids[lookback.ordinal], mids[signal.ordinal] = sorted(
        (mids[lookback.ordinal], mids[signal.ordinal])
    )
    for session, mid in zip(sessions, mids, strict=True):
        interval = session.interval
        last_minute = interval.close_ms - MINUTE_MS
        start = interval.open_ms if session in (lookback, signal) else last_minute
        yield from (
            (timestamp_ms, mid)
            for timestamp_ms in range(start, interval.close_ms, MINUTE_MS)
            if clock.is_scheduled(instrument, timestamp_ms)
        )


def _write_large_score_sources(root: Path) -> list[int]:
    quotes = list(_large_score_quotes())
    manifest = root / "dukascopy/MANIFEST.sha256"
    digests = {
        name: digest
        for digest, name in (
            line.split("  ") for line in manifest.read_text().splitlines()
        )
    }
    for side, offset in (("bid", -_HALF_SPREAD_TICKS), ("ask", _HALF_SPREAD_TICKS)):
        name = f"xauusd/xauusd-m1-{side}-2005-2025.csv"
        rows = []
        for timestamp_ms, mid_ticks in quotes:
            whole, decimal = divmod(mid_ticks + offset, 1000)
            price = f"{whole}.{decimal:03d}"
            rows.append(f"{timestamp_ms},{price},{price},{price},{price},1\n")
        body = _HEADER + "".join(rows).encode("ascii") + _CUT_TAIL
        (manifest.parent / name).write_bytes(body)
        digests[name] = sha256(body).hexdigest()
    manifest.write_text(
        "".join(f"{digest}  {name}\n" for name, digest in digests.items()),
        encoding="ascii",
    )
    scoring_mids = {
        clock.session_key(timestamp_ms): mid
        for timestamp_ms, mid in quotes
        if clock.session_key(timestamp_ms) >= _LARGE_SCORE_SIGNAL_KEY
    }
    return list(scoring_mids.values())


@pytest.mark.usefixtures("real_calendar")
def test_run_and_report_round_trip_large_exact_scores(fixture_dir: Path) -> None:
    """Store and report scores whose exact components exceed the decimal limit."""
    ledger, out = fixture_dir / "ledger.jsonl", fixture_dir / "report.json"
    daily_mids = _write_large_score_sources(fixture_dir)
    runner.extract(fixture_dir)
    statuses = runner.run(fixture_dir, ledger, provenance=_PROVENANCE, clock=_instant)
    assert statuses[_FIRST] == "recorded"
    verified = verify_ledger(ledger)
    outcome = verified.records[1]["payload"]
    assert outcome["slot_id"] == _FIRST
    assert outcome["schema"] == "edgeproof-screen-outcome-v2"
    runner.report(ledger, out)
    report = json.loads(out.read_bytes())
    assert report["complete"] and report["ledger_head"] == verified.head
    first = report["slots"][0]
    assert first["slot_id"] == _FIRST and first["recorded"]
    # One long fill pays the half-spread (twice for x2) on the first interval.
    # The remaining intervals earn each midpoint change with no swap.
    holding_returns = sum(
        (
            Fraction(mark - previous, previous)
            for previous, mark in pairwise(daily_mids[1:])
        ),
        Fraction(),
    )
    for scenario, spread_multiple in (("x1", 1), ("x2", 2)):
        fields = cast(dict[str, object], outcome[scenario])
        assert fields["status"] == "ok"
        score = fields["score"]
        assert isinstance(score, str)
        numerator, denominator = (int(component, 16) for component in score.split("/"))
        fill_return = Fraction(-spread_multiple * _HALF_SPREAD_TICKS, daily_mids[0])
        exact = (fill_return + holding_returns) / (len(daily_mids) - 1)
        assert score == f"{exact.numerator:#x}/{exact.denominator:#x}"
        numerator_digits = Decimal(abs(numerator)).adjusted() + 1
        denominator_digits = Decimal(denominator).adjusted() + 1
        assert numerator_digits > _DECIMAL_DIGIT_LIMIT
        assert denominator_digits > _DECIMAL_DIGIT_LIMIT
        expected_display = format(exact, ".6f")
        assert first[scenario] == {"display": expected_display, "reason": None}
        print(
            f"{_FIRST} {scenario}: numerator={numerator_digits}, "
            f"denominator={denominator_digits} decimal digits; report matched"
        )


def _unexpected(*args: object, **kwargs: object) -> NoReturn:
    pytest.fail(f"unexpected call: {args!r} {kwargs!r}")


@pytest.mark.usefixtures("real_calendar")
def test_conflicting_later_outcome_fails_before_reading_first_slot(
    extracted: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the existing later outcome before evaluating an unrecorded slot."""
    ledger = extracted / "ledger.jsonl"
    slot = _slots()[-1]
    append_event(
        ledger, LedgerEvent("family_reserved", family_manifest()), clock=_instant
    )
    append_event(ledger, LedgerEvent("outcome", {}, slot, "0" * 64), clock=_instant)
    before = ledger.read_bytes()
    monkeypatch.setattr(runner, "read_is", _unexpected)
    monkeypatch.setattr(runner, "pair_minutes", _unexpected)
    monkeypatch.setattr(runner, "append_event", _unexpected)
    with pytest.raises(ValueError, match=rf"fingerprint conflict for {slot}"):
        runner.run(extracted, ledger, provenance=_PROVENANCE, clock=_instant)
    assert ledger.read_bytes() == before
    print(
        "spy: conflicting existing fingerprint stopped the run before "
        "read_is, pair_minutes or append"
    )


@pytest.mark.usefixtures("real_calendar")
def test_identical_fingerprints_make_rerun_read_only(
    extracted: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip matching outcomes even if the Python version changed."""
    ledger = extracted / "ledger.jsonl"
    runner.run(extracted, ledger, provenance=_PROVENANCE, clock=_instant)
    before = ledger.read_bytes()
    monkeypatch.setattr(runner, "read_is", _unexpected)
    monkeypatch.setattr(runner, "append_event", _unexpected)
    provenance = runner.Provenance(
        _PROVENANCE.commit, _PROVENANCE.engine_version, "3.14.99"
    )
    assert runner.run(
        extracted, ledger, provenance=provenance, clock=_instant
    ) == dict.fromkeys(_slots(), "already_recorded")
    assert ledger.read_bytes() == before


@pytest.mark.usefixtures("real_calendar")
@pytest.mark.parametrize(
    "error", [OSError("injected evaluation I/O"), KeyboardInterrupt()]
)
def test_per_slot_error_preserves_prefix_and_resume_completes(
    extracted: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
) -> None:
    """Retain earlier outcomes and re-raise the original error, including interrupts."""
    ledger = extracted / "ledger.jsonl"
    slots = _slots()
    original = runner._evaluate

    def fail(
        slot: str,
        trial: runner._Trial,
        root: Path,
        swap: data.SwapSpec,
        provenance: runner.Provenance,
    ) -> dict[str, object]:
        if slot == slots[2]:
            raise error
        return original(slot, trial, root, swap, provenance)

    with monkeypatch.context() as patch:
        patch.setattr(runner, "_evaluate", fail)
        with pytest.raises(type(error)) as caught:
            runner.run(extracted, ledger, provenance=_PROVENANCE, clock=_instant)
    assert caught.value is error
    assert error.__notes__ == [f"slot {slots[2]}"]
    assert [record["slot_id"] for record in verify_ledger(ledger).records] == [
        None,
        *slots[:2],
    ]
    before = ledger.read_bytes()
    statuses = runner.run(extracted, ledger, provenance=_PROVENANCE, clock=_instant)
    assert list(statuses.values()) == ["already_recorded"] * 2 + ["recorded"] * 18
    assert ledger.read_bytes().startswith(before)


@pytest.mark.usefixtures("real_calendar")
def test_cli_head_change_between_slots_prevents_second_append(
    extracted: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the initial commit again before each outcome write."""
    ledger = extracted / "ledger.jsonl"
    heads = iter([_PROVENANCE.commit, _PROVENANCE.commit, "b" * 40])
    monkeypatch.setattr(runner, "_clean_head", lambda: next(heads))
    with pytest.raises(ValueError, match="Git HEAD changed") as caught:
        runner.main(["run", "--data-dir", str(extracted), "--ledger", str(ledger)])
    assert caught.value.__notes__ == [f"slot {_slots()[1]}"]
    assert [record["slot_id"] for record in verify_ledger(ledger).records] == [
        None,
        _FIRST,
    ]


def test_cli_dirty_worktree_stops_before_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail on any dirty entry, including untracked files, before opening inputs."""

    def git(*args: str) -> str:
        assert args == ("status", "--porcelain", "--untracked-files=all")
        return "?? dirty"

    monkeypatch.setattr(runner, "_git", git)
    monkeypatch.setattr(runner, "_extract_digests", _unexpected)
    with pytest.raises(ValueError, match="Dirty entries"):
        runner.main(
            ["run", "--data-dir", str(tmp_path), "--ledger", str(tmp_path / "ledger")]
        )


def test_extract_lists_preexisting_destinations_before_writes(
    fixture_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detect dangling symlinks and the manifest before creating any extracts."""
    root = fixture_dir / "is-extracts"
    path = root / "xauusd/xauusd-m1-bid-is-v1.csv"
    path.parent.mkdir(parents=True)
    path.symlink_to(root / "absent")
    manifest = root / "IS-MANIFEST.sha256"
    manifest.write_bytes(b"existing")
    monkeypatch.setattr(runner, "extract_is", _unexpected)
    with pytest.raises(ValueError) as caught:
        runner.extract(fixture_dir)
    assert str(path) in str(caught.value) and str(manifest) in str(caught.value)
    assert set(root.rglob("*")) == {path.parent, path, manifest}
    assert manifest.read_bytes() == b"existing"


def test_extract_error_keeps_preceding_extract_without_manifest(
    fixture_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Propagate the original exception and leave the owner the completed prefix."""
    original = data.extract_is
    error = OSError("injected extract failure")

    def fail(source: Path, instrument: Instrument, manifest: Path, dest: Path) -> str:
        if dest.name.endswith("-bid-is-v1.csv"):
            raise error
        return original(source, instrument, manifest, dest)

    monkeypatch.setattr(runner, "extract_is", fail)
    with pytest.raises(OSError) as caught:
        runner.extract(fixture_dir)
    assert caught.value is error
    root = fixture_dir / "is-extracts"
    assert not (root / "IS-MANIFEST.sha256").exists()
    assert [path.name for path in root.glob("*/*.csv")] == ["audusd-m1-ask-is-v1.csv"]


def test_extract_uses_explicit_modes_and_syncs_manifest_then_directory(
    fixture_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Create directories at 0755 and persist the complete manifest once."""
    calls = []
    original_write = os.write
    original_sync = os.fsync

    def write(fd: int, content: bytes) -> int:
        calls.append("write")
        return original_write(fd, content)

    def sync(fd: int) -> None:
        calls.append("directory" if S_ISDIR(os.fstat(fd).st_mode) else "file")
        original_sync(fd)

    old_umask = os.umask(0)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "write", write)
            patch.setattr(os, "fsync", sync)
            runner.extract(fixture_dir)
    finally:
        os.umask(old_umask)
    root = fixture_dir / "is-extracts"
    assert S_IMODE(root.stat().st_mode) == 0o755
    instruments = [
        "audusd",
        "brentcmdusd",
        "deuidxeur",
        "eurusd",
        "gbpusd",
        "usdjpy",
        "xagusd",
        "xauusd",
    ]
    for instrument in instruments:
        assert S_IMODE((root / instrument).stat().st_mode) == 0o755
    assert S_IMODE((root / "IS-MANIFEST.sha256").stat().st_mode) == 0o644
    assert calls == ["write", "file", "directory"]


@pytest.mark.parametrize(
    ("change", "line"),
    [
        (lambda lines: [lines[0].upper(), *lines[1:]], 1),
        (lambda lines: [lines[0].replace(b"  ", b" "), *lines[1:]], 1),
        (lambda lines: [lines[0].replace(b"\n", b"\r\n"), *lines[1:]], 1),
        (lambda lines: [lines[1], lines[0], *lines[2:]], 1),
        (lambda lines: [lines[0], *lines[:-1]], 2),
        (lambda lines: lines[:-1], 16),
        (lambda lines: [*lines[:-1], lines[-1].rstrip(b"\n")], 16),
        (lambda lines: [*lines, b"\n"], 17),
    ],
)
def test_bad_is_manifest_format_names_line_before_hashing(
    extracted: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[list[bytes]], list[bytes]],
    line: int,
) -> None:
    """Reject a malformed manifest completely before hashing any extract."""
    manifest = extracted / "is-extracts/IS-MANIFEST.sha256"
    manifest.write_bytes(
        b"".join(change(manifest.read_bytes().splitlines(keepends=True)))
    )
    monkeypatch.setattr(runner, "file_digest", _unexpected)
    ledger = extracted / "ledger.jsonl"
    with pytest.raises(ValueError, match=rf"IS-MANIFEST.sha256: line {line}:"):
        runner.run(extracted, ledger, provenance=_PROVENANCE, clock=_instant)
    assert not ledger.exists()


def test_extract_digest_mismatch_names_file_before_ledger(
    extracted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detect a changed extract using its full-file hash before verifying the ledger."""
    path = extracted / "is-extracts/audusd/audusd-m1-ask-is-v1.csv"
    path.write_bytes(b"corrupt")
    monkeypatch.setattr(runner, "verify_ledger", _unexpected)
    with pytest.raises(ValueError, match=f"{path.name}: SHA256 mismatch"):
        runner.run(
            extracted,
            extracted / "ledger.jsonl",
            provenance=_PROVENANCE,
            clock=_instant,
        )


def _reserved(path: Path) -> None:
    append_event(
        path, LedgerEvent("family_reserved", family_manifest()), clock=_instant
    )


def _conclusive_outcome() -> dict[str, object]:
    payload = _frozen_outcome()
    status: dict[str, object] = {
        "status": "ok",
        "score": "0x1/0x2",
        "display": "0.500000",
        "reason": None,
        "issues": [],
    }
    payload.update(x1=status, x2=status.copy())
    payload["null"] = {
        "p": "1/1000",
        "reason": None,
        "assignments": 780,
        "exceedances": 0,
    }
    return payload


@pytest.mark.usefixtures("real_calendar")
@pytest.mark.parametrize(("score", "display", "in_domain"), _SCORE_DOMAIN_CASES)
def test_run_enforces_score_domain_before_appending(
    extracted: Path,
    monkeypatch: pytest.MonkeyPatch,
    score: Fraction,
    display: str,
    in_domain: bool,
) -> None:
    """Write in-domain scores and retain only the reservation on a slot failure."""
    ledger = extracted / "ledger.jsonl"
    observed = ObservedScores(ScenarioScore(None, "no_mark"), ScenarioScore(score))
    monkeypatch.setattr(runner, "score_observed", lambda *_: observed)
    if in_domain:
        runner.run(extracted, ledger, provenance=_PROVENANCE, clock=_instant)
        outcome = verify_ledger(ledger).records[1]
        assert outcome["slot_id"] == _FIRST
        fields = cast(dict[str, object], outcome["payload"]["x2"])
        assert fields["display"] == display
        assert fields["score"] == f"{score.numerator:#x}/{score.denominator:#x}"
        return

    with pytest.raises(ValueError, match=r"exact score must satisfy") as caught:
        runner.run(extracted, ledger, provenance=_PROVENANCE, clock=_instant)
    assert caught.value.__notes__ == [f"slot {_FIRST}"]
    assert [record["event"] for record in verify_ledger(ledger).records] == [
        "family_reserved"
    ]


@pytest.mark.parametrize(("score", "display", "in_domain"), _SCORE_DOMAIN_CASES)
def test_report_enforces_score_domain_before_creating_output(
    tmp_path: Path, score: Fraction, display: str, in_domain: bool
) -> None:
    """Validate exact scores independently of the writer in a verified chain."""
    ledger, out = tmp_path / "ledger.jsonl", tmp_path / "report.json"
    _reserved(ledger)
    payload = _conclusive_outcome()
    fields = cast(dict[str, object], payload["x1"])
    fields.update(score=f"{score.numerator:#x}/{score.denominator:#x}", display=display)
    append_event(
        ledger, LedgerEvent("outcome", payload, _FIRST, _FINGERPRINT), clock=_instant
    )
    assert verify_ledger(ledger).records[-1]["payload"] == payload
    if in_domain:
        runner.report(ledger, out)
        assert json.loads(out.read_bytes())["slots"][0]["x1"]["display"] == display
        return

    with pytest.raises(
        ValueError, match=r"invalid outcome for R1\.xauusd: exact score must satisfy"
    ):
        runner.report(ledger, out)
    assert not out.exists()


def test_partial_report_uses_all_slots_and_never_overwrites(tmp_path: Path) -> None:
    """Report missing p-values as 1 and promote recorded scores from exact data."""
    ledger, out = tmp_path / "ledger.jsonl", tmp_path / "report.json"
    _reserved(ledger)
    payload = _conclusive_outcome()
    append_event(
        ledger, LedgerEvent("outcome", payload, _FIRST, _FINGERPRINT), clock=_instant
    )
    before = ledger.read_bytes()
    runner.report(ledger, out)
    raw = out.read_bytes()
    report = json.loads(raw, parse_float=_no_float, parse_constant=_no_float)
    declared = cast(list[dict[str, str]], family_manifest()["slots"])
    assert report["complete"] is False
    assert [(slot["slot_id"], slot["status"]) for slot in report["slots"]] == [
        (slot["slot_id"], slot["status"]) for slot in declared
    ]
    first, *missing = report["slots"]
    assert first["p"] == "1/1000" and first["adjusted_p"] == "39/1000"
    assert first["recorded"] and first["reject"] and first["promoted"]
    assert first["x2"] == {"display": "0.500000", "reason": None}
    assert all(
        slot["p"] == slot["adjusted_p"] == "1" and not slot["recorded"]
        for slot in missing
    )
    with pytest.raises(FileExistsError):
        runner.report(ledger, out)
    assert out.read_bytes() == raw and ledger.read_bytes() == before


@pytest.mark.parametrize("bad", ["01", "2/2", "1.0", "1/01", "1/0", "-0", True])
def test_report_rejects_noncanonical_probability_with_slot(
    tmp_path: Path, bad: object
) -> None:
    """Require the exact fraction grammar, lowest terms, and JSON string type."""
    ledger, out = tmp_path / "ledger.jsonl", tmp_path / "report.json"
    _reserved(ledger)
    payload = _frozen_outcome()
    payload["null"] = {
        "p": bad,
        "reason": "observed_inconclusive",
        "assignments": None,
        "exceedances": None,
    }
    append_event(
        ledger, LedgerEvent("outcome", payload, _FIRST, _FINGERPRINT), clock=_instant
    )
    with pytest.raises(ValueError, match=rf"invalid outcome for {_FIRST}:"):
        runner.report(ledger, out)
    assert not out.exists()


def _assert_report_rejects(
    tmp_path: Path, payload: dict[str, object], *, error: str = ""
) -> None:
    ledger, out = tmp_path / "ledger.jsonl", tmp_path / "report.json"
    _reserved(ledger)
    append_event(
        ledger, LedgerEvent("outcome", payload, _FIRST, _FINGERPRINT), clock=_instant
    )
    with pytest.raises(ValueError, match=rf"invalid outcome for R1\.xauusd: {error}"):
        runner.report(ledger, out)
    assert not out.exists()


@pytest.mark.parametrize(
    "score",
    [
        pytest.param("0xA/0x14", id="uppercase"),
        pytest.param("+0x1/0x2", id="leading-plus"),
        pytest.param("0x01/0x2", id="leading-numerator-zero"),
        pytest.param("0x1/0x02", id="leading-denominator-zero"),
        pytest.param("-0x0/0x1", id="negative-zero"),
        pytest.param("0x0/0x2", id="noncanonical-zero"),
        pytest.param("0x1/0x2\n", id="whitespace"),
        pytest.param("0x1", id="missing-denominator"),
        pytest.param("0x1/0x0", id="zero-denominator"),
        pytest.param("0x1/-0x2", id="negative-denominator"),
        pytest.param("1/3", id="decimal-v1"),
    ],
)
def test_report_rejects_invalid_hex_score_with_slot(tmp_path: Path, score: str) -> None:
    """Require the complete lowercase hexadecimal score grammar."""
    payload = _conclusive_outcome()
    fields = cast(dict[str, object], payload["x2"])
    fields["score"] = score
    if score == "0x1":
        fields["display"] = "1.000000"
    _assert_report_rejects(tmp_path, payload, error="invalid hexadecimal score")


@pytest.mark.parametrize(
    ("score", "error"),
    [
        pytest.param("0x3/0x4", "display differs", id="display-mismatch"),
        pytest.param("0x2/0x4", "lowest terms", id="nonreduced"),
    ],
)
def test_report_rejects_forged_score_in_valid_hash_chain(
    tmp_path: Path, score: str, error: str
) -> None:
    """Verify record hashes independently of report score validation."""
    ledger, out = tmp_path / "ledger.jsonl", tmp_path / "report.json"
    _reserved(ledger)
    reservation = ledger.read_bytes()
    record = append_event(
        ledger,
        LedgerEvent("outcome", _conclusive_outcome(), _FIRST, _FINGERPRINT),
        clock=_instant,
    )
    cast(dict[str, object], record["payload"]["x1"])["score"] = score
    unsigned = {key: value for key, value in record.items() if key != "record_hash"}
    record["record_hash"] = sha256(_canonical(unsigned)).hexdigest()
    ledger.write_bytes(reservation + _canonical(record) + b"\n")
    assert verify_ledger(ledger).head == record["record_hash"]
    with pytest.raises(ValueError, match=rf"invalid outcome for R1\.xauusd: .*{error}"):
        runner.report(ledger, out)
    assert not out.exists()


@pytest.mark.parametrize(
    ("exact", "encoded", "display", "promoted"),
    [
        (Fraction(1, 4194304), "0x1/0x400000", "0.000000", True),
        (Fraction(0), "0x0/0x1", "0.000000", False),
        (Fraction(-1, 4194304), "-0x1/0x400000", "-0.000000", False),
    ],
)
def test_report_promotes_only_strictly_positive_x2_at_rounded_zero(
    tmp_path: Path, exact: Fraction, encoded: str, display: str, promoted: bool
) -> None:
    """Use exact x2 positivity when x1 passes Holm and display rounds to zero."""
    ledger, out = tmp_path / "ledger.jsonl", tmp_path / "report.json"
    _reserved(ledger)
    payload = _conclusive_outcome()
    payload["x2"] = fields = runner._score_payload(ScenarioScore(exact), ())
    assert fields["score"] == encoded
    append_event(
        ledger, LedgerEvent("outcome", payload, _FIRST, _FINGERPRINT), clock=_instant
    )
    runner.report(ledger, out)
    first = json.loads(out.read_bytes())["slots"][0]
    assert first["reject"] is True
    assert first["x2"] == {"display": display, "reason": None}
    assert first["promoted"] is promoted


def test_report_rejects_outcome_v1_with_slot(tmp_path: Path) -> None:
    """Reject v1 even when both legacy score fields are null."""
    payload = _frozen_outcome()
    payload["schema"] = "edgeproof-screen-outcome-v1"
    _assert_report_rejects(tmp_path, payload, error="wrong outcome schema")


def test_report_rejects_overlong_probability_before_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforce the probability length bound before calling Fraction."""
    payload = _frozen_outcome()
    cast(dict[str, object], payload["null"])["p"] = "1001/10007"
    monkeypatch.setattr(runner, "Fraction", _unexpected)
    _assert_report_rejects(tmp_path, payload, error="probability string is too long")


def test_parse_probability_accepts_nine_character_fraction() -> None:
    """Accept a canonical probability at the parser's length limit."""
    assert runner._parse_probability("1001/1009") == Fraction(1001, 1009)


def test_decode_exact_score_uses_explicit_hex_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observe the conversion base for both canonical score components."""
    conversions: list[tuple[str, int]] = []

    def record_int(component: str, base: int) -> int:
        conversions.append((component, base))
        return int(component, base)

    monkeypatch.setattr(runner, "int", record_int, raising=False)
    assert runner._decode_exact_score("-0xa/0xf1") == Fraction(-10, 241)
    assert conversions == [("0xf1", 16), ("-0xa", 16)]


@pytest.mark.parametrize(
    ("changes", "x1_inconclusive"),
    [
        pytest.param({"exceedances": 999}, False, id="p-mismatch"),
        pytest.param(
            {"assignments": 0, "exceedances": 1000}, False, id="impossible-draw"
        ),
        pytest.param({"assignments": 779}, False, id="completed-small-orbit"),
        pytest.param({"p": "1", "exceedances": 1000}, False, id="too-many-draws"),
        pytest.param({"p": "-1/1000"}, False, id="negative-p"),
        pytest.param({}, True, id="completed-with-inconclusive-x1"),
        pytest.param(
            {
                "p": "1",
                "reason": "observed_inconclusive",
                "assignments": None,
                "exceedances": None,
            },
            False,
            id="observed-inconclusive-with-ok-x1",
        ),
        pytest.param(
            {"p": "1", "reason": "small_orbit", "exceedances": None},
            False,
            id="small-orbit-at-floor",
        ),
        pytest.param(
            {
                "p": "1",
                "reason": "null_invalid",
                "assignments": 779,
                "exceedances": None,
            },
            False,
            id="invalid-replay-below-floor",
        ),
    ],
)
def test_report_rejects_inconsistent_null(
    tmp_path: Path, changes: dict[str, object], x1_inconclusive: bool
) -> None:
    """Reject probabilities, draw counts, and reasons inconsistent with x1."""
    payload = _conclusive_outcome()
    cast(dict[str, object], payload["null"]).update(changes)
    if x1_inconclusive:
        payload["x1"] = _frozen_outcome()["x1"]
    _assert_report_rejects(tmp_path, payload)


@pytest.mark.parametrize(
    ("scenario", "changes"),
    [
        pytest.param("x1", {}, id="x1-positive-score-with-issue"),
        pytest.param("x2", {}, id="x2-positive-score-with-issue"),
        pytest.param(
            "x2",
            {
                "status": "inconclusive",
                "score": None,
                "display": None,
                "reason": "no_mark",
            },
            id="issue-with-wrong-reason",
        ),
    ],
)
def test_report_rejects_score_inconsistent_with_issues(
    tmp_path: Path, scenario: str, changes: dict[str, object]
) -> None:
    """Require an upstream-inconclusive score whenever accounting has issues."""
    payload = _conclusive_outcome()
    fields = cast(dict[str, object], payload[scenario])
    fields.update(changes)
    fields["issues"] = [
        {"reason": "missing_terminal_mark", "timestamp_ms": HOLDOUT_START_MS}
    ]
    _assert_report_rejects(tmp_path, payload)


@pytest.mark.parametrize(
    ("reason", "assignments", "exceedances", "inconclusive"),
    [
        ("observed_inconclusive", None, None, True),
        ("small_orbit", 779, None, False),
        ("null_invalid", 780, None, False),
        (None, 780, 999, False),
    ],
)
def test_report_accepts_valid_null_with_p_one(
    tmp_path: Path,
    reason: str | None,
    assignments: int | None,
    exceedances: int | None,
    inconclusive: bool,
) -> None:
    """Accept the producer's inconclusive and completed p = 1 cases."""
    ledger, out = tmp_path / "ledger.jsonl", tmp_path / "report.json"
    _reserved(ledger)
    payload = _conclusive_outcome()
    if inconclusive:
        payload["x1"] = _frozen_outcome()["x1"]
    payload["null"] = {
        "p": "1",
        "reason": reason,
        "assignments": assignments,
        "exceedances": exceedances,
    }
    append_event(
        ledger, LedgerEvent("outcome", payload, _FIRST, _FINGERPRINT), clock=_instant
    )
    runner.report(ledger, out)
    assert json.loads(out.read_bytes())["slots"][0]["p"] == "1"


def test_report_opens_output_with_nofollow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the flags on the report destination's actual open call."""
    ledger, out = tmp_path / "ledger.jsonl", tmp_path / "report.json"
    _reserved(ledger)
    original_open = os.open
    output_flags = []

    def spy(path: Path, flags: int, mode: int = 0o777) -> int:
        if path == out:
            output_flags.append(flags)
        return original_open(path, flags, mode)

    monkeypatch.setattr(os, "open", spy)
    runner.report(ledger, out)
    assert len(output_flags) == 1
    assert output_flags[0] & os.O_NOFOLLOW


def test_report_ends_in_exactly_one_lf(tmp_path: Path) -> None:
    """Require a single LF after the closing JSON brace."""
    ledger, out = tmp_path / "ledger.jsonl", tmp_path / "report.json"
    _reserved(ledger)
    runner.report(ledger, out)
    assert out.read_bytes().endswith(b"}\n")


def test_execution_payload_records_longest_fill_wait() -> None:
    """Store the longest wait when fills have different waits in milliseconds."""
    price = Fraction(1)
    first = Fill(0, 60_000, "buy", 1, price, price, price, True, 60_000)
    second = replace(first, timestamp_ms=120_000, wait_ms=120_000)
    scenario = ScenarioResult(Fraction(0), ())
    result = ScreeningResult("USD", 2, (first, second), (), (), (), scenario, scenario)
    assert runner._execution_payload(result)["wait_ms_max"] == 120_000


def test_report_requires_reservation(tmp_path: Path) -> None:
    """Reject an empty ledger and create no report."""
    ledger, out = tmp_path / "ledger.jsonl", tmp_path / "report.json"
    ledger.touch()
    with pytest.raises(ValueError, match="family reservation at record 0"):
        runner.report(ledger, out)
    assert not out.exists()


def test_runner_does_not_reference_holdout_entry_points() -> None:
    """Keep imports, identifiers, and attribute access away from holdout APIs."""
    source = Path(runner.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    names = {
        name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Name, ast.Attribute, ast.alias))
        for name in [
            node.id
            if isinstance(node, ast.Name)
            else node.attr
            if isinstance(node, ast.Attribute)
            else node.name
        ]
    }
    assert names.isdisjoint({"open_holdout", "verify_unlock"})
    assert "open_holdout" not in source and "verify_unlock" not in source
    assert runner._LAST_KEY == date(2021, 12, 31)
    assert HOLDOUT_START_MS == 1640988000000
