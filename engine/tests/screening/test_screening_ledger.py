"""Exercise the v1 screening ledger with synthetic definitions and outcomes."""

import errno
import fcntl
import hashlib
import json
import multiprocessing
import os
import random
import stat
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import cast
from unittest.mock import patch

import pytest
from engine.screening.ledger import (
    LedgerEvent,
    append_event,
    family_manifest,
    verify_ledger,
)

_UTC = "2026-12-11T00:00:00Z"
_WRITER_TIMEOUT_S = 5
_FEEDS = (
    "xauusd",
    "xagusd",
    "eurusd",
    "gbpusd",
    "usdjpy",
    "audusd",
    "deuidxeur",
    "brentcmdusd",
)
_MANIFEST_GROUPS = (
    ("R1", _FEEDS, "defined"),
    ("R2", _FEEDS, "defined"),
    ("R3", ("deuidxeur", "xauusd", "xagusd", "brentcmdusd"), "defined"),
    ("R5", ("usa500idxusd", "usatechidxusd", "deuidxeur"), "declared"),
    ("R6", ("usa500idxusd", "usatechidxusd"), "declared"),
    ("R4", _FEEDS, "pending"),
    ("R7", ("eurusd", "gbpusd", "usdjpy", "audusd"), "pending"),
    ("R8", ("brentcmdusd", "usa500idxusd"), "pending"),
)
_SLOTS = tuple(
    (f"{rule}.{feed}", status)
    for rule, feeds, status in _MANIFEST_GROUPS
    for feed in feeds
)
_INITIAL_SLOTS = tuple(slot for slot, status in _SLOTS if status == "defined")


def _clock() -> str:
    return _UTC


def _reserve() -> LedgerEvent:
    return LedgerEvent("family_reserved", family_manifest())


def _outcome(slot: str = "R1.xauusd") -> LedgerEvent:
    fingerprint = hashlib.sha256(slot.encode("ascii")).hexdigest()
    return LedgerEvent("outcome", {"value": slot}, slot, fingerprint)


def _encode(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def _definition(slot: str, revision: int = 1) -> LedgerEvent:
    definition = {"slot": slot, "revision": revision}
    return LedgerEvent(
        "slot_defined",
        {
            "definition": definition,
            "sha256": hashlib.sha256(_encode(definition)).hexdigest(),
        },
        slot,
    )


@pytest.fixture
def path(tmp_path: Path) -> Path:
    target = tmp_path / "ledger.jsonl"
    append_event(target, _reserve(), clock=_clock)
    return target


def test_family_manifest_reserves_all_slots_in_declaration_order() -> None:
    slots = cast(list[dict[str, object]], family_manifest()["slots"])
    assert [(slot["slot_id"], slot["status"]) for slot in slots] == list(_SLOTS)
    assert len(slots) == len({slot["slot_id"] for slot in slots}) == 39
    for slot in slots[:20]:
        rule, feed = str(slot["slot_id"]).split(".")
        params = {
            "R1": {"lookback_sessions": [252]},
            "R2": {"lookback_sessions": [21, 63, 252]},
            "R3": {"month_ends": 10},
        }
        year = {"xauusd": 2006, "xagusd": 2008, "deuidxeur": 2014, "brentcmdusd": 2018}
        definition = {
            "schema": "edgeproof-rule-def-v1",
            "rule": rule,
            "instrument": feed,
            "params": params[rule],
            "schedule_version": "et17-sched-v1",
            "first_key": f"{year.get(feed, 2005)}-01-01",
        }
        assert slot["definition"] == definition
        assert slot["sha256"] == hashlib.sha256(_encode(definition)).hexdigest()
    assert all(slot.keys() == {"slot_id", "status"} for slot in slots[20:])


def test_canonical_hash_vector(path: Path) -> None:
    event = LedgerEvent("outcome", {"note": "café", "count": 1}, "R1.xauusd", "a" * 64)
    record = append_event(path, event, clock=_clock)
    expected_unsigned = (
        '{"event":"outcome","family_id":"edgeproof-screen-family-v1",'
        '"fingerprint":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",'
        '"payload":{"count":1,"note":"café"},'
        '"prev_hash":"bc72de89a6feaca240f76735b59765fa38126c62cb3e8c375109150a99124090",'
        '"schema":"edgeproof-ledger-v1","seq":1,"slot_id":"R1.xauusd",'
        '"utc":"2026-12-11T00:00:00Z"}'
    ).encode()
    known_hash = "a17a8a17ceaeeec2a49a994f6a54579bfc266950ae042a291add0b00badbc19d"
    assert (
        record["record_hash"]
        == hashlib.sha256(expected_unsigned).hexdigest()
        == known_hash
    )
    expected_line = expected_unsigned.replace(
        b'"schema":', f'"record_hash":"{known_hash}","schema":'.encode()
    )
    assert path.read_bytes().splitlines(keepends=True)[1] == expected_line + b"\n"
    assert verify_ledger(path).head == known_hash


def _append_shuffled_outcomes(path: Path, stats: Path, worker: int) -> None:
    calls = [_outcome(_INITIAL_SLOTS[index % 20]) for index in range(50)]
    random.Random(worker).shuffle(calls)
    writes = 0
    for index, event in enumerate(calls):
        utc = f"2026-12-11T00:{worker:02}:{index:02}Z"
        record = append_event(path, event, clock=lambda: utc)
        assert record["slot_id"] == event.slot_id
        assert record["fingerprint"] == event.fingerprint
        assert record["payload"] == event.payload
        writes += record["utc"] == utc
    stats.write_text(f"{writes} {len(calls) - writes}\n", encoding="ascii")


def test_concurrent_outcomes_write_once_per_slot_across_two_processes(
    path: Path, tmp_path: Path
) -> None:
    ctx = multiprocessing.get_context("fork")
    stats = [tmp_path / f"worker-{i}.txt" for i in (1, 2)]
    workers = [
        ctx.Process(target=_append_shuffled_outcomes, args=(path, target, i))
        for i, target in enumerate(stats, start=1)
    ]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=15)
        assert [worker.exitcode for worker in workers] == [0, 0]
    finally:
        running = [worker for worker in workers if worker.is_alive()]
        for worker in running:
            worker.terminate()
            worker.join()
    counts = [tuple(map(int, file.read_text().split())) for file in stats]
    assert tuple(map(sum, zip(*counts, strict=True))) == (20, 80)
    snapshot = verify_ledger(path)
    assert [record["seq"] for record in snapshot.records] == list(range(21))
    assert sorted(str(r["slot_id"]) for r in snapshot.records[1:]) == sorted(
        _INITIAL_SLOTS
    )
    assert snapshot.head == snapshot.records[-1]["record_hash"]


def test_full_ledger_has_59_records_and_rejects_conflicts(path: Path) -> None:
    for slot, status in _SLOTS:
        if status != "defined":
            append_event(path, _definition(slot), clock=_clock)
    for slot, _ in _SLOTS:
        append_event(path, _outcome(slot), clock=_clock)
    snapshot = verify_ledger(path)
    assert [r["seq"] for r in snapshot.records] == list(range(59))
    assert [r["event"] for r in snapshot.records] == (
        ["family_reserved"] + ["slot_defined"] * 19 + ["outcome"] * 39
    )
    with pytest.raises(ValueError, match="conflicting slot_defined"):
        append_event(path, _definition("R5.deuidxeur", revision=2), clock=_clock)
    with pytest.raises(ValueError, match="conflicting outcome"):
        append_event(
            path,
            replace(_outcome("R8.brentcmdusd"), fingerprint="a" * 64),
            clock=_clock,
        )
    assert verify_ledger(path) == snapshot


def test_torn_final_record_is_rejected_without_repair(path: Path) -> None:
    append_event(path, _outcome(), clock=_clock)
    torn = path.read_bytes()[:-1]
    path.write_bytes(torn)
    with pytest.raises(ValueError, match="line 2: torn record"):
        verify_ledger(path)
    with pytest.raises(ValueError, match="line 2: torn record"):
        append_event(path, _outcome("R2.xauusd"), clock=_clock)
    assert path.read_bytes() == torn


def test_idempotent_outcome_retry_returns_original_record(path: Path) -> None:
    original = append_event(path, _outcome(), clock=_clock)
    before = path.read_bytes()
    retry = append_event(path, _outcome(), clock=lambda: "2026-12-12T00:00:00Z")
    assert retry == original
    assert path.read_bytes() == before


@pytest.mark.parametrize("stage", ["file", "directory"])
def test_sync_failure_marks_ledger_and_blocks_all_appends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    target = tmp_path / "ledger.jsonl"
    event = _reserve()
    if stage == "file":
        append_event(target, event, clock=_clock)
        event = _outcome()

    sync = os.fsync
    fault = OSError(errno.EIO, "injected sync failure")
    synced: list[str] = []

    def fail_once(fd: int) -> None:
        name = Path(os.readlink(f"/proc/self/fd/{fd}")).name
        kind = "directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
        synced.append(name)
        if kind == stage and name != marker.name and synced.count(name) == 1:
            raise fault
        sync(fd)

    marker = target.with_name(target.name + ".sync-failed")
    with monkeypatch.context() as mp:
        mp.setattr(os, "fsync", fail_once)
        with pytest.raises(OSError) as raised:
            append_event(target, event, clock=_clock)
    assert raised.value is fault
    assert marker.is_file()
    assert (
        marker.read_bytes()
        == _encode(
            {
                "schema": "edgeproof-ledger-sync-failure-v1",
                "stage": stage,
                "errno": errno.EIO,
                "utc": _UTC,
            }
        )
        + b"\n"
    )
    expected_syncs = [target.name]
    if stage == "directory":
        expected_syncs.append(tmp_path.name)
    assert synced == [*expected_syncs, marker.name, tmp_path.name]

    before = target.read_bytes()
    snapshot = verify_ledger(target)
    assert snapshot.records[-1]["payload"] == event.payload
    for blocked in (event, _outcome("R2.xauusd")):
        with pytest.raises(ValueError, match=r"ledger\.jsonl\.sync-failed"):
            append_event(target, blocked, clock=_clock)
        assert target.read_bytes() == before
    assert verify_ledger(target) == snapshot


def test_identical_retry_syncs_file_and_parent(path: Path) -> None:
    event = _outcome()
    original = append_event(path, event, clock=_clock)
    before = path.read_bytes()
    synced: list[Path] = []
    sync = os.fsync

    def record_sync(fd: int) -> None:
        synced.append(Path(os.readlink(f"/proc/self/fd/{fd}")))
        sync(fd)

    with patch.object(os, "fsync", side_effect=record_sync):
        assert append_event(path, event, clock=_clock) == original
    assert synced == [path, path.parent]
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("failed_closes", "close_errno", "fail_marker_io"),
    [
        pytest.param(("marker",), errno.EIO, False, id="marker"),
        pytest.param(("ledger",), errno.ENOSPC, False, id="ledger"),
        pytest.param(("directory",), errno.ENOSPC, False, id="directory"),
        pytest.param(
            ("ledger", "directory"), errno.ENOSPC, False, id="ledger-and-directory"
        ),
        pytest.param(
            ("marker", "ledger", "directory"), errno.ENOSPC, True, id="all-secondary"
        ),
    ],
)
def test_sync_error_survives_failed_closes(
    path: Path, failed_closes: tuple[str, ...], close_errno: int, fail_marker_io: bool
) -> None:
    marker = path.with_name(path.name + ".sync-failed")
    steps = {path: "ledger", path.parent: "directory", marker: "marker"}
    sync, close, write = os.fsync, os.close, os.write
    original = OSError(errno.EIO, "injected ledger sync failure")
    trace: list[str] = []

    def sync_with_fault(fd: int) -> None:
        step = steps[Path(os.readlink(f"/proc/self/fd/{fd}"))]
        trace.append(f"{step} fsync")
        if step == "ledger":
            raise original
        if fail_marker_io:
            raise OSError(errno.ENOSPC, f"injected {step} fsync failure")
        sync(fd)

    def close_with_fault(fd: int) -> None:
        step = steps[Path(os.readlink(f"/proc/self/fd/{fd}"))]
        trace.append(f"{step} close")
        close(fd)
        if step in failed_closes:
            raise OSError(close_errno, "injected close failure")

    def write_with_fault(fd: int, data: bytes) -> int:
        if fail_marker_io and Path(os.readlink(f"/proc/self/fd/{fd}")) == marker:
            raise OSError(errno.ENOSPC, "injected marker write failure")
        return write(fd, data)

    with (
        patch.object(os, "fsync", side_effect=sync_with_fault),
        patch.object(os, "close", side_effect=close_with_fault),
        patch.object(os, "write", side_effect=write_with_fault),
        pytest.raises(OSError) as raised,
    ):
        append_event(path, _outcome(), clock=_clock)

    assert raised.value is original
    assert trace == [
        "ledger fsync",
        "marker fsync",
        "marker close",
        "directory fsync",
        "ledger close",
        "directory close",
    ]
    expected_notes = [f"{step} close" for step in failed_closes]
    if fail_marker_io:
        expected_notes.extend(("marker write", "marker fsync", "directory fsync"))
    assert len(original.__notes__) == len(expected_notes)
    for step in expected_notes:
        assert any(step in note for note in original.__notes__)
    assert marker.is_file()
    before = path.read_bytes()
    with pytest.raises(ValueError, match=r"ledger\.jsonl\.sync-failed"):
        append_event(path, _outcome("R2.xauusd"), clock=_clock)
    assert path.read_bytes() == before


@pytest.mark.parametrize("close_target", ["ledger", "directory"])
def test_close_error_propagates_after_successful_sync(
    path: Path, close_target: str
) -> None:
    close = os.close
    target = path if close_target == "ledger" else path.parent
    original = OSError(errno.ENOSPC, "injected standalone close failure")

    def close_with_fault(fd: int) -> None:
        closed_path = Path(os.readlink(f"/proc/self/fd/{fd}"))
        close(fd)
        if closed_path == target:
            raise original

    with (
        patch.object(os, "close", side_effect=close_with_fault),
        pytest.raises(OSError) as raised,
    ):
        append_event(path, _outcome(), clock=_clock)
    assert raised.value is original
    assert verify_ledger(path).records[-1]["slot_id"] == _outcome().slot_id
    assert not path.with_name(path.name + ".sync-failed").exists()


def test_append_snapshots_definition_before_clock_mutates_it(path: Path) -> None:
    event = _definition("R5.deuidxeur")
    definition = cast(dict[str, object], event.payload["definition"])
    before = definition.copy()

    def mutating_clock() -> str:
        definition["revision"] = 2
        return _UTC

    record = append_event(path, event, clock=mutating_clock)
    assert definition["revision"] == 2
    assert verify_ledger(path).records[-1] == record
    assert record["payload"]["definition"] == before


def test_append_rejects_final_symlink_without_creating_target(tmp_path: Path) -> None:
    actual = tmp_path / "actual"
    actual.mkdir()
    target = actual / "ledger.jsonl"
    alias = tmp_path / "alias.jsonl"
    alias.symlink_to(target)
    with pytest.raises(OSError) as raised:
        append_event(alias, _reserve(), clock=_clock)
    assert raised.value.errno == errno.ELOOP
    assert not target.exists()


def test_verify_rejects_final_symlink_to_valid_ledger(path: Path) -> None:
    before = path.read_bytes()
    alias = path.with_name("alias.jsonl")
    alias.symlink_to(path)
    with pytest.raises(OSError) as raised:
        verify_ledger(alias)
    assert raised.value.errno == errno.ELOOP
    assert path.read_bytes() == before


def test_waiting_writer_rechecks_sync_failure_marker(path: Path) -> None:
    leader_locked, waiter_contended = Event(), Event()
    lock, sync = fcntl.flock, os.fsync
    original = OSError(errno.EIO, "injected leader sync failure")
    leader_outcome = _outcome()
    failed_sync = False

    def leader_clock() -> str:
        leader_locked.set()
        assert waiter_contended.wait(_WRITER_TIMEOUT_S)
        return _clock()

    def lock_with_contention_probe(fd: int, operation: int) -> None:
        if leader_locked.is_set() and operation == fcntl.LOCK_EX:
            # Reaching flock proves the preflight check already passed.
            with pytest.raises(BlockingIOError):
                lock(fd, operation | fcntl.LOCK_NB)
            waiter_contended.set()
        lock(fd, operation)

    def fail_leader_sync(fd: int) -> None:
        nonlocal failed_sync
        if not failed_sync and Path(os.readlink(f"/proc/self/fd/{fd}")) == path:
            failed_sync = True
            raise original
        sync(fd)

    with (
        patch.object(fcntl, "flock", side_effect=lock_with_contention_probe),
        patch.object(os, "fsync", side_effect=fail_leader_sync),
        ThreadPoolExecutor(max_workers=2) as writers,
    ):
        leader = writers.submit(append_event, path, leader_outcome, clock=leader_clock)
        assert leader_locked.wait(_WRITER_TIMEOUT_S)
        waiter = writers.submit(append_event, path, _outcome("R2.xauusd"), clock=_clock)
        with pytest.raises(OSError) as raised:
            leader.result(timeout=_WRITER_TIMEOUT_S)
        assert raised.value is original
        with pytest.raises(ValueError, match=r"ledger\.jsonl\.sync-failed"):
            waiter.result(timeout=_WRITER_TIMEOUT_S)

    records = verify_ledger(path).records
    assert [record["slot_id"] for record in records] == [None, leader_outcome.slot_id]


def test_append_locks_ledger_before_read_until_after_sync(path: Path) -> None:
    trace: list[tuple[str, int]] = []
    lock, fdopen, sync, close = fcntl.flock, os.fdopen, os.fsync, os.close

    def record_lock(fd: int, operation: int) -> None:
        lock(fd, operation)
        trace.append(("lock" if operation == fcntl.LOCK_EX else "unlock", fd))

    def record_open(fd: int, mode: str, *, closefd: bool) -> object:
        trace.append(("open reader", fd))
        return fdopen(fd, mode, closefd=closefd)

    def record_sync(fd: int) -> None:
        kind = "directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
        sync(fd)
        trace.append((f"sync {kind}", fd))

    def record_close(fd: int) -> None:
        if os.path.samestat(path.stat(), os.fstat(fd)):
            trace.append(("close ledger", fd))
        close(fd)

    with (
        patch.object(fcntl, "flock", side_effect=record_lock),
        patch.object(os, "fdopen", side_effect=record_open),
        patch.object(os, "fsync", side_effect=record_sync),
        patch.object(os, "close", side_effect=record_close),
    ):
        append_event(path, _outcome(), clock=_clock)

    ledger_fd = next(fd for name, fd in trace if name == "open reader")
    assert ("lock", ledger_fd) in trace
    assert [name for name, _ in trace] == [
        "lock",
        "open reader",
        "sync file",
        "sync directory",
        "close ledger",
    ]
    assert trace[2] == ("sync file", ledger_fd)
    assert trace[-1] == ("close ledger", ledger_fd)


def test_idempotent_slot_definition_retry_returns_original_record(path: Path) -> None:
    definition = _definition("R5.deuidxeur")
    original = append_event(path, definition, clock=_clock)
    append_event(path, _outcome("R5.deuidxeur"), clock=_clock)
    before = path.read_bytes()
    retry = append_event(path, definition, clock=lambda: "2026-12-12T00:00:00Z")
    assert retry == original
    assert path.read_bytes() == before


@pytest.mark.parametrize("change", ["payload", "fingerprint", "json_type"])
def test_conflicting_outcome_retry_is_rejected(path: Path, change: str) -> None:
    event = replace(_outcome(), payload={"count": 1})
    append_event(path, event, clock=_clock)
    conflicting = {
        "payload": replace(event, payload={"count": 2}),
        "fingerprint": replace(event, fingerprint="a" * 64),
        "json_type": replace(event, payload={"count": True}),
    }
    before = path.read_bytes()
    with pytest.raises(ValueError, match="conflicting outcome"):
        append_event(path, conflicting[change], clock=_clock)
    assert path.read_bytes() == before


def test_one_byte_tamper_reports_the_modified_line(path: Path) -> None:
    append_event(path, _outcome(), clock=_clock)
    append_event(path, _outcome("R2.xauusd"), clock=_clock)
    tampered = path.read_bytes().replace(b'"value":"R1.xauusd"', b'"value":"R1.yauusd"')
    path.write_bytes(tampered)
    with pytest.raises(ValueError, match="line 2: record hash"):
        verify_ledger(path)


def test_valid_record_from_another_history_rejects_previous_hash(path: Path) -> None:
    other = path.with_name("other.jsonl")
    append_event(other, _reserve(), clock=lambda: "2026-12-10T00:00:00Z")
    append_event(other, _outcome(), clock=_clock)
    assert len(verify_ledger(other).records) == 2
    line_two = other.read_bytes().splitlines(keepends=True)[1]
    path.write_bytes(path.read_bytes() + line_two)
    with pytest.raises(ValueError, match="line 2: previous hash"):
        verify_ledger(path)


def test_second_family_reservation_is_rejected(path: Path) -> None:
    before = path.read_bytes()
    with pytest.raises(ValueError, match="family_reserved requires seq 0"):
        append_event(path, _reserve(), clock=_clock)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "payload", [{"float": 1.0}, {"nested": [{"é": 1}]}, {"nan": float("nan")}]
)
def test_outcome_requires_canonical_json_payload(
    path: Path, payload: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="invalid JSON"):
        append_event(path, replace(_outcome(), payload=payload), clock=_clock)
    assert len(verify_ledger(path).records) == 1


def test_outcome_requires_a_defined_slot(path: Path) -> None:
    with pytest.raises(ValueError, match="outcome requires a defined slot"):
        append_event(path, _outcome("R4.xauusd"), clock=_clock)
    with pytest.raises(ValueError, match="invalid slot_defined"):
        append_event(path, _definition("R1.xauusd"), clock=_clock)


def test_verifier_rejects_unknown_event_with_valid_hash(path: Path) -> None:
    record = append_event(path, _outcome(), clock=_clock)
    raw: dict[str, object] = dict(record)
    raw.pop("record_hash")
    raw["event"] = "unknown"
    raw["record_hash"] = hashlib.sha256(_encode(raw)).hexdigest()
    genesis = path.read_bytes().splitlines(keepends=True)[0]
    path.write_bytes(genesis + _encode(raw) + b"\n")
    with pytest.raises(ValueError, match="line 2: unknown ledger event"):
        verify_ledger(path)


def test_verifier_rejects_noncanonical_spacing(path: Path) -> None:
    path.write_bytes(path.read_bytes().replace(b'":', b'": ', 1))
    with pytest.raises(
        ValueError, match="line 1: ledger record is not canonically encoded"
    ):
        verify_ledger(path)


def test_short_write_raises_and_leaves_a_torn_record(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_write = os.write

    def short_write(fd: int, data: bytes) -> int:
        return original_write(fd, data[:-1])

    with monkeypatch.context() as patch:
        patch.setattr(os, "write", short_write)
        with pytest.raises(OSError, match="short ledger write"):
            append_event(path, _outcome(), clock=_clock)
    with pytest.raises(ValueError, match="line 2: torn record"):
        verify_ledger(path)


def test_verify_missing_path_propagates_oserror(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        verify_ledger(tmp_path / "absent.jsonl")
