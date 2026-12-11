"""Reserve screening slots and append verified records to an injected JSONL path."""

import errno
import fcntl
import hashlib
import json
import os
import re
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, TypedDict, cast

from engine.screening.rules import Rule, rule_definition, rule_instruments

FAMILY_ID = "edgeproof-screen-family-v1"
_SCHEMA = "edgeproof-ledger-v1"
_SYNC_FAILURE_SCHEMA = "edgeproof-ledger-sync-failure-v1"
_HASH_LENGTH = 64
_GENESIS_HASH = "0" * _HASH_LENGTH
_HASH_PATTERN = re.compile(r"[0-9a-f]{64}")
_UTC_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_US_INDICES = ("usa500idxusd", "usatechidxusd")
_DECLARATIONS = (
    ("R5", (*_US_INDICES, "deuidxeur"), "declared"),
    ("R6", _US_INDICES, "declared"),
    ("R4", rule_instruments(Rule.R1), "pending"),
    ("R7", ("eurusd", "gbpusd", "usdjpy", "audusd"), "pending"),
    ("R8", ("brentcmdusd", "usa500idxusd"), "pending"),
)

type EventName = Literal["family_reserved", "slot_defined", "outcome"]
_EVENT_NAMES = ("family_reserved", "slot_defined", "outcome")


@dataclass(frozen=True, slots=True)
class LedgerEvent:
    """The event type and payload, with slot and fingerprint when required."""

    event: EventName
    payload: dict[str, object]
    slot_id: str | None = None
    fingerprint: str | None = None


class _UnsignedRecord(TypedDict):
    schema: str
    seq: int
    event: EventName
    utc: str
    family_id: str
    slot_id: str | None
    fingerprint: str | None
    prev_hash: str
    payload: dict[str, object]


class LedgerRecord(_UnsignedRecord):
    """A v1 ledger record with its lowercase SHA256 digest."""

    record_hash: str


_RECORD_FIELDS = frozenset(LedgerRecord.__annotations__)


@dataclass(frozen=True, slots=True)
class VerifiedLedger:
    """Verified records in file order, with no head for an empty ledger."""

    records: tuple[LedgerRecord, ...]

    @property
    def head(self) -> str | None:
        """Return the latest record hash or None when the ledger is empty."""
        return self.records[-1]["record_hash"] if self.records else None


def _validate_json(value: object) -> None:
    if type(value) in (str, bool, int, type(None)):
        return
    if type(value) is list:
        for item in value:
            _validate_json(item)
        return
    if type(value) is not dict:
        raise ValueError(f"invalid JSON value {value!r}")
    for key, item in value.items():
        if type(key) is not str or not key.isascii():
            raise ValueError(f"invalid JSON object key {key!r}")
        _validate_json(item)


def _canonical(value: object) -> bytes:
    try:
        _validate_json(value)
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except RecursionError as exc:
        raise ValueError("JSON nesting is too deep") from exc


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _defined_slot(
    rule: Rule, instrument: str, definition: dict[str, object]
) -> dict[str, object]:
    return {
        "slot_id": f"{rule}.{instrument}",
        "status": "defined",
        "definition": definition,
        "sha256": _digest(definition),
    }


def family_manifest() -> dict[str, object]:
    """Return the canonical reservation payload for all 39 slots in order."""
    slots: list[dict[str, object]] = [
        _defined_slot(rule, instrument.value, rule_definition(rule, instrument))
        for rule in Rule
        for instrument in rule_instruments(rule)
    ]
    slots.extend(
        {"slot_id": f"{rule}.{instrument}", "status": status}
        for rule, instruments, status in _DECLARATIONS
        for instrument in instruments
    )
    return {"slots": slots}


_INITIAL_DEFINED = frozenset(
    f"{rule}.{instrument}" for rule in Rule for instrument in rule_instruments(rule)
)
_DEFERRED = frozenset(
    f"{rule}.{instrument}"
    for rule, instruments, _ in _DECLARATIONS
    for instrument in instruments
)


@dataclass(slots=True)
class _LedgerState:
    records: list[LedgerRecord] = field(default_factory=list)
    definitions: dict[str, LedgerRecord] = field(default_factory=dict)
    outcomes: dict[str, LedgerRecord] = field(default_factory=dict)

    @property
    def prev_hash(self) -> str:
        return self.records[-1]["record_hash"] if self.records else _GENESIS_HASH

    def add(self, record: LedgerRecord) -> None:
        self.records.append(record)
        slot = record["slot_id"]
        if slot is None:
            return
        if record["event"] == "slot_defined":
            self.definitions[slot] = record
        elif record["event"] == "outcome":
            self.outcomes[slot] = record


def _hash_valid(value: object) -> bool:
    return type(value) is str and _HASH_PATTERN.fullmatch(value) is not None


def _validate_utc(value: object) -> None:
    if type(value) is not str or _UTC_PATTERN.fullmatch(value) is None:
        raise ValueError(f"invalid ledger UTC timestamp {value!r}")
    datetime.fromisoformat(value)


def _check_reservation(state: _LedgerState, event: LedgerEvent) -> None:
    if state.records or event.slot_id is not None or event.fingerprint is not None:
        raise ValueError("family_reserved requires seq 0 and null slot and fingerprint")
    if _canonical(event.payload) != _canonical(family_manifest()):
        raise ValueError("family_reserved payload differs from the v1 manifest")


def _check_definition(event: LedgerEvent, slot: str) -> None:
    if slot not in _DEFERRED or event.fingerprint is not None:
        raise ValueError(f"invalid slot_defined for {slot!r} or non-null fingerprint")
    definition = event.payload.get("definition")
    if (
        event.payload.keys() != {"definition", "sha256"}
        or type(definition) is not dict
        or event.payload["sha256"] != _digest(definition)
    ):
        raise ValueError(f"invalid definition or SHA256 for {slot!r}")


def _check_outcome(state: _LedgerState, event: LedgerEvent, slot: str) -> None:
    if slot not in _INITIAL_DEFINED and slot not in state.definitions:
        raise ValueError(f"outcome requires a defined slot, got {slot!r}")
    if not _hash_valid(event.fingerprint):
        raise ValueError(f"invalid outcome fingerprint {event.fingerprint!r}")


def _check_event(state: _LedgerState, event: LedgerEvent) -> LedgerRecord | None:
    if type(event.payload) is not dict:
        raise ValueError(f"ledger payload must be an object, got {event.payload!r}")
    if event.event == "family_reserved":
        _check_reservation(state, event)
        return None
    if event.event not in _EVENT_NAMES:
        raise ValueError(f"unknown ledger event {event.event!r}")
    if not state.records or type(event.slot_id) is not str:
        raise ValueError("slot events require a slot ID and a reserved family")
    slot = event.slot_id
    if event.event == "slot_defined":
        _check_definition(event, slot)
        existing = state.definitions.get(slot)
    else:
        _check_outcome(state, event, slot)
        existing = state.outcomes.get(slot)
    payload = _canonical(event.payload)
    if existing is not None and (
        existing["fingerprint"] != event.fingerprint
        or _canonical(existing["payload"]) != payload
    ):
        raise ValueError(f"conflicting {event.event} for {slot!r}")
    return existing


def _check_chain(raw: dict[str, object], state: _LedgerState) -> None:
    if raw["schema"] != _SCHEMA or raw["family_id"] != FAMILY_ID:
        raise ValueError("invalid ledger schema or family ID")
    if type(raw["seq"]) is not int or raw["seq"] != len(state.records):
        raise ValueError(f"invalid ledger sequence {raw['seq']!r}")
    if raw["prev_hash"] != state.prev_hash:
        raise ValueError("previous hash does not match the ledger head")
    unsigned = {key: value for key, value in raw.items() if key != "record_hash"}
    if raw["record_hash"] != _digest(unsigned):
        raise ValueError("record hash does not match the canonical record")


def _parse_line(line: bytes, state: _LedgerState) -> LedgerRecord:
    if not line.endswith(b"\n"):
        raise ValueError("torn record without a final newline")
    raw = json.loads(line.decode("utf-8"))
    if type(raw) is not dict or raw.keys() != _RECORD_FIELDS:
        raise ValueError("ledger record fields differ from the v1 schema")
    if _canonical(raw) + b"\n" != line:
        raise ValueError("ledger record is not canonically encoded")
    _check_chain(raw, state)
    _validate_utc(raw["utc"])
    record = cast(LedgerRecord, raw)
    event = LedgerEvent(
        record["event"], record["payload"], record["slot_id"], record["fingerprint"]
    )
    if _check_event(state, event) is not None:
        raise ValueError(f"duplicate {event.event} for {event.slot_id!r}")
    return record


def _verify_lines(lines: Iterable[bytes]) -> _LedgerState:
    state = _LedgerState()
    for number, line in enumerate(lines, start=1):
        try:
            state.add(_parse_line(line, state))
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"ledger line {number}: {exc}") from exc
    return state


def verify_ledger(path: Path) -> VerifiedLedger:
    """Read and verify the entire injected path under a shared file lock.

    Raise ValueError with a 1-based line number for an invalid record. File
    and locking errors propagate as OSError.
    """
    with open(
        path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW)
    ) as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        return VerifiedLedger(tuple(_verify_lines(stream).records))


def _new_record(state: _LedgerState, event: LedgerEvent, utc: str) -> LedgerRecord:
    _validate_utc(utc)
    unsigned = _UnsignedRecord(
        schema=_SCHEMA,
        seq=len(state.records),
        event=event.event,
        utc=utc,
        family_id=FAMILY_ID,
        slot_id=event.slot_id,
        fingerprint=event.fingerprint,
        prev_hash=state.prev_hash,
        payload=event.payload,
    )
    return LedgerRecord(**unsigned, record_hash=_digest(unsigned))


def _check_sync_failure(directory_fd: int, marker: Path) -> None:
    try:
        os.stat(marker.name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    raise ValueError(f"ledger sync failure marker exists: {marker}")


@contextmanager
def _note_secondary_error(error: OSError, step: str) -> Iterator[None]:
    try:
        yield
    except Exception as secondary:
        error.add_note(f"{step}: {secondary}")


def _mark_sync_failure(
    directory_fd: int,
    marker: Path,
    stage: str,
    error: OSError,
    clock: Callable[[], str],
) -> None:
    with _note_secondary_error(error, f"marker open {marker}"):
        fd = os.open(
            marker.name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o644,
            dir_fd=directory_fd,
        )
        with _note_secondary_error(error, f"marker write {marker}"):
            utc = clock()
            _validate_utc(utc)
            payload = {
                "schema": _SYNC_FAILURE_SCHEMA,
                "stage": stage,
                "errno": error.errno if error.errno is not None else errno.EIO,
                "utc": utc,
            }
            _write_line(fd, marker, payload)
        with _note_secondary_error(error, f"marker fsync {marker}"):
            os.fsync(fd)
        with _note_secondary_error(error, f"marker close {marker}"):
            os.close(fd)
    with _note_secondary_error(error, f"directory fsync {marker.parent}"):
        os.fsync(directory_fd)


def _write_line(fd: int, path: Path, value: object) -> None:
    data = _canonical(value) + b"\n"
    if os.write(fd, data) != len(data):
        raise OSError(errno.EIO, "short ledger write", path)


def _sync_append(
    fd: int, directory_fd: int, marker: Path, clock: Callable[[], str]
) -> None:
    stage = "file"
    try:
        os.fsync(fd)
        stage = "directory"
        os.fsync(directory_fd)
    except OSError as error:
        _mark_sync_failure(directory_fd, marker, stage, error, clock)
        raise


def _close_append_fd(fd: int, step: str, sync_error: OSError | None) -> None:
    if sync_error is None:
        os.close(fd)
    else:
        with _note_secondary_error(sync_error, step):
            os.close(fd)


def append_event(
    path: Path, event: LedgerEvent, *, clock: Callable[[], str]
) -> LedgerRecord:
    """Append a v1 event using the injected UTC second clock.

    Snapshot the payload before calling the clock. Under an exclusive file
    lock, verify the entire file and sync the ledger and parent directory
    before returning, including for an identical retry. Raise ValueError
    for a sync failure marker, invalid events, conflicts or invalid lines.
    Propagate OSError and attempt to mark any sync failure.
    """
    sync_error: OSError | None = None
    with ExitStack() as opened:
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        opened.callback(
            lambda: _close_append_fd(directory_fd, "directory close", sync_error)
        )
        marker = path.with_name(path.name + ".sync-failed")
        _check_sync_failure(directory_fd, marker)
        snapshot = LedgerEvent(
            event.event,
            json.loads(_canonical(event.payload)),
            event.slot_id,
            event.fingerprint,
        )
        fd = os.open(
            path.name,
            os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW,
            0o644,
            dir_fd=directory_fd,
        )
        opened.callback(lambda: _close_append_fd(fd, "ledger close", sync_error))
        fcntl.flock(fd, fcntl.LOCK_EX)
        # A writer could have marked the ledger while this caller waited.
        _check_sync_failure(directory_fd, marker)
        record = _append_snapshot(fd, path, snapshot, clock)
        try:
            _sync_append(fd, directory_fd, marker, clock)
        except OSError as error:
            sync_error = error
            raise
        return record


def _append_snapshot(
    fd: int,
    path: Path,
    event: LedgerEvent,
    clock: Callable[[], str],
) -> LedgerRecord:
    with os.fdopen(fd, "rb", closefd=False) as stream:
        state = _verify_lines(stream)
    record = _check_event(state, event)
    if record is None:
        record = _new_record(state, event, clock())
        _write_line(fd, path, record)
    return record
