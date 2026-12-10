"""Enforce the screening split and verify owner authorization for holdout I/O."""

import errno
import json
import os
import re
import stat
from collections.abc import Iterator, Mapping
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast

from engine.screening import HOLDOUT_END_MS, HOLDOUT_START_MS
from engine.screening.data import (
    Instrument,
    M1Row,
    _read_header,
    _source_rows,
    _verify_source,
)

_SCHEMA = "edgeproof-holdout-unlock-v1"
_MAX_RECORD_BYTES = 64 * 1024
_HASH_FIELDS = ("manifest_sha256", "config_sha256")
_ID_FIELDS = ("manifest_id", "family_id", "ledger_head")
_HASH_MAP_FIELDS = ("source_sha256", "is_extract_sha256")
_KEYS = frozenset(
    (
        "schema",
        "holdout_start_ms",
        "holdout_end_ms",
        "issued_at_utc",
        *_HASH_FIELDS,
        *_ID_FIELDS,
        *_HASH_MAP_FIELDS,
    )
)
_HEX_DIGEST = re.compile(r"[0-9a-fA-F]{64}")
_RECORD_START = re.compile(r"[ \t\r\n]*\{[ \t\r\n]*")
_COLON = re.compile(r"[ \t\r\n]*:[ \t\r\n]*")
_COMMA = re.compile(r"[ \t\r\n]*,[ \t\r\n]*")
_RECORD_END = re.compile(r"[ \t\r\n]*\}[ \t\r\n]*")


def split_for_minute(timestamp_ms: int) -> Literal["is", "holdout"] | None:
    """Return the split owning a UTC epoch ms minute open, or None past holdout."""
    if timestamp_ms < HOLDOUT_START_MS:
        return "is"
    if timestamp_ms < HOLDOUT_END_MS:
        return "holdout"
    return None


def reject_is_straddle(
    open_ms: int, close_ms: int, *, cut_ms: int = HOLDOUT_START_MS
) -> None:
    """Raise ValueError if an IS bin in UTC epoch ms crosses its exclusive cut."""
    if open_ms < cut_ms < close_ms:
        raise ValueError(f"bin [{open_ms}, {close_ms}) straddles IS cut {cut_ms}")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON key")
    return fields


def _reject_number(value: str) -> object:
    raise ValueError(f"non-integer JSON number {value!r}")


def _record_field(
    decoder: json.JSONDecoder, text: str, position: int
) -> tuple[str, object, str, int]:
    key, end = decoder.raw_decode(text, position)
    colon = _COLON.match(text, end)
    if not isinstance(key, str) or colon is None:
        raise ValueError("invalid unlock record field")
    value, end = decoder.raw_decode(text, colon.end())
    return key, value, text[colon.end() : end], end


def _read_record(text: str) -> tuple[dict[str, object], str]:
    decoder = json.JSONDecoder(
        object_pairs_hook=_unique_object,
        parse_float=_reject_number,
        parse_constant=_reject_number,
    )
    start = _RECORD_START.match(text)
    if start is None:
        raise ValueError("unlock record must be a JSON object")
    first_key, first, first_bytes, end = _record_field(decoder, text, start.end())
    comma = _COMMA.match(text, end)
    if comma is None:
        raise ValueError("unlock record needs payload and payload_sha256")
    second_key, second, second_bytes, end = _record_field(decoder, text, comma.end())
    if _RECORD_END.fullmatch(text, end) is None:
        raise ValueError("unlock record must have exactly two fields")
    fields = {first_key: first, second_key: second}
    if fields.keys() != {"payload", "payload_sha256"}:
        raise ValueError("unlock record needs payload and payload_sha256")
    return fields, first_bytes if first_key == "payload" else second_bytes


def _hash_field(field: str, value: object) -> str:
    if not isinstance(value, str) or _HEX_DIGEST.fullmatch(value) is None:
        raise ValueError(f"{field} must be a hex sha256 digest")
    return value


def _hash_map(field: str, value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object")
    digests: dict[str, str] = {}
    for name, digest in cast("dict[object, object]", value).items():
        if (
            not isinstance(name, str)
            or name in {"", ".", ".."}
            or any(character in name for character in "/\\\0")
        ):
            raise ValueError(f"{field} has an invalid basename {name!r}")
        digests[name] = _hash_field(f"{field}[{name!r}]", digest)
    return digests


def _validate_issued_at(value: object) -> None:
    if not isinstance(value, str) or not value.endswith("Z") or "T" not in value:
        raise ValueError("issued_at_utc must be an ISO 8601 UTC time ending in Z")
    datetime.fromisoformat(value)


def _validate_payload(payload: dict[str, object]) -> dict[str, str]:
    if payload.keys() != _KEYS:
        raise ValueError("unlock payload keys differ from schema")
    if payload["schema"] != _SCHEMA:
        raise ValueError(f"invalid unlock schema {payload['schema']!r}")
    for field, bound in (
        ("holdout_start_ms", HOLDOUT_START_MS),
        ("holdout_end_ms", HOLDOUT_END_MS),
    ):
        value = payload[field]
        if type(value) is not int or value != bound:
            raise ValueError(f"{field} must equal {bound} ms")
    for field in _ID_FIELDS:
        value = payload[field]
        if not isinstance(value, str) or not value:
            raise ValueError(f"{field} must be a nonempty string")
    for field in _HASH_FIELDS:
        _hash_field(field, payload[field])
    _validate_issued_at(payload["issued_at_utc"])
    _hash_map("is_extract_sha256", payload["is_extract_sha256"])
    return _hash_map("source_sha256", payload["source_sha256"])


def _canonical_payload(payload: dict[str, object]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _check_record_file(
    record_info: os.stat_result, source_info: os.stat_result | None
) -> None:
    if not stat.S_ISREG(record_info.st_mode):
        raise ValueError("unlock record must be a regular file without a final symlink")
    if source_info is not None and os.path.samestat(record_info, source_info):
        raise ValueError("unlock record aliases the holdout source")


def _record_bytes(path: Path, source: Path | None) -> bytes:
    record_info = path.lstat()
    source_info = source.stat() if source is not None else None
    _check_record_file(record_info, source_info)
    try:
        # Nonblocking also prevents a concurrent replacement with a FIFO from hanging.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise ValueError("unlock record must not be a symlink") from error
        raise
    try:
        # Only read the checked descriptor, even if the path changes after lstat.
        opened_info = os.fstat(fd)
        if source is not None and source_info is not None:
            _check_source_identity(source, source_info)
        _check_record_file(opened_info, source_info)
        with os.fdopen(fd, "rb", closefd=False) as stream:
            content = stream.read(_MAX_RECORD_BYTES + 1)
        if len(content) > _MAX_RECORD_BYTES:
            raise ValueError(f"unlock record exceeds {_MAX_RECORD_BYTES} bytes")
        return content
    finally:
        os.close(fd)


def _check_source_identity(source: Path, before: os.stat_result) -> None:
    try:
        after = source.stat()
    except OSError as error:
        raise ValueError(f"cannot recheck holdout source identity: {source}") from error
    # Once the identities agree, either snapshot can be used for the alias check.
    if not os.path.samestat(before, after):
        raise ValueError(
            f"holdout source identity changed during verification: {source}"
        )


def verify_unlock(
    path: Path, expected: Mapping[str, object], *, source: Path | None = None
) -> Mapping[str, str]:
    """Verify canonical authorization against every expected field, without writes.

    Reject aliases of the optional source. Return immutable source digests.
    Raise ValueError for a malformed record
    or mismatch, or OSError if the record cannot be read.
    """
    try:
        record, payload_text = _read_record(_record_bytes(path, source).decode("utf-8"))
        raw_payload = record["payload"]
        if not isinstance(raw_payload, dict):
            raise ValueError("payload must be a JSON object")
        payload = cast("dict[str, object]", raw_payload)
        digests = _validate_payload(payload)
        canonical = _canonical_payload(payload)
        if payload_text.encode("utf-8") != canonical:
            raise ValueError("unlock payload bytes are not canonical")
        digest = _hash_field("payload_sha256", record["payload_sha256"])
        if sha256(canonical).hexdigest() != digest.lower():
            raise ValueError("payload_sha256 does not match the canonical payload")
        wanted = dict(expected)
        _validate_payload(wanted)
        if canonical != _canonical_payload(wanted):
            fields = [
                field for field in sorted(_KEYS) if payload[field] != wanted[field]
            ]
            raise ValueError(f"unlock payload differs from expected fields {fields}")
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    return MappingProxyType(digests)


def _read_holdout(
    source: Path, instrument: Instrument, expected_sha256: str
) -> Iterator[M1Row]:
    with source.open("rb") as stream:
        _verify_source(stream, source, expected_sha256)
        _read_header(source, stream)
        bounds = range(HOLDOUT_START_MS, HOLDOUT_END_MS)
        for row, _ in _source_rows(source, stream, instrument, bounds):
            yield row


def open_holdout(
    source: Path,
    instrument: Instrument,
    expected: Mapping[str, object],
    *,
    data_dir: Path,
    unlock_path: Path | None = None,
) -> Iterator[M1Row]:
    """Verify the unlock record before opening a source and yielding holdout rows.

    Use the source basename to look up the authorized SHA256. Raise ValueError
    for validation failures or OSError if a required input cannot be opened.
    """
    if unlock_path is None:
        unlock_path = data_dir / "locks" / "holdout-unlock-v1.json"
    digests = verify_unlock(unlock_path, expected, source=source)
    if source.name not in digests:
        raise ValueError(f"{source}: source name is missing from the unlock payload")
    return _read_holdout(source, instrument, digests[source.name])
