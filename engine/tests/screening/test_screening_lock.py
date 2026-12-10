"""Synthetic unlock records and file-access traps for the holdout boundary."""

import errno
import json
import os
from collections.abc import Callable, Mapping
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pytest
from engine.screening import HOLDOUT_END_MS, HOLDOUT_START_MS
from engine.screening.data import Instrument
from engine.screening.lock import open_holdout, reject_is_straddle, split_for_minute

_HEADER = b"timestamp,open,high,low,close,volume\n"
_SOURCE = (
    _HEADER
    + b"1640987940000,poisoned IS\n"
    + b"1640988000000,1.001,1.002,1,1.001,0.01\n"
    + b"1767218340000,1.001,1.002,1,1.001,0.02\n"
    + b"1767218400000,poisoned outside split\n"
)
_FILE_NAME = "xauusd-m1-bid-2005-2025.csv"


def _payload() -> dict[str, object]:
    return {
        "schema": "edgeproof-holdout-unlock-v1",
        "manifest_id": "Dukascopy écran v1",
        "manifest_sha256": "1" * 64,
        "holdout_start_ms": 1_640_988_000_000,
        "holdout_end_ms": 1_767_218_400_000,
        "config_sha256": "2" * 64,
        "family_id": "family-v1",
        "ledger_head": "3" * 64,
        "source_sha256": {_FILE_NAME: sha256(_SOURCE).hexdigest()},
        "is_extract_sha256": {_FILE_NAME: "4" * 64},
        "issued_at_utc": "2026-12-10T09:00:00Z",
    }


def _canonical(payload: Mapping[str, object]) -> bytes:
    return json.dumps(
        dict(payload), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def _record(payload: bytes, digest: bytes | None = None) -> bytes:
    digest = sha256(payload).hexdigest().encode() if digest is None else digest
    return (
        b'{\n  "payload_sha256": "' + digest + b'",\n  "payload": ' + payload + b"\n}\n"
    )


def test_split_boundary_minute_ownership() -> None:
    assert HOLDOUT_START_MS == 1_640_988_000_000
    assert HOLDOUT_END_MS == 1_767_218_400_000
    assert split_for_minute(1_640_987_940_000) == "is"
    assert split_for_minute(1_640_988_000_000) == "holdout"
    assert split_for_minute(1_767_218_340_000) == "holdout"
    assert split_for_minute(1_767_218_400_000) is None


def test_is_straddle_rejects_only_a_cut_in_the_interior() -> None:
    reject_is_straddle(0, 60_000, cut_ms=60_000)
    reject_is_straddle(60_000, 120_000, cut_ms=60_000)
    with pytest.raises(ValueError, match="straddles IS cut 60000"):
        reject_is_straddle(0, 120_000, cut_ms=60_000)


def _forged_record(forgery: str) -> bytes:
    payload = _payload()
    canonical = _canonical(payload)
    match forgery:
        case "bad-hash":
            return _record(canonical, b"0" * 64)
        case "extra-key":
            payload["unexpected"] = "extra"
        case "missing-key":
            del payload["ledger_head"]
        case "float":
            payload["holdout_start_ms"] = 1_640_988_000_000.0
        case "nan":
            payload["holdout_start_ms"] = float("nan")
        case "non-canonical":
            pretty = json.dumps(payload, indent=2, ensure_ascii=False).encode()
            return _record(pretty, sha256(canonical).hexdigest().encode())
        case "duplicate-key":
            return _record(canonical[:-1] + b', "family_id": "family-v1"}')
        case "extra-envelope-key":
            return _record(canonical).removesuffix(b"\n}\n") + b', "extra": true}'
    return _record(_canonical(payload))


@pytest.mark.parametrize(
    ("forgery", "message"),
    [
        ("bad-hash", "payload_sha256 does not match"),
        ("extra-key", "unlock payload keys differ"),
        ("missing-key", "unlock payload keys differ"),
        ("float", "non-integer JSON number"),
        ("nan", "non-integer JSON number"),
        ("non-canonical", "payload bytes are not canonical"),
        ("duplicate-key", "duplicate JSON key"),
        ("extra-envelope-key", "exactly two fields"),
    ],
)
def test_forged_unlock_never_opens_holdout(
    tmp_path: Path, forgery: str, message: str
) -> None:
    source = tmp_path / _FILE_NAME
    source.write_bytes(_HEADER + b"1640988000000,poisoned holdout\n")
    record = tmp_path / "unlock.json"
    original = _forged_record(forgery)
    record.write_bytes(original)
    with patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened:
        with pytest.raises(ValueError, match=message):
            list(
                open_holdout(
                    source,
                    Instrument.XAUUSD,
                    _payload(),
                    data_dir=tmp_path,
                    unlock_path=record,
                )
            )
    opened.assert_not_called()
    assert record.read_bytes() == original


def test_missing_unlock_never_opens_holdout(tmp_path: Path) -> None:
    source = tmp_path / _FILE_NAME
    with patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened:
        with pytest.raises(FileNotFoundError, match="holdout-unlock-v1.json"):
            list(open_holdout(source, Instrument.XAUUSD, _payload(), data_dir=tmp_path))
    opened.assert_not_called()


@pytest.mark.parametrize("alias", ["same-path", "symlink", "hardlink", "directory"])
def test_invalid_record_file_never_opens_or_reads_source(
    tmp_path: Path, alias: str
) -> None:
    source = tmp_path / _FILE_NAME
    source.write_bytes(_SOURCE)
    record = tmp_path / "locks" / "holdout-unlock-v1.json"
    record.parent.mkdir()
    match alias:
        case "same-path":
            record = source
        case "symlink":
            record.symlink_to(source)
        case "hardlink":
            record.hardlink_to(source)
        case "directory":
            record.mkdir()
    with (
        patch.object(Path, "open", autospec=True, side_effect=Path.open) as path_open,
        patch.object(os, "open", wraps=os.open) as descriptor_open,
        patch.object(os, "fdopen", wraps=os.fdopen) as descriptor_stream,
        patch.object(os, "read", wraps=os.read) as descriptor_read,
        pytest.raises(ValueError, match="aliases the holdout source|regular file"),
    ):
        list(
            open_holdout(
                source,
                Instrument.XAUUSD,
                _payload(),
                data_dir=tmp_path,
                unlock_path=None if alias == "symlink" else record,
            )
        )
    path_open.assert_not_called()
    descriptor_open.assert_not_called()
    descriptor_stream.assert_not_called()
    descriptor_read.assert_not_called()


def test_record_replaced_with_source_before_open_is_never_read(tmp_path: Path) -> None:
    source = tmp_path / _FILE_NAME
    source.write_bytes(_SOURCE)
    record = tmp_path / "unlock.json"
    record.write_bytes(_record(_canonical(_payload())))
    real_open = os.open

    def replace_before_open(path: Path, flags: int) -> int:
        path.unlink()
        path.hardlink_to(source)
        return real_open(path, flags)

    with (
        patch.object(os, "open", side_effect=replace_before_open),
        patch.object(os, "fdopen", wraps=os.fdopen) as descriptor_stream,
        patch.object(os, "read", wraps=os.read) as descriptor_read,
        pytest.raises(ValueError, match="aliases the holdout source"),
    ):
        list(
            open_holdout(
                source,
                Instrument.XAUUSD,
                _payload(),
                data_dir=tmp_path,
                unlock_path=record,
            )
        )
    descriptor_stream.assert_not_called()
    descriptor_read.assert_not_called()


@pytest.fixture
def unlock_files(tmp_path: Path) -> tuple[Path, Path]:
    """Create a source and its distinct, valid owner record."""
    source = tmp_path / _FILE_NAME
    source.write_bytes(_SOURCE)
    record = tmp_path / "unlock.json"
    record.write_bytes(_record(_canonical(_payload())))
    return source, record


def test_unlock_accepts_same_inode_on_different_devices(
    unlock_files: tuple[Path, Path],
) -> None:
    source, record = unlock_files
    source_info = source.stat()
    real_fstat = os.fstat

    def record_fstat(fd: int) -> os.stat_result:
        mode, _, _, *remaining = real_fstat(fd)
        return os.stat_result(
            (mode, source_info.st_ino, source_info.st_dev + 1, *remaining)
        )

    with patch.object(os, "fstat", side_effect=record_fstat) as descriptor_stat:
        rows = open_holdout(
            source,
            Instrument.XAUUSD,
            _payload(),
            data_dir=record.parent,
            unlock_path=record,
        )
    descriptor_stat.assert_called_once()
    assert [row.timestamp_ms for row in rows] == [
        HOLDOUT_START_MS,
        HOLDOUT_END_MS - 60_000,
    ]


def test_unlock_record_read_error_propagates_and_closes_descriptor(
    unlock_files: tuple[Path, Path],
) -> None:
    source, record = unlock_files
    read_error = OSError(errno.EIO, "injected record read failure")
    with (
        patch.object(Path, "open", autospec=True, side_effect=Path.open) as path_open,
        patch.object(os, "fdopen") as descriptor_stream,
        patch.object(os, "close", wraps=os.close) as closed,
        pytest.raises(OSError) as error,
    ):
        read = descriptor_stream.return_value.__enter__.return_value.read
        read.side_effect = read_error
        list(
            open_holdout(
                source,
                Instrument.XAUUSD,
                _payload(),
                data_dir=record.parent,
                unlock_path=record,
            )
        )
    assert error.value is read_error
    descriptor_stream.assert_called_once()
    read.assert_called_once()
    closed.assert_called_once_with(descriptor_stream.call_args.args[0])
    path_open.assert_not_called()


def _assert_replacement_rejected(
    source: Path,
    record: Path,
    replace_open: Callable[[Path, int], int],
    expected: pytest.RaisesExc[Exception],
) -> None:
    with (
        patch.object(Path, "open", autospec=True, side_effect=Path.open) as path_open,
        patch.object(os, "open", side_effect=replace_open) as descriptor_open,
        patch.object(os, "fdopen", wraps=os.fdopen) as descriptor_stream,
        patch.object(os, "read", wraps=os.read) as descriptor_read,
        expected,
    ):
        list(
            open_holdout(
                source,
                Instrument.XAUUSD,
                _payload(),
                data_dir=record.parent,
                unlock_path=record,
            )
        )
    descriptor_open.assert_called_once()
    path_open.assert_not_called()
    descriptor_stream.assert_not_called()
    descriptor_read.assert_not_called()


def test_source_and_record_replaced_together_are_never_read(
    unlock_files: tuple[Path, Path],
) -> None:
    source, record = unlock_files
    replacement = source.with_name("replacement.csv")
    replacement.write_bytes(_SOURCE)
    real_open = os.open
    acquired: list[int] = []

    def swap_both(path: Path, flags: int) -> int:
        replacement.replace(source)
        path.unlink()
        path.hardlink_to(source)
        fd = real_open(path, flags)
        acquired.append(fd)
        return fd

    with patch.object(os, "close", wraps=os.close) as closed:
        _assert_replacement_rejected(
            source,
            record,
            swap_both,
            pytest.raises(ValueError, match="source identity changed"),
        )
    assert source.samefile(record)
    closed.assert_called_once_with(acquired[0])


def test_source_disappearing_during_recheck_closes_unread_descriptor(
    unlock_files: tuple[Path, Path],
) -> None:
    source, record = unlock_files
    real_open = os.open
    acquired: list[int] = []

    def remove_source_before_open(path: Path, flags: int) -> int:
        source.unlink()
        fd = real_open(path, flags)
        acquired.append(fd)
        return fd

    with patch.object(os, "close", wraps=os.close) as closed:
        _assert_replacement_rejected(
            source,
            record,
            remove_source_before_open,
            pytest.raises(FileNotFoundError, match=source.name),
        )
    closed.assert_called_once_with(acquired[0])


def test_final_symlink_replacement_to_valid_record_never_opens_source(
    unlock_files: tuple[Path, Path],
) -> None:
    source, record = unlock_files
    distinct = record.with_name("valid-record.json")
    real_open = os.open

    def replace_with_symlink(path: Path, flags: int) -> int:
        path.rename(distinct)
        path.symlink_to(distinct)
        return real_open(path, flags)

    _assert_replacement_rejected(
        source,
        record,
        replace_with_symlink,
        pytest.raises(
            OSError,
            check=lambda error: (
                isinstance(error, OSError) and error.errno == errno.ELOOP
            ),
        ),
    )


def test_fifo_replacement_is_opened_nonblocking_and_never_read(
    unlock_files: tuple[Path, Path],
) -> None:
    source, record = unlock_files
    real_open = os.open

    def replace_with_fifo(path: Path, flags: int) -> int:
        path.unlink()
        os.mkfifo(path)
        # Never issue a blocking FIFO open, even if the flag regresses.
        assert flags & os.O_NONBLOCK
        return real_open(path, flags)

    _assert_replacement_rejected(
        source,
        record,
        replace_with_fifo,
        pytest.raises(ValueError, match="regular file"),
    )


def test_restore_record_path_after_alias_open_never_reads_acquired_source(
    unlock_files: tuple[Path, Path],
) -> None:
    source, record = unlock_files
    distinct = record.with_name("valid-record.json")
    real_open = os.open

    def open_alias_and_restore(path: Path, flags: int) -> int:
        path.rename(distinct)
        path.hardlink_to(source)
        fd = real_open(path, flags)
        distinct.replace(path)
        return fd

    _assert_replacement_rejected(
        source,
        record,
        open_alias_and_restore,
        pytest.raises(ValueError, match="aliases"),
    )
    assert not source.samefile(record)


@pytest.mark.parametrize("extra_bytes", [0, 1])
def test_unlock_record_size_limit(
    unlock_files: tuple[Path, Path], extra_bytes: int
) -> None:
    source, record = unlock_files
    record.write_bytes(record.read_bytes().ljust(65_536 + extra_bytes, b" "))
    if extra_bytes:
        with (
            patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened,
            pytest.raises(ValueError, match="unlock record exceeds 65536 bytes"),
        ):
            open_holdout(
                source,
                Instrument.XAUUSD,
                _payload(),
                data_dir=record.parent,
                unlock_path=record,
            )
        opened.assert_not_called()
    else:
        rows = open_holdout(
            source,
            Instrument.XAUUSD,
            _payload(),
            data_dir=record.parent,
            unlock_path=record,
        )
        assert len(list(rows)) == 2


@pytest.mark.parametrize("field", ["source_sha256", "is_extract_sha256"])
@pytest.mark.parametrize("location", ["record", "expected", "both"])
@pytest.mark.parametrize(
    "invalid_key",
    ["directory/file.csv", "directory\\file.csv", "", ".", "..", "a\0b"],
    ids=["slash", "backslash", "empty", "dot", "dot-dot", "nul"],
)
def test_digest_maps_reject_non_basenames_without_opening_source(
    tmp_path: Path, field: str, location: str, invalid_key: str
) -> None:
    baseline = _payload()
    malformed = baseline | {field: {_FILE_NAME: "a" * 64, invalid_key: "b" * 64}}
    record_payload = baseline if location == "expected" else malformed
    expected = baseline if location == "record" else malformed
    _reject_unlock_without_source_open(
        tmp_path, record_payload, expected, f"{field}.*invalid basename"
    )


@pytest.mark.parametrize(
    ("field", "other"),
    [
        ("manifest_id", "other-manifest"),
        ("manifest_sha256", "a" * 64),
        ("config_sha256", "b" * 64),
        ("family_id", "other-family"),
        ("ledger_head", "other-head"),
        ("source_sha256", {_FILE_NAME: "c" * 64}),
        ("is_extract_sha256", {_FILE_NAME: "d" * 64}),
        ("issued_at_utc", "2026-12-10T09:00:01Z"),
    ],
    ids=[
        "manifest-id",
        "manifest-sha256",
        "config-sha256",
        "family-id",
        "ledger-head",
        "source-sha256",
        "is-extract-sha256",
        "issued-at-utc",
    ],
)
def test_canonical_rehashed_payload_mismatch_never_opens_source(
    tmp_path: Path, field: str, other: object
) -> None:
    expected = _payload()
    _reject_unlock_without_source_open(
        tmp_path,
        expected | {field: other},
        expected,
        f"differs from expected fields.*{field}",
    )


@pytest.mark.parametrize(
    ("field", "other", "message"),
    [
        ("schema", "other-schema", "invalid unlock schema"),
        ("holdout_start_ms", HOLDOUT_START_MS - 60_000, "holdout_start_ms must equal"),
        ("holdout_end_ms", HOLDOUT_END_MS + 60_000, "holdout_end_ms must equal"),
    ],
    ids=["schema", "start", "end"],
)
def test_canonical_rehashed_wrong_constant_never_opens_source(
    tmp_path: Path, field: str, other: object, message: str
) -> None:
    malformed = _payload() | {field: other}
    _reject_unlock_without_source_open(tmp_path, malformed, malformed, message)


def _reject_unlock_without_source_open(
    tmp_path: Path,
    payload: Mapping[str, object],
    expected: Mapping[str, object],
    message: str,
) -> None:
    source = tmp_path / _FILE_NAME
    source.write_bytes(_SOURCE)
    record = tmp_path / "unlock.json"
    record.write_bytes(_record(_canonical(payload)))
    with (
        patch.object(Path, "open", autospec=True, side_effect=Path.open) as path_open,
        patch.object(os, "open", wraps=os.open) as descriptor_open,
        pytest.raises(ValueError, match=message),
    ):
        list(
            open_holdout(
                source,
                Instrument.XAUUSD,
                expected,
                data_dir=tmp_path,
                unlock_path=record,
            )
        )
    path_open.assert_not_called()
    assert [call.args[0] for call in descriptor_open.call_args_list] == [record]


@pytest.mark.parametrize("uppercase", [False, True], ids=["lowercase", "uppercase"])
def test_valid_unlock_reads_only_holdout_and_leaves_record_unchanged(
    tmp_path: Path,
    uppercase: bool,
) -> None:
    source = tmp_path / _FILE_NAME
    source.write_bytes(_SOURCE)
    record = tmp_path / "locks" / "holdout-unlock-v1.json"
    record.parent.mkdir()
    canonical = _canonical(_payload())
    digest = sha256(canonical).hexdigest().encode()
    original = _record(canonical, digest.upper() if uppercase else digest)
    record.write_bytes(original)
    with patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened:
        rows = list(
            open_holdout(source, Instrument.XAUUSD, _payload(), data_dir=tmp_path)
        )
    assert [call.args[0] for call in opened.call_args_list] == [source]
    assert [row.timestamp_ms for row in rows] == [1_640_988_000_000, 1_767_218_340_000]
    assert rows[0].ohlc.open_ticks == 1001
    assert record.read_bytes() == original


def test_valid_unlock_rejects_a_modified_source_before_parsing(tmp_path: Path) -> None:
    source = tmp_path / _FILE_NAME
    source.write_bytes(b"invalid header\n")
    record = tmp_path / "unlock.json"
    record.write_bytes(_record(_canonical(_payload())))
    with pytest.raises(ValueError, match=r"xauusd-m1-bid-2005-2025\.csv: sha256"):
        list(
            open_holdout(
                source,
                Instrument.XAUUSD,
                _payload(),
                data_dir=tmp_path,
                unlock_path=record,
            )
        )
