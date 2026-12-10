"""Read Dukascopy M1 data with exact prices and pair observations by UTC open."""

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO, Literal

from engine.screening import FEED_MINUTE_OPENS_MS, HOLDOUT_START_MS, MINUTE_MS

_HEADER = b"timestamp,open,high,low,close,volume"
_FIELD_COUNT = 6
_HASH_CHUNK_BYTES = 1024 * 1024
_MAX_NUMERIC_LENGTH = 64
_INTEGER = re.compile(rb"[+-]?[0-9]+")
_DECIMAL = re.compile(rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
_MANIFEST_LINE = re.compile(r"([0-9a-fA-F]{64}) [ *](.+)")


class Instrument(StrEnum):
    """Dukascopy symbols supported by the screening adapter."""

    XAUUSD = "xauusd"
    XAGUSD = "xagusd"
    EURUSD = "eurusd"
    GBPUSD = "gbpusd"
    USDJPY = "usdjpy"
    AUDUSD = "audusd"
    DEUIDXEUR = "deuidxeur"
    BRENTCMDUSD = "brentcmdusd"

    @property
    def digits(self) -> int:
        """Return the feed's number of decimal price digits."""
        return 5 if self in (self.EURUSD, self.GBPUSD, self.AUDUSD) else 3


@dataclass(frozen=True, slots=True)
class OHLC:
    """Open, high, low and close prices in integer feed ticks."""

    open_ticks: int
    high_ticks: int
    low_ticks: int
    close_ticks: int


@dataclass(frozen=True, slots=True)
class M1Row:
    """A minute open in UTC epoch ms, OHLC in ticks and exact feed volume."""

    timestamp_ms: int
    ohlc: OHLC
    volume: Fraction

    @property
    def close_ms(self) -> int:
        """Return the UTC epoch ms when this observation is complete."""
        return self.timestamp_ms + MINUTE_MS


class PairFlag(StrEnum):
    """Pair status at one price event, open or close."""

    VALID = "valid"
    CROSSED = "crossed"
    ZERO_SPREAD = "zero_spread"
    ONE_SIDED = "one_sided"

    @property
    def valid(self) -> bool:
        """Return whether both quotes are present and the spread is nonnegative."""
        return self in (self.VALID, self.ZERO_SPREAD)


@dataclass(frozen=True, slots=True)
class M1Pair:
    """A UTC minute open in ms with the original bid and ask observations."""

    timestamp_ms: int
    bid: M1Row | None
    ask: M1Row | None
    open_flag: PairFlag
    close_flag: PairFlag


def source_path(
    data_dir: Path, instrument: Instrument, side: Literal["bid", "ask"]
) -> Path:
    """Return the source path for a supported instrument and feed side."""
    return data_dir / "dukascopy" / instrument / f"{instrument}-m1-{side}-2005-2025.csv"


def _pair_flag(bid_ticks: int, ask_ticks: int) -> PairFlag:
    if bid_ticks > ask_ticks:
        return PairFlag.CROSSED
    if bid_ticks == ask_ticks:
        return PairFlag.ZERO_SPREAD
    return PairFlag.VALID


def pair_minutes(bid: Iterable[M1Row], ask: Iterable[M1Row]) -> Iterator[M1Pair]:
    """Outer-join two strictly increasing streams by their UTC minute opens."""
    bids, asks = iter(bid), iter(ask)
    bid_row, ask_row = next(bids, None), next(asks, None)
    while bid_row is not None or ask_row is not None:
        if bid_row is None:
            assert ask_row is not None
            yield _one_sided(None, ask_row)
            ask_row = next(asks, None)
        elif ask_row is None or bid_row.timestamp_ms < ask_row.timestamp_ms:
            yield _one_sided(bid_row, None)
            bid_row = next(bids, None)
        elif bid_row.timestamp_ms > ask_row.timestamp_ms:
            yield _one_sided(None, ask_row)
            ask_row = next(asks, None)
        else:
            yield M1Pair(
                bid_row.timestamp_ms,
                bid_row,
                ask_row,
                _pair_flag(bid_row.ohlc.open_ticks, ask_row.ohlc.open_ticks),
                _pair_flag(bid_row.ohlc.close_ticks, ask_row.ohlc.close_ticks),
            )
            bid_row, ask_row = next(bids, None), next(asks, None)


def _one_sided(bid: M1Row | None, ask: M1Row | None) -> M1Pair:
    row = bid if bid is not None else ask
    assert row is not None
    return M1Pair(row.timestamp_ms, bid, ask, PairFlag.ONE_SIDED, PairFlag.ONE_SIDED)


def _without_line_end(line: bytes) -> bytes:
    return line.removesuffix(b"\n").removesuffix(b"\r")


def _read_header(source: Path, stream: BinaryIO) -> bytes:
    header = stream.readline()
    if _without_line_end(header) != _HEADER:
        raise ValueError(f"{source}: invalid M1 header {header!r}")
    return header


def _normalize_number(field: bytes) -> tuple[bytes, int]:
    sign = field[:1] if field.startswith((b"+", b"-")) else b""
    whole, _, fractional = field[len(sign) :].partition(b".")
    if whole:
        whole = whole.lstrip(b"0") or b"0"
    fractional = fractional.rstrip(b"0")
    normalized = sign + whole
    if fractional:
        normalized += b"." + fractional
    if len(normalized) > _MAX_NUMERIC_LENGTH:
        raise ValueError("numeric field too long")
    if not whole and not fractional:
        normalized += b"0"
    return normalized, len(fractional)


def _parse_timestamp(line: bytes, previous_ms: int | None) -> int:
    comma = line.find(b",")
    field = _without_line_end(line) if comma == -1 else line[:comma]
    if _INTEGER.fullmatch(field) is None:
        raise ValueError(f"invalid timestamp {field!r}")
    normalized, _ = _normalize_number(field)
    timestamp_ms = int(normalized)
    if timestamp_ms not in FEED_MINUTE_OPENS_MS or timestamp_ms % MINUTE_MS:
        raise ValueError(
            f"timestamp {timestamp_ms} must be minute aligned and in the feed domain"
        )
    if previous_ms is not None and timestamp_ms <= previous_ms:
        raise ValueError(f"timestamp {timestamp_ms} must follow {previous_ms}")
    return timestamp_ms


def _decimal(field: bytes) -> tuple[bytes, int]:
    if _DECIMAL.fullmatch(field) is None:
        raise ValueError(f"invalid decimal {field!r}")
    return _normalize_number(field)


def _price_ticks(field: bytes, digits: int) -> int:
    normalized, fractional_digits = _decimal(field)
    if fractional_digits > digits:
        raise ValueError(f"price {field!r} must be positive and on the feed grid")
    scale: int = 10 ** (digits - fractional_digits)
    ticks = int(normalized.replace(b".", b"")) * scale
    if ticks <= 0:
        raise ValueError(f"price {field!r} must be positive and on the feed grid")
    return ticks


def _parse_row(timestamp_ms: int, line: bytes, digits: int) -> M1Row:
    fields = _without_line_end(line).split(b",")
    if len(fields) != _FIELD_COUNT:
        raise ValueError(f"expected {_FIELD_COUNT} fields, got {len(fields)}")
    prices = OHLC(*(_price_ticks(field, digits) for field in fields[1:-1]))
    if prices.high_ticks < max(prices.open_ticks, prices.close_ticks):
        raise ValueError(f"high is below open or close in {prices}")
    if prices.low_ticks > min(prices.open_ticks, prices.close_ticks):
        raise ValueError(f"low is above open or close in {prices}")
    normalized, _ = _decimal(fields[-1])
    volume = Fraction(normalized.decode("ascii"))
    if volume < 0:
        raise ValueError(f"volume {fields[-1]!r} must be nonnegative")
    return M1Row(timestamp_ms, prices, volume)


def _parse_bounded_line(
    line: bytes, previous_ms: int | None, digits: int, bounds: range
) -> tuple[int, M1Row | None]:
    timestamp_ms = _parse_timestamp(line, previous_ms)
    if timestamp_ms not in bounds:
        return timestamp_ms, None
    return timestamp_ms, _parse_row(timestamp_ms, line, digits)


def _source_rows(
    source: Path, stream: BinaryIO, instrument: Instrument, bounds: range
) -> Iterator[tuple[M1Row, bytes]]:
    previous_ms = None
    digits = instrument.digits
    for number, line in enumerate(stream, 1):
        try:
            previous_ms, row = _parse_bounded_line(line, previous_ms, digits, bounds)
        except ValueError as error:
            raise ValueError(f"{source}: data row {number}: {error}") from error
        if previous_ms >= bounds.stop:
            break
        if row is not None:
            yield row, line


_IS_BOUNDS = range(FEED_MINUTE_OPENS_MS.start, HOLDOUT_START_MS)


def read_is(source: Path, instrument: Instrument) -> Iterator[M1Row]:
    """Yield validated IS rows, stopping after the first timestamp at the cut.

    Raise ValueError with the source and data row on invalid input.
    """
    with source.open("rb") as stream:
        _read_header(source, stream)
        for row, _ in _source_rows(source, stream, instrument, _IS_BOUNDS):
            yield row


def _manifest_digest(manifest: Path, source: Path) -> str:
    name = source.resolve().relative_to(manifest.parent.resolve()).as_posix()
    matches: list[str] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = _MANIFEST_LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"{manifest}: invalid sha256 entry {line!r}")
        if match[2] == name:
            matches.append(match[1])
    if len(matches) != 1:
        raise ValueError(f"{manifest}: expected one sha256 entry for {name}")
    return matches[0]


def _verify_source(stream: BinaryIO, source: Path, expected_sha256: str) -> None:
    # Hash opaque bytes on the same file descriptor the parser will use.
    digest = sha256()
    while chunk := stream.read(_HASH_CHUNK_BYTES):
        digest.update(chunk)
    actual_sha256 = digest.hexdigest()
    if actual_sha256 != expected_sha256.lower():
        raise ValueError(f"{source}: sha256 {actual_sha256} != {expected_sha256}")
    stream.seek(0)


def extract_is(
    source: Path, instrument: Instrument, manifest: Path, destination: Path
) -> str:
    """Verify the source, write its exact IS byte prefix and return its sha256.

    The destination must be new. Raise ValueError on invalid source contents
    or manifest entry, and OSError if the extract cannot be written.
    """
    expected_sha256 = _manifest_digest(manifest, source)
    with source.open("rb") as stream:
        _verify_source(stream, source, expected_sha256)
        header = _read_header(source, stream)
        return _write_extract(source, stream, instrument, destination, header)


def _write_extract(
    source: Path, stream: BinaryIO, instrument: Instrument, path: Path, header: bytes
) -> str:
    rows = _source_rows(source, stream, instrument, _IS_BOUNDS)
    output = path.open("xb")
    try:
        with output:
            return _copy_prefix(output, header, rows)
    except BaseException:
        path.unlink()
        raise


def _copy_prefix(
    output: BinaryIO, header: bytes, rows: Iterator[tuple[M1Row, bytes]]
) -> str:
    digest = sha256(header)
    output.write(header)
    for _, line in rows:
        output.write(line)
        digest.update(line)
    return digest.hexdigest()
