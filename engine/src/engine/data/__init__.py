"""Load and verify semicolon-delimited candle data."""

import csv
import io
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray

type VolumeKind = Literal["tick", "real", "unknown"]
type Prices = tuple[float, float, float, float, float]

_HEADER = ["Date", "Open", "High", "Low", "Close", "Volume"]
_HEADER_TEXT = ";".join(_HEADER)
_DATE_SHAPE = r"[0-9]{4}\.[0-9]{2}\.[0-9]{2} [0-9]{2}:[0-9]{2}"
_DATE_PATTERN = re.compile(_DATE_SHAPE)
_DATE_FORMAT = "%Y.%m.%d %H:%M"
_DATA_DIR_ENV = "EDGEPROOF_DATA_DIR"

# The bulk reader handles unquoted ASCII records with short, plain decimals.
# Bounding the field width also lets it honor csv.reader's active field limit.
_PLAIN_DIGITS = 16
_PLAIN_FIELD_LIMIT = 2 * _PLAIN_DIGITS + 2  # Sign, decimal point, and both digit runs.
_DIGITS = rb"[0-9]{1,%d}" % _PLAIN_DIGITS
_PLAIN_NUMBER = rb"-?" + _DIGITS + rb"(?:\." + _DIGITS + rb")?"
_PLAIN_HEADER = re.compile(rb"(?:\xef\xbb\xbf)?" + _HEADER_TEXT.encode() + rb"\r?\n")
_PLAIN_ROWS = re.compile(
    rb"(?:(?!0000)"
    + _DATE_SHAPE.encode()
    + (b";" + _PLAIN_NUMBER) * 5
    + rb"(?:\r?\n|\Z))+"
)
_SCAN_BYTES = 256 * 1024
_PRICE_FIELDS = [(name.lower(), np.float64) for name in _HEADER[1:]]
_PLAIN_DTYPE = np.dtype([("date", "S16"), *_PRICE_FIELDS])
_VALIDATED_DTYPE = np.dtype([("ts", "datetime64[m]"), *_PRICE_FIELDS])


class CandleDataError(ValueError):
    """Candle bytes or dataset metadata failed validation."""


@dataclass(frozen=True)
class Candles:
    """Hold equal-length, immutable minute timestamps and float64 OHLCV columns.

    Raise CandleDataError for invalid column shapes, dtypes, lengths, or volume kind.
    """

    ts: NDArray[np.datetime64]
    open: NDArray[np.float64]
    high: NDArray[np.float64]
    low: NDArray[np.float64]
    close: NDArray[np.float64]
    volume: NDArray[np.float64]
    volume_kind: VolumeKind
    timezone: str | None
    source_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.volume_kind, str) or self.volume_kind not in (
            "tick",
            "real",
            "unknown",
        ):
            raise CandleDataError(f"invalid volume_kind {self.volume_kind!r}")
        for name in ("ts", "open", "high", "low", "close", "volume"):
            column = getattr(self, name)
            dtype = np.dtype("datetime64[m]" if name == "ts" else "float64")
            if not isinstance(column, np.ndarray) or column.ndim != 1:
                raise CandleDataError(f"{name}: expected a one-dimensional array")
            if column.dtype != dtype:
                raise CandleDataError(
                    f"{name}: expected dtype {dtype}, got {column.dtype}"
                )
            if len(column) != len(self.ts):
                raise CandleDataError(
                    f"{name}: expected {len(self.ts)} rows, got {len(column)}"
                )
            # Bytes prevent callers from re-enabling writes through NumPy flags.
            object.__setattr__(self, name, np.frombuffer(column.tobytes(), dtype=dtype))


@dataclass(frozen=True)
class DatasetSpec:
    """Expected digest, data-row count, and metadata for a registered CSV."""

    sha256: str
    rows: int
    volume_kind: VolumeKind
    timezone: str | None


REGISTERED_DATASETS = MappingProxyType(
    {
        "XAU_1h_data.csv": DatasetSpec(
            sha256="32134013556e938925f0cc696794838178d1feb00ead86d26f7e1313e7da121f",
            rows=125_206,
            volume_kind="tick",
            timezone=None,
        ),
        "XAU_1m_data.csv": DatasetSpec(
            sha256="996bc9d249a3d57b29f31efe5d9ed7429486fd935ef4ed2dd664ea26dc8e6cd7",
            rows=6_789_606,
            volume_kind="tick",
            timezone=None,
        ),
    }
)


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise CandleDataError(f"{path}: {error}") from error


def _parse_row(row: list[str], location: str) -> tuple[datetime, Prices]:
    if len(row) != len(_HEADER):
        raise CandleDataError(f"{location}: expected six fields, got {len(row)}")
    date, open_text, high_text, low_text, close_text, volume_text = row
    try:
        if not _DATE_PATTERN.fullmatch(date):
            raise ValueError("expected YYYY.MM.DD HH:MM")
        timestamp = datetime.strptime(date, _DATE_FORMAT)
    except ValueError as error:
        raise CandleDataError(f"{location}: invalid Date {date!r}: {error}") from error
    try:
        prices = (
            float(open_text),
            float(high_text),
            float(low_text),
            float(close_text),
            float(volume_text),
        )
    except ValueError as error:
        raise CandleDataError(f"{location}: invalid OHLCV number: {error}") from error
    if not all(map(isfinite, prices)):
        raise CandleDataError(f"{location}: non-finite OHLCV value in {prices}")
    open_, high, low, close, volume = prices
    if high < max(open_, close) or low > min(open_, close):
        raise CandleDataError(f"{location}: inconsistent OHLC values in {prices}")
    if volume < 0:
        raise CandleDataError(f"{location}: negative volume {volume}")
    return timestamp, prices


def _csv_rows(path: Path, raw: bytes) -> Iterator[tuple[str, list[str]]]:
    try:
        stream = io.StringIO(raw.decode("utf-8-sig"), newline="")
    except UnicodeDecodeError as error:
        raise CandleDataError(f"{path}: {error}") from error
    if stream.readline().rstrip("\r\n") != _HEADER_TEXT:
        raise CandleDataError(f"{path}: expected header {_HEADER_TEXT}")
    reader = csv.reader(stream, delimiter=";", strict=True)
    try:
        for row in reader:
            yield f"{path}:{reader.line_num + 1}", row
    except csv.Error as error:
        raise CandleDataError(f"{path}:{reader.line_num + 1}: {error}") from error


def _validated_rows(
    path: Path, raw: bytes
) -> Iterator[tuple[datetime, float, float, float, float, float]]:
    previous: datetime | None = None
    for location, row in _csv_rows(path, raw):
        timestamp, prices = _parse_row(row, location)
        if previous is not None and timestamp <= previous:
            raise CandleDataError(f"{location}: Date {row[0]!r} is not increasing")
        previous = timestamp
        yield (timestamp, *prices)
    if previous is None:
        raise CandleDataError(f"{path}: expected at least one data row")


def _plain_data_start(raw: bytes) -> int | None:
    header = _PLAIN_HEADER.match(raw)
    if header is None or header.end() == len(raw):
        return None
    start = header.end()
    offset = start
    # Match blocks ending on record boundaries to bound the regex's working memory.
    while offset < len(raw):
        end = len(raw)
        if end - offset > _SCAN_BYTES:
            end = raw.rfind(b"\n", offset, offset + _SCAN_BYTES) + 1
        if end <= offset or _PLAIN_ROWS.fullmatch(raw, offset, end) is None:
            return None
        offset = end
    return start


def _read_plain_columns(
    raw: bytes,
) -> tuple[NDArray[np.datetime64], NDArray[np.void]] | None:
    if csv.field_size_limit() < _PLAIN_FIELD_LIMIT:
        return None
    start = _plain_data_start(raw)
    if start is None:
        return None
    stream = io.BytesIO(raw)
    stream.seek(start)
    try:
        rows = np.loadtxt(
            stream,
            delimiter=";",
            comments=None,
            dtype=_PLAIN_DTYPE,
            ndmin=1,
            encoding="ascii",
        )
        # The lexical pass requires four year digits and excludes NumPy's year zero.
        ts = np.strings.replace(rows["date"], b".", b"-").astype("datetime64[m]")
    except ValueError:
        return None
    open_, high, low, close = (rows[name] for name in ("open", "high", "low", "close"))
    # The bounded plain decimals are finite. Check the remaining candle invariants.
    if (
        np.any(ts[1:] <= ts[:-1])
        or np.any(high < np.maximum(open_, close))
        or np.any(low > np.minimum(open_, close))
        or np.any(rows["volume"] < 0)
    ):
        return None
    return ts, rows


def _parse(
    path: Path, raw: bytes, digest: str, volume_kind: VolumeKind, timezone: str | None
) -> Candles:
    plain = _read_plain_columns(raw)
    if plain is None:
        # Use strict CSV rules and preserve the original first-error diagnostics.
        rows = np.fromiter(_validated_rows(path, raw), dtype=_VALIDATED_DTYPE)
        ts = rows["ts"]
    else:
        ts, rows = plain
    return Candles(
        ts,
        rows["open"],
        rows["high"],
        rows["low"],
        rows["close"],
        rows["volume"],
        volume_kind,
        timezone,
        digest,
    )


def read_candles_csv(
    path: str | Path, *, volume_kind: VolumeKind, timezone: str | None
) -> Candles:
    """Read minute-resolution OHLCV and metadata, preserving gaps.

    Raise CandleDataError if the file cannot be read or fails validation.
    """
    source = Path(path)
    raw = _read_bytes(source)
    return _parse(source, raw, sha256(raw).hexdigest(), volume_kind, timezone)


def load_registered(name: str, data_dir: str | Path | None = None) -> Candles:
    """Load a known CSV from data_dir or EDGEPROOF_DATA_DIR.

    Raise CandleDataError for unknown or unavailable data or a digest/row mismatch.
    """
    spec = REGISTERED_DATASETS.get(name)
    if spec is None:
        raise CandleDataError(f"unknown registered dataset {name!r}")
    if data_dir is None:
        data_dir = os.environ.get(_DATA_DIR_ENV)
        if not data_dir:
            raise CandleDataError(f"set {_DATA_DIR_ENV} to the dataset directory")
    path = Path(data_dir) / name
    raw = _read_bytes(path)
    digest = sha256(raw).hexdigest()
    if digest != spec.sha256:
        raise CandleDataError(f"{path}: sha256 {digest}, expected {spec.sha256}")
    candles = _parse(path, raw, digest, spec.volume_kind, spec.timezone)
    if len(candles.ts) != spec.rows:
        raise CandleDataError(
            f"{path}: row count {len(candles.ts)}, expected {spec.rows}"
        )
    return candles
