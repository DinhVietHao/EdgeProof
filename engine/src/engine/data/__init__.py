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
_DATE_PATTERN = re.compile(r"[0-9]{4}\.[0-9]{2}\.[0-9]{2} [0-9]{2}:[0-9]{2}")
_DATE_FORMAT = "%Y.%m.%d %H:%M"
_DATA_DIR_ENV = "EDGEPROOF_DATA_DIR"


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
        )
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
    if stream.readline().rstrip("\r\n") != ";".join(_HEADER):
        raise CandleDataError(f"{path}: expected header {';'.join(_HEADER)}")
    reader = csv.reader(stream, delimiter=";", strict=True)
    try:
        for row in reader:
            yield f"{path}:{reader.line_num + 1}", row
    except csv.Error as error:
        raise CandleDataError(f"{path}:{reader.line_num + 1}: {error}") from error


def _read_rows(path: Path, raw: bytes) -> tuple[list[datetime], list[Prices]]:
    timestamps: list[datetime] = []
    values: list[Prices] = []
    for location, row in _csv_rows(path, raw):
        timestamp, prices = _parse_row(row, location)
        if timestamps and timestamp <= timestamps[-1]:
            raise CandleDataError(f"{location}: Date {row[0]!r} is not increasing")
        timestamps.append(timestamp)
        values.append(prices)
    if not values:
        raise CandleDataError(f"{path}: expected at least one data row")
    return timestamps, values


def _parse(
    path: Path, raw: bytes, digest: str, volume_kind: VolumeKind, timezone: str | None
) -> Candles:
    timestamps, values = _read_rows(path, raw)
    ts = np.array(timestamps, dtype="datetime64[m]")
    open_, high, low, close, volume = np.array(values, dtype=np.float64).T
    return Candles(ts, open_, high, low, close, volume, volume_kind, timezone, digest)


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
