"""Synthetic source fixtures for the exact M1 adapter and its IS boundary."""

from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import pytest
from engine.screening import HOLDOUT_START_MS, MINUTE_MS
from engine.screening.data import (
    OHLC,
    Instrument,
    M1Row,
    PairFlag,
    extract_is,
    pair_minutes,
    read_is,
    source_path,
)

_HEADER = b"timestamp,open,high,low,close,volume\n"
_FIRST_FEED_MS = 946_684_800_000
_VALUES = b"1.001,1.002,1,1.001,0.000000001"


def _line(timestamp_ms: int, values: bytes = _VALUES, end: bytes = b"\n") -> bytes:
    return str(timestamp_ms).encode() + b"," + values + end


def _manifest(directory: Path, source: Path, content: bytes) -> Path:
    manifest = directory / "MANIFEST.sha256"
    manifest.write_text(
        f"{sha256(content).hexdigest()}  {source.name}\n", encoding="utf-8"
    )
    return manifest


@pytest.mark.parametrize(
    ("instrument", "digits"),
    [
        (Instrument.XAUUSD, 3),
        (Instrument.XAGUSD, 3),
        (Instrument.EURUSD, 5),
        (Instrument.GBPUSD, 5),
        (Instrument.USDJPY, 3),
        (Instrument.AUDUSD, 5),
        (Instrument.DEUIDXEUR, 3),
        (Instrument.BRENTCMDUSD, 3),
    ],
)
def test_feed_digits_exact_values_and_gaps(
    tmp_path: Path, instrument: Instrument, digits: int
) -> None:
    path = source_path(tmp_path, instrument, "bid")
    assert (
        path
        == tmp_path / "dukascopy" / instrument / f"{instrument}-m1-bid-2005-2025.csv"
    )
    path.parent.mkdir(parents=True)
    path.write_bytes(
        _HEADER + _line(_FIRST_FEED_MS) + _line(_FIRST_FEED_MS + 2 * MINUTE_MS, end=b"")
    )
    multiplier = 10 ** (digits - 3)
    ohlc = OHLC(
        1001 * multiplier, 1002 * multiplier, 1000 * multiplier, 1001 * multiplier
    )
    volume = Fraction(1, 1_000_000_000)
    rows = list(read_is(path, instrument))
    assert rows == [
        M1Row(_FIRST_FEED_MS, ohlc, volume),
        M1Row(_FIRST_FEED_MS + 2 * MINUTE_MS, ohlc, volume),
    ]
    assert rows[0].close_ms == _FIRST_FEED_MS + MINUTE_MS


@pytest.mark.parametrize(
    "invalid_line",
    [
        _line(_FIRST_FEED_MS + 2 * MINUTE_MS),
        _line(_FIRST_FEED_MS + MINUTE_MS),
        _line(_FIRST_FEED_MS + 1),
        _line(9_223_372_036_854_780_000),
        b"True," + _VALUES + b"\n",
        b"6e4," + _VALUES + b"\n",
        b"," + _VALUES + b"\n",
        _line(_FIRST_FEED_MS + 3 * MINUTE_MS, b"1.0001,1.002,1,1.001,0"),
        _line(_FIRST_FEED_MS + 3 * MINUTE_MS, b"NaN,1.002,1,1.001,0"),
        _line(_FIRST_FEED_MS + 3 * MINUTE_MS, b"1.001,1.002,1,1.001,inf"),
        _line(_FIRST_FEED_MS + 3 * MINUTE_MS, b"1e0,1.002,1,1.001,0"),
        _line(_FIRST_FEED_MS + 3 * MINUTE_MS, b"1.001,1.002,1,1.001,1e-3"),
        _line(_FIRST_FEED_MS + 3 * MINUTE_MS, b"1.001,1.002,1,1.001,"),
        _line(_FIRST_FEED_MS + 3 * MINUTE_MS, b"1.001,,1,1.001,0"),
        _line(_FIRST_FEED_MS + 3 * MINUTE_MS, b"1.001,1.002,1,1.001,false"),
        _line(_FIRST_FEED_MS + 3 * MINUTE_MS, b"0,1.002,1,1.001,0"),
        _line(_FIRST_FEED_MS + 3 * MINUTE_MS, b"1.001,1.002,-1,1.001,0"),
        _line(_FIRST_FEED_MS + 3 * MINUTE_MS, b"1.001,1,1,1.001,0"),
        _line(_FIRST_FEED_MS + 3 * MINUTE_MS, b"1.001,1.002,1.002,1.001,0"),
        _line(_FIRST_FEED_MS + 3 * MINUTE_MS, b"1.001,1.002,1,1.001,-0.01"),
        _line(_FIRST_FEED_MS + 3 * MINUTE_MS, b"1.001,1.002,1,1.001"),
    ],
    ids=(
        "duplicate",
        "non-increasing",
        "unaligned",
        "int64-overflow",
        "bool-timestamp",
        "exponent-timestamp",
        "empty-timestamp",
        "off-grid",
        "nan-price",
        "inf-volume",
        "exponent-price",
        "exponent-volume",
        "empty-volume",
        "empty-price",
        "bool-volume",
        "zero-price",
        "negative-price",
        "high-below-open-close",
        "low-above-open-close",
        "negative-volume",
        "missing-column",
    ),
)
def test_invalid_m1_row_reports_file_and_data_row(
    tmp_path: Path, invalid_line: bytes
) -> None:
    path = tmp_path / "bid.csv"
    path.write_bytes(_HEADER + _line(_FIRST_FEED_MS + 2 * MINUTE_MS) + invalid_line)
    with pytest.raises(ValueError, match=r"bid\.csv: data row 2:"):
        list(read_is(path, Instrument.XAUUSD))


def test_invalid_header_reports_file(tmp_path: Path) -> None:
    path = tmp_path / "bid.csv"
    path.write_bytes(b"timestamp,price\n")
    with pytest.raises(ValueError, match=r"bid\.csv: invalid M1 header"):
        list(read_is(path, Instrument.XAUUSD))


@pytest.mark.parametrize(
    "timestamp_ms",
    [-9_223_372_036_854_720_000, _FIRST_FEED_MS - MINUTE_MS, 4_102_444_800_000],
    ids=["extreme-int64", "before-2000", "at-2100"],
)
def test_out_of_domain_timestamp_reports_file_and_row(
    tmp_path: Path, timestamp_ms: int
) -> None:
    path = tmp_path / "bid.csv"
    path.write_bytes(_HEADER + _line(timestamp_ms))
    with pytest.raises(ValueError, match=r"bid\.csv: data row 1:.*feed domain"):
        list(read_is(path, Instrument.XAUUSD))


def test_csv_reader_accepts_last_feed_minute_before_stopping_at_is_cut(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bid.csv"
    path.write_bytes(_HEADER + _line(4_102_444_740_000, b"unparsed after cut"))
    assert list(read_is(path, Instrument.XAUUSD)) == []


@pytest.mark.parametrize(
    "field", [b"1" * 64, b"." + b"1" * 63], ids=["integer", "fraction-only"]
)
def test_volume_accepts_64_normalized_characters(tmp_path: Path, field: bytes) -> None:
    path = tmp_path / "bid.csv"
    path.write_bytes(_HEADER + _line(_FIRST_FEED_MS, b"1,1,1,1," + field))
    (row,) = read_is(path, Instrument.XAUUSD)
    assert row.volume == Fraction(field.decode("ascii"))


def test_fraction_only_volume_rejects_65_normalized_characters(tmp_path: Path) -> None:
    path = tmp_path / "bid.csv"
    path.write_bytes(_HEADER + _line(_FIRST_FEED_MS, b"1,1,1,1,." + b"1" * 64))
    with pytest.raises(
        ValueError, match=r"bid\.csv: data row 1: numeric field too long"
    ):
        list(read_is(path, Instrument.XAUUSD))


@pytest.mark.parametrize("column", [1, 5], ids=["price", "volume"])
def test_decimal_padding_beyond_integer_digit_limit(
    tmp_path: Path, column: int
) -> None:
    path = tmp_path / "bid.csv"
    original = _line(_FIRST_FEED_MS)
    path.write_bytes(_HEADER + original)
    expected = list(read_is(path, Instrument.XAUUSD))
    fields = original.rstrip(b"\n").split(b",")
    fields[column] = b"0" * 5000 + fields[column] + b"0" * 5000
    path.write_bytes(_HEADER + b",".join(fields) + b"\n")
    assert list(read_is(path, Instrument.XAUUSD)) == expected


@pytest.mark.parametrize("column", [1, 5], ids=["price", "volume"])
def test_normalized_numeric_field_longer_than_64_reports_row(
    tmp_path: Path, column: int
) -> None:
    path = tmp_path / "bid.csv"
    fields = _line(_FIRST_FEED_MS).rstrip(b"\n").split(b",")
    fields[column] = b"1" * 65 + b".000"
    path.write_bytes(_HEADER + b",".join(fields) + b"\n")
    with pytest.raises(
        ValueError, match=r"bid\.csv: data row 1: numeric field too long"
    ):
        list(read_is(path, Instrument.XAUUSD))


def _quote(timestamp_ms: int, open_ticks: int, close_ticks: int) -> M1Row:
    return M1Row(
        timestamp_ms,
        OHLC(
            open_ticks,
            max(open_ticks, close_ticks),
            min(open_ticks, close_ticks),
            close_ticks,
        ),
        Fraction(1),
    )


def test_pair_join_keeps_one_sided_rows_and_independent_flags() -> None:
    t1, t2, t3, t4 = (index * MINUTE_MS for index in range(1, 5))
    bid = (_quote(0, 2, 2), _quote(t2, 3, 2), _quote(t3, 2, 3), _quote(t4, 1, 1))
    ask = (_quote(t1, 2, 2), _quote(t2, 2, 2), _quote(t3, 2, 2), _quote(t4, 2, 2))
    pairs = list(pair_minutes(bid, ask))
    assert [pair.timestamp_ms for pair in pairs] == [0, t1, t2, t3, t4]
    assert pairs[0].bid is bid[0] and pairs[0].ask is None
    assert pairs[1].bid is None and pairs[1].ask is ask[0]
    assert pairs[2].bid is bid[1] and pairs[2].ask is ask[1]
    assert [(pair.open_flag, pair.close_flag) for pair in pairs] == [
        (PairFlag.ONE_SIDED, PairFlag.ONE_SIDED),
        (PairFlag.ONE_SIDED, PairFlag.ONE_SIDED),
        (PairFlag.CROSSED, PairFlag.ZERO_SPREAD),
        (PairFlag.ZERO_SPREAD, PairFlag.CROSSED),
        (PairFlag.VALID, PairFlag.VALID),
    ]
    assert [(pair.open_flag.valid, pair.close_flag.valid) for pair in pairs] == [
        (False, False),
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    ]


def test_locked_read_and_extract_stop_at_poisoned_holdout(tmp_path: Path) -> None:
    path = tmp_path / "bid.csv"
    last_is = HOLDOUT_START_MS - MINUTE_MS
    prefix = (
        _HEADER.replace(b"\n", b"\r\n")
        + _line(_FIRST_FEED_MS)
        + _line(last_is, end=b"\r\n")
    )
    content = prefix + _line(HOLDOUT_START_MS, b"\xff,garbage") + b"garbage timestamp\n"
    path.write_bytes(content)
    manifest = _manifest(tmp_path, path, content)
    rows = list(read_is(path, Instrument.XAUUSD))
    assert [row.timestamp_ms for row in rows] == [_FIRST_FEED_MS, last_is]
    assert rows[-1].close_ms == HOLDOUT_START_MS
    output = tmp_path / "is.csv"
    digest = extract_is(path, Instrument.XAUUSD, manifest, output)
    assert output.read_bytes() == prefix
    assert digest == sha256(prefix).hexdigest()


def test_extract_checks_source_hash_before_csv_validation(tmp_path: Path) -> None:
    path = tmp_path / "bid.csv"
    path.write_bytes(b"invalid header\n")
    manifest = _manifest(tmp_path, path, _HEADER)
    output = tmp_path / "is.csv"
    with pytest.raises(ValueError, match=r"bid\.csv: sha256"):
        extract_is(path, Instrument.XAUUSD, manifest, output)
    assert not output.exists()


def test_extract_removes_partial_output_after_invalid_is_row(tmp_path: Path) -> None:
    path = tmp_path / "bid.csv"
    content = _HEADER + _line(_FIRST_FEED_MS) + _line(_FIRST_FEED_MS)
    path.write_bytes(content)
    manifest = _manifest(tmp_path, path, content)
    output = tmp_path / "is.csv"
    with pytest.raises(ValueError, match=r"bid\.csv: data row 2"):
        extract_is(path, Instrument.XAUUSD, manifest, output)
    assert not output.exists()
