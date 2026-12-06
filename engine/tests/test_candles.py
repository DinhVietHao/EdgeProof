"""Exercise candle parsing and registered dataset integrity checks."""

import csv
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from engine.data import (
    CandleDataError,
    Candles,
    DatasetSpec,
    VolumeKind,
    load_registered,
    read_candles_csv,
)
from numpy.typing import NDArray

from engine import data

HEADER = "Date;Open;High;Low;Close;Volume\n"
FIRST = "2026.01.02 14:00;10;14;8;12;0\n"
SECOND = "2026.01.05 14:00;12;15;9;11;120\n"


@pytest.mark.parametrize(
    ("close", "message"),
    [
        (np.array([10.0, 11.0]), "close: expected 1 rows, got 2"),
        (np.array([10], dtype=np.int64), "close: expected dtype float64, got int64"),
        (np.array([[10.0]]), "close: expected a one-dimensional array"),
    ],
    ids=["unequal-length", "wrong-dtype", "two-dimensional"],
)
def test_direct_construction_rejects_invalid_close(
    close: NDArray[np.generic], message: str
) -> None:
    ts = np.array(["2026-01-02T14:00"], dtype="datetime64[m]")
    prices = np.array([10.0])
    with pytest.raises(CandleDataError, match=message):
        Candles(
            ts,
            prices,
            prices,
            prices,
            cast(NDArray[np.float64], close),
            prices,
            "tick",
            None,
            "digest",
        )


def test_direct_construction_rejects_non_minute_timestamps() -> None:
    ts = np.array(["2026-01-02T14:00:00"], dtype="datetime64[s]")
    prices = np.array([10.0])
    with pytest.raises(CandleDataError, match="ts: expected dtype"):
        Candles(ts, prices, prices, prices, prices, prices, "tick", None, "digest")


def test_direct_construction_rejects_unknown_volume_kind_value() -> None:
    ts = np.array(["2026-01-02T14:00"], dtype="datetime64[m]")
    prices = np.array([10.0])
    volume_kind = cast(VolumeKind, "contracts")
    with pytest.raises(CandleDataError, match="invalid volume_kind 'contracts'"):
        Candles(ts, prices, prices, prices, prices, prices, volume_kind, None, "digest")


@pytest.mark.parametrize(
    "volume_kind",
    [np.array(["tick"]), np.array(["tick", "real"]), 1],
    ids=["single-element-array", "multi-element-array", "integer"],
)
def test_candles_rejects_non_string_volume_kind(volume_kind: object) -> None:
    ts = np.array(["2026-01-02T14:00"], dtype="datetime64[m]")
    prices = np.array([10.0])
    invalid_kind = cast(VolumeKind, volume_kind)
    with pytest.raises(CandleDataError, match="invalid volume_kind"):
        Candles(
            ts, prices, prices, prices, prices, prices, invalid_kind, None, "digest"
        )


def test_direct_construction_keeps_immutable_copies() -> None:
    original_timestamp = np.datetime64("2026-01-02T14:00", "m")
    ts = np.array([original_timestamp])
    prices = np.array([10.0])
    candles = Candles(
        ts, prices, prices, prices, prices, prices, "tick", None, "digest"
    )

    ts[0] = np.datetime64("2026-01-05T14:00", "m")
    prices[0] = 99.0

    np.testing.assert_array_equal(candles.ts, [original_timestamp])
    columns = (candles.open, candles.high, candles.low, candles.close, candles.volume)
    for column in columns:
        np.testing.assert_array_equal(column, [10.0])
    for array in (candles.ts, *columns):
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE"):
            array.setflags(write=True)


def test_reads_bom_metadata_and_immutable_columns_without_filling_gaps(
    tmp_path: Path,
) -> None:
    path = tmp_path / "candles.csv"
    raw = ("\ufeff" + HEADER + FIRST + SECOND).encode()
    path.write_bytes(raw)

    candles = read_candles_csv(path, volume_kind="real", timezone="UTC")

    assert candles.volume_kind == "real"
    assert candles.timezone == "UTC"
    assert candles.source_sha256 == sha256(raw).hexdigest()
    assert candles.ts.dtype == np.dtype("datetime64[m]")
    np.testing.assert_array_equal(
        candles.ts, np.array(["2026-01-02T14:00", "2026-01-05T14:00"], "datetime64[m]")
    )
    columns = (candles.open, candles.high, candles.low, candles.close, candles.volume)
    assert all(column.dtype == np.float64 for column in columns)
    assert all(not column.flags.writeable for column in (candles.ts, *columns))
    np.testing.assert_array_equal(
        columns, [[10, 12], [14, 15], [8, 9], [12, 11], [0, 120]]
    )


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("date;Open;High;Low;Close;Volume\n" + FIRST, "expected header"),
        ('"Date";Open;High;Low;Close;Volume\n' + FIRST, "expected header"),
        (HEADER, "at least one data row"),
        (HEADER + FIRST + FIRST, "not increasing"),
        (HEADER + SECOND + FIRST, "not increasing"),
        (HEADER + FIRST.replace("14;8", "11;8"), "inconsistent OHLC"),
        (HEADER + FIRST.replace("14;8", "14;11"), "inconsistent OHLC"),
        (HEADER + FIRST.replace(";0", ";-1"), "negative volume"),
        (HEADER + FIRST.replace(";0", ";inf"), "non-finite"),
        (HEADER + FIRST.replace(";10", ";nan"), "non-finite"),
        (HEADER + FIRST.replace(".01.", ".1."), "invalid Date"),
        (HEADER + FIRST.replace(".02 ", ".32 "), "invalid Date"),
        (HEADER + FIRST.replace(";0", ""), "expected six fields"),
    ],
)
def test_invalid_csv_fails_closed(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "invalid.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(CandleDataError, match=message):
        read_candles_csv(path, volume_kind="unknown", timezone=None)


def test_registered_checks_digest_before_parsing(tmp_path: Path) -> None:
    path = tmp_path / "XAU_1h_data.csv"
    path.write_bytes(b"not even a CSV")
    with pytest.raises(CandleDataError, match="sha256"):
        load_registered(path.name, tmp_path)


def test_registered_rejects_valid_csv_with_matching_row_count_and_wrong_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "example.csv"
    path.write_text(HEADER + SECOND, encoding="utf-8")
    spec = DatasetSpec(sha256((HEADER + FIRST).encode()).hexdigest(), 1, "tick", None)
    monkeypatch.setattr(data, "REGISTERED_DATASETS", {path.name: spec})
    parsed = read_candles_csv(
        path, volume_kind=spec.volume_kind, timezone=spec.timezone
    )
    assert len(parsed.ts) == spec.rows
    assert parsed.source_sha256 != spec.sha256
    with pytest.raises(CandleDataError, match="sha256"):
        load_registered(path.name, tmp_path)


def test_xau_registry_records_tick_volume_and_unknown_timezone() -> None:
    spec = data.REGISTERED_DATASETS["XAU_1h_data.csv"]
    assert spec.volume_kind == "tick"
    assert spec.timezone is None


def test_xau_m1_registry_records_pinned_dataset_metadata() -> None:
    spec = data.REGISTERED_DATASETS["XAU_1m_data.csv"]
    assert spec.sha256 == (
        "996bc9d249a3d57b29f31efe5d9ed7429486fd935ef4ed2dd664ea26dc8e6cd7"
    )
    assert spec.rows == 6_789_606
    assert spec.volume_kind == "tick"
    assert spec.timezone is None


@pytest.mark.parametrize("expected_rows", [1, 2])
def test_registered_checks_row_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expected_rows: int
) -> None:
    raw = (HEADER + FIRST).encode()
    (tmp_path / "example.csv").write_bytes(raw)
    spec = DatasetSpec(sha256(raw).hexdigest(), expected_rows, "tick", None)
    monkeypatch.setattr(data, "REGISTERED_DATASETS", {"example.csv": spec})
    monkeypatch.setenv("EDGEPROOF_DATA_DIR", str(tmp_path))

    if expected_rows == 2:
        with pytest.raises(CandleDataError, match="row count 1, expected 2"):
            load_registered("example.csv")
        return
    candles = load_registered("example.csv")
    assert candles.volume_kind == "tick"
    assert candles.timezone is None


def test_missing_data_dir_names_required_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EDGEPROOF_DATA_DIR", raising=False)
    with pytest.raises(CandleDataError, match="EDGEPROOF_DATA_DIR"):
        load_registered("XAU_1h_data.csv")


@pytest.mark.parametrize(
    "endings",
    [
        ("\n", "\n", "\n"),
        ("\r\n", "\r\n", "\r\n"),
        ("\r", "\r", "\r"),
        ("\r\n", "\n", ""),
    ],
    ids=["lf", "crlf", "bare-cr", "mixed-no-final-newline"],
)
def test_csv_record_endings(tmp_path: Path, endings: tuple[str, ...]) -> None:
    path = tmp_path / "candles.csv"
    raw = "".join(
        line.rstrip("\n") + ending
        for line, ending in zip((HEADER, FIRST, SECOND), endings, strict=True)
    ).encode()
    path.write_bytes(raw)
    candles = read_candles_csv(path, volume_kind="tick", timezone=None)
    np.testing.assert_array_equal(
        candles.ts,
        [np.datetime64("2026-01-02T14:00"), np.datetime64("2026-01-05T14:00")],
    )
    np.testing.assert_array_equal(candles.open, [10.0, 12.0])
    assert candles.source_sha256 == sha256(raw).hexdigest()


@pytest.mark.parametrize(
    "volume",
    ['"\r\n +1.2e1\t "', "\u2003+１_２.\u00a0", "12.", ".12e2", '"12"'],
)
def test_csv_accepts_quoted_fields_and_python_float_syntax(
    tmp_path: Path, volume: str
) -> None:
    path = tmp_path / "candles.csv"
    path.write_bytes((HEADER + f'"0001.01.01 00:00";-2;-2;-2;-2;{volume}\n').encode())
    candles = read_candles_csv(path, volume_kind="tick", timezone=None)
    np.testing.assert_array_equal(candles.ts, [np.datetime64("0001-01-01T00:00")])
    np.testing.assert_array_equal(candles.volume, [12.0])
    np.testing.assert_array_equal(
        (candles.open, candles.high, candles.low, candles.close), [[-2.0]] * 4
    )


@pytest.mark.parametrize("volume", ["-0", "-1e-999"])
def test_csv_preserves_negative_zero_and_binary64_rounding(
    tmp_path: Path, volume: str
) -> None:
    path = tmp_path / "candles.csv"
    halfway = "1.00000000000000011102230246251565404236316680908203125"
    path.write_text(
        HEADER
        + f"2000.02.29 00:00;{halfway};2;0;1;{volume}\n"
        + "9999.12.31 23:59;1;1;1;1;-0\n",
        encoding="utf-8",
    )
    candles = read_candles_csv(path, volume_kind="tick", timezone=None)
    assert (candles.open == 1.0).all()
    assert (candles.volume == 0.0).all()
    assert np.signbit(candles.volume).all()
    assert candles.ts[0] == np.datetime64("2000-02-29T00:00")
    assert candles.ts[1] == np.datetime64("9999-12-31T23:59")


def test_csv_plain_decimal_fields_preserve_float_bits(tmp_path: Path) -> None:
    path = tmp_path / "candles.csv"
    fields = (
        "9007199254740993",
        "9007199254740995",
        "-0.000",
        "1.0000000000000002",
        "-0",
    )
    path.write_text(HEADER + "0001.01.01 00:00;" + ";".join(fields), encoding="utf-8")
    candles = read_candles_csv(path, volume_kind="tick", timezone=None)
    columns = (candles.open, candles.high, candles.low, candles.close, candles.volume)
    assert (
        b"".join(column.tobytes() for column in columns)
        == np.array([float(field) for field in fields], dtype=np.float64).tobytes()
    )


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"\xef\xbb\xbf",
        b"\n",
        b" " + HEADER.encode(),
        HEADER.replace("Volume", "Volume ").encode(),
        HEADER.replace(";", ",").encode(),
        HEADER.replace("Open;High", "High;Open").encode(),
        b"\xef\xbb\xbf\xef\xbb\xbf" + HEADER.encode(),
    ],
)
def test_csv_requires_exact_first_header_line(tmp_path: Path, raw: bytes) -> None:
    path = tmp_path / "candles.csv"
    path.write_bytes(raw)
    with pytest.raises(CandleDataError) as error:
        read_candles_csv(path, volume_kind="tick", timezone=None)
    assert str(error.value) == f"{path}: expected header {HEADER.rstrip()}"


def test_csv_rejects_invalid_utf8_before_inspecting_header(tmp_path: Path) -> None:
    path = tmp_path / "candles.csv"
    path.write_bytes(b"not a header\n\xff")
    with pytest.raises(CandleDataError, match="utf-8.*invalid start byte"):
        read_candles_csv(path, volume_kind="tick", timezone=None)


def test_csv_header_without_line_ending_has_no_data(tmp_path: Path) -> None:
    path = tmp_path / "candles.csv"
    path.write_text(HEADER.rstrip("\n"), encoding="utf-8")
    with pytest.raises(CandleDataError, match="at least one data row"):
        read_candles_csv(path, volume_kind="tick", timezone=None)


@pytest.mark.parametrize(
    ("content", "diagnostic"),
    [
        ("\n" + FIRST, "2: expected six fields, got 0"),
        (FIRST + "\n" + SECOND, "3: expected six fields, got 0"),
        (FIRST + "\r\n", "3: expected six fields, got 0"),
        (" \t\n", "2: expected six fields, got 1"),
        (FIRST.rstrip("\n") + ";\n", "2: expected six fields, got 7"),
        (FIRST.replace(";0", ';"0"x'), "2: ';' expected after '\"'"),
        (FIRST.replace(";0", ';"0'), "2: unexpected end of data"),
        (FIRST.replace(";0", ';"\r\n1""2"'), "3: invalid OHLCV number"),
        (FIRST.replace(";0", ';0"'), "2: invalid OHLCV number"),
        (FIRST.replace(";0", ";\ufeff0"), "2: invalid OHLCV number"),
        (FIRST.replace(";0", ";#0"), "2: invalid OHLCV number"),
    ],
)
def test_csv_preserves_strict_tokenization_and_line_numbers(
    tmp_path: Path, content: str, diagnostic: str
) -> None:
    path = tmp_path / "candles.csv"
    path.write_bytes((HEADER + content).encode())
    with pytest.raises(CandleDataError) as error:
        read_candles_csv(path, volume_kind="tick", timezone=None)
    assert str(error.value).startswith(f"{path}:{diagnostic}")


def test_csv_honors_active_field_size_limit(tmp_path: Path) -> None:
    path = tmp_path / "candles.csv"
    path.write_text(HEADER + FIRST, encoding="utf-8")
    previous_limit = csv.field_size_limit(15)
    try:
        with pytest.raises(CandleDataError, match="field larger than field limit"):
            read_candles_csv(path, volume_kind="tick", timezone=None)
    finally:
        csv.field_size_limit(previous_limit)


@pytest.mark.parametrize(
    "date",
    [
        "026.01.02 14:00",
        "2026.01.2 14:00",
        "2026.01.02 4:00",
        "2026.01.02 14:0",
        "2026.01.02 14:00:00",
        " 2026.01.02 14:00",
        "2026.01.02 14:00 ",
        "2026-01-02 14:00",
        "２０２６.01.02 14:00",
        "2026.00.02 14:00",
        "2026.13.02 14:00",
        "2026.01.00 14:00",
        "1900.02.29 14:00",
        "0000.01.02 14:00",
        "2026.01.02 24:00",
        "2026.01.02 14:60",
    ],
)
def test_csv_rejects_other_date_shapes_and_out_of_range_parts(
    tmp_path: Path, date: str
) -> None:
    path = tmp_path / "candles.csv"
    path.write_text(HEADER + f"{date};10;14;8;12;0\n", encoding="utf-8")
    with pytest.raises(CandleDataError, match="invalid Date"):
        read_candles_csv(path, volume_kind="tick", timezone=None)


@pytest.mark.parametrize(
    ("prefix", "suffix"),
    [
        pytest.param(" ", "", id="leading-1-space"),
        pytest.param(" " * 6, "", id="leading-6-spaces"),
        pytest.param(" " * 9, "", id="leading-9-spaces"),
        pytest.param(" " * 12, "", id="leading-12-spaces"),
        pytest.param("\t", "", id="leading-1-tab"),
        pytest.param("\t" * 6, "", id="leading-6-tabs"),
        pytest.param("\t" * 9, "", id="leading-9-tabs"),
        pytest.param("\t" * 12, "", id="leading-12-tabs"),
        pytest.param(" \t" * 3, "", id="leading-mixed"),
        pytest.param("", " ", id="trailing-1-space"),
        pytest.param("", "\t", id="trailing-1-tab"),
    ],
)
def test_csv_rejects_whitespace_around_date(
    tmp_path: Path, prefix: str, suffix: str
) -> None:
    """Reject surrounding whitespace when the bulk reader checks the date.

    Ten thousand valid, increasing rows trigger the bulk scanner's
    "end - offset > _SCAN_BYTES" condition. The malformed first row fails
    "_PLAIN_ROWS.fullmatch(raw, offset, end)" and falls back to strict CSV.
    """
    path = tmp_path / "candles.csv"
    first_minute = datetime(2024, 1, 1)
    following_rows = "".join(
        f"{first_minute + timedelta(minutes=minute):%Y.%m.%d %H:%M};1;2;-2;-1;0\n"
        for minute in range(1, 10_001)
    )
    first_row = f"{prefix}{first_minute:%Y.%m.%d %H:%M}{suffix};1;2;-2;-1;0\n"
    path.write_text(HEADER + first_row + following_rows, encoding="utf-8")

    with pytest.raises(CandleDataError) as error:
        read_candles_csv(path, volume_kind="tick", timezone=None)

    assert ":2: invalid Date" in str(error.value)
    assert "expected YYYY.MM.DD HH:MM" in str(error.value)


@pytest.mark.parametrize(
    "volume", ["", " ", "0x10", "1,000", "1,2", "1__2", "1\0", "12x"]
)
def test_csv_rejects_invalid_float_syntax(tmp_path: Path, volume: str) -> None:
    path = tmp_path / "candles.csv"
    path.write_text(HEADER + FIRST.replace(";0", f";{volume}"), encoding="utf-8")
    with pytest.raises(CandleDataError, match="invalid OHLCV number"):
        read_candles_csv(path, volume_kind="tick", timezone=None)


@pytest.mark.parametrize("volume", ["-Infinity", "1e999", "+NaN"])
def test_csv_rejects_non_finite_python_float_variants(
    tmp_path: Path, volume: str
) -> None:
    path = tmp_path / "candles.csv"
    path.write_text(HEADER + FIRST.replace(";0", f";{volume}"), encoding="utf-8")
    with pytest.raises(CandleDataError, match="non-finite OHLCV value"):
        read_candles_csv(path, volume_kind="tick", timezone=None)


@pytest.mark.parametrize(
    ("content", "diagnostic"),
    [
        (FIRST.replace("2026", "bad!").replace(";0", ";") + '"', "2: invalid Date"),
        (FIRST.replace(";10", ";nan").replace(";0", ";x"), "2: invalid OHLCV number"),
        (FIRST.replace(";14", ";1").replace(";0", ";inf"), "2: non-finite OHLCV value"),
        (FIRST.replace(";14", ";1").replace(";0", ";-1"), "2: inconsistent OHLC"),
        (FIRST + FIRST.replace(";0", ";-1") + "\n", "3: negative volume"),
        (FIRST + FIRST + '"', "3: Date '2026.01.02 14:00' is not increasing"),
    ],
)
def test_csv_reports_first_validation_failure(
    tmp_path: Path, content: str, diagnostic: str
) -> None:
    path = tmp_path / "candles.csv"
    path.write_text(HEADER + content, encoding="utf-8")
    invalid_kind = cast(VolumeKind, "contracts")
    with pytest.raises(CandleDataError) as error:
        read_candles_csv(path, volume_kind=invalid_kind, timezone=None)
    assert str(error.value).startswith(f"{path}:{diagnostic}")


def test_csv_wraps_file_read_errors(tmp_path: Path) -> None:
    path = tmp_path / "missing.csv"
    with pytest.raises(CandleDataError, match="missing[.]csv: .*No such file"):
        read_candles_csv(path, volume_kind="tick", timezone=None)


def test_registered_rejects_unknown_name(tmp_path: Path) -> None:
    with pytest.raises(
        CandleDataError, match="unknown registered dataset 'missing[.]csv'"
    ):
        load_registered("missing.csv", tmp_path)
