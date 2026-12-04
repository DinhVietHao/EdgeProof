"""Exercise candle parsing and registered dataset integrity checks."""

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
