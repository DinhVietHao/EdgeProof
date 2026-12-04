"""Exercise candle parsing and registered dataset integrity checks."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from engine.data import CandleDataError, DatasetSpec, load_registered, read_candles_csv

from engine import data

HEADER = "Date;Open;High;Low;Close;Volume\n"
FIRST = "2026.01.02 14:00;10;14;8;12;0\n"
SECOND = "2026.01.05 14:00;12;15;9;11;120\n"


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
