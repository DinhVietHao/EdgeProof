"""Synthetic source fixtures for the exact M1 adapter and its IS boundary."""

from fractions import Fraction
from hashlib import sha256
from os import environ
from pathlib import Path

import pytest
from engine.screening import HOLDOUT_START_MS, MINUTE_MS, data
from engine.screening.data import (
    OHLC,
    Instrument,
    M1Row,
    PairFlag,
    SwapMode,
    SwapSpec,
    extract_is,
    load_swap_snapshot,
    pair_minutes,
    read_is,
    source_path,
)

_HEADER = b"timestamp,open,high,low,close,volume\n"
_FIRST_FEED_MS = 946_684_800_000
_VALUES = b"1.001,1.002,1,1.001,0.000000001"

_SWAP_TEST_HEADER = (
    "name path description currency_base currency_profit currency_margin digits "
    "point trade_tick_size trade_tick_value trade_contract_size trade_calc_mode "
    "swap_mode swap_long swap_short swap_rollover3days swap_sun swap_mon swap_tue "
    "swap_wed swap_thu swap_fri swap_sat bid ask trade_calc_mode_name swap_mode_name "
    "swap_rollover3days_name"
).split()


def _snapshot_lines() -> list[str]:
    metadata = [
        "#snapshot_utc\t2026.12.10 10:03:43",
        "#company\tCourtier privé",
        "#server\tBroker-Live",
        "#account_currency\tUSD",
        "#account_trade_mode\t2\tACCOUNT_TRADE_MODE_REAL",
        "#terminal_build\t6380",
    ]
    symbols = [
        "XAUUSD.s",
        "XAGUSD.s",
        "EURUSD.s",
        "GBPUSD.s",
        "USDJPY.s",
        "AUDUSD.s",
        "GER40.s",
        "UKOUSD.s",
        *(f"unused-{n}" for n in range(1476)),
    ]
    rows = [
        "\t".join(
            [
                symbol,
                f"Test\\{symbol}",
                "Métal",
                "AAA",
                "USD",
                "USD",
                "2",
                "0.0100",
                "0.0100",
                "1.000",
                "100.00",
                "4",
                "1",
                "-66.9100",
                "29.4400",
                "3",
                "0.00",
                "1.00",
                "1.00",
                "3.00",
                "1.00",
                "1.00",
                "0.00",
                "0.00",
                "0.00",
                "SYMBOL_CALC_MODE_CFD",
                "SYMBOL_SWAP_MODE_POINTS",
                "WEDNESDAY",
            ]
        )
        for symbol in symbols
    ]
    return [*metadata, "\t".join(_SWAP_TEST_HEADER), *rows]


def _write_swap_fixture(
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lines: list[str],
    *,
    ending: str = "\r\n",
) -> None:
    raw = (ending.join(lines) + ending).encode("iso-8859-1")
    path.write_bytes(raw)
    # Pin each synthetic fixture to exercise the parser through the public entry point.
    monkeypatch.setattr(data, "SWAP_SNAPSHOT_SHA256", sha256(raw).hexdigest())


def test_swap_snapshot_selects_mapped_symbols_and_parses_exact_decimals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "swaps.tsv"
    _write_swap_fixture(path, monkeypatch, _snapshot_lines())
    specs = load_swap_snapshot(path)
    assert set(specs) == set(Instrument)
    assert specs[Instrument.XAUUSD] == SwapSpec(
        Instrument.XAUUSD,
        "USD",
        SwapMode.POINTS,
        Fraction(-6691, 100),
        Fraction(736, 25),
        Fraction(1, 100),
        Fraction(100),
        (1, 1, 3, 1, 1),
    )


def _write_invalid_selected_swap_field(
    path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: str
) -> None:
    lines = _snapshot_lines()
    fields = lines[7].split("\t")
    fields[_SWAP_TEST_HEADER.index(field)] = value
    lines[7] = "\t".join(fields)
    _write_swap_fixture(path, monkeypatch, lines)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("point", "0", "positive"),
        ("trade_contract_size", "-1", "positive"),
        ("swap_long", "1e-5", "decimal"),
        ("swap_short", "1/3", "decimal"),
        ("swap_mon", "2.00", "weekday swap ratio"),
        ("swap_fri", "0.5", "weekday swap ratio"),
        ("swap_mode_name", "SYMBOL_SWAP_MODE_DISABLED", "SwapMode"),
    ],
)
def test_swap_snapshot_rejects_invalid_selected_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: str, error: str
) -> None:
    path = tmp_path / "swaps.tsv"
    _write_invalid_selected_swap_field(path, monkeypatch, field, value)
    with pytest.raises(
        ValueError, match=rf"swaps\.tsv: swap symbol XAUUSD\.s:.*{error}"
    ):
        load_swap_snapshot(path)


@pytest.mark.parametrize("field", ["swap_sun", "swap_sat"])
def test_f05_swap_snapshot_rejects_weekend_ratio_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    path = tmp_path / "swaps.tsv"
    _write_invalid_selected_swap_field(path, monkeypatch, field, "2.00")
    with pytest.raises(ValueError, match=rf"swap symbol XAUUSD\.s:.*{field}='2\.00'"):
        load_swap_snapshot(path)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("lf", "requires CRLF"),
        ("header", "invalid swap snapshot header"),
        ("short", "expected 1484 swap symbols"),
        ("missing", "missing swap symbols: XAUUSD"),
        ("duplicate", "duplicate swap row"),
    ],
)
def test_swap_snapshot_rejects_invalid_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str, error: str
) -> None:
    path = tmp_path / "swaps.tsv"
    lines = _snapshot_lines()
    if change == "header":
        lines[6] = lines[6].replace("point", "invalid")
    elif change == "short":
        lines.pop()
    elif change == "missing":
        lines[7] = lines[7].replace("XAUUSD.s", "unmapped")
    elif change == "duplicate":
        lines[-1] = lines[7]
    _write_swap_fixture(
        path, monkeypatch, lines, ending="\n" if change == "lf" else "\r\n"
    )
    with pytest.raises(ValueError, match=error):
        load_swap_snapshot(path)


def test_swap_snapshot_hash_is_checked_before_schema(tmp_path: Path) -> None:
    path = tmp_path / "swaps.tsv"
    path.write_bytes(b"bad header")
    with pytest.raises(ValueError, match="swaps.tsv: swap snapshot SHA256 mismatch"):
        load_swap_snapshot(path)


def test_swap_snapshot_io_error_propagates(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_swap_snapshot(tmp_path / "missing.tsv")


def _owner_swap_snapshot_path() -> Path:
    configured_dir = environ.get("EDGEPROOF_DATA_DIR")
    if not configured_dir:
        pytest.skip(
            "EDGEPROOF_DATA_DIR is unset or empty; opt in to owner swap metadata"
        )
    return Path(configured_dir) / "swaps" / "edgeproof-swaps-20261210-1003-v2.tsv"


def test_f06_owner_swap_snapshot_requires_explicit_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EDGEPROOF_DATA_DIR", raising=False)
    with pytest.raises(pytest.skip.Exception, match="EDGEPROOF_DATA_DIR is unset"):
        _owner_swap_snapshot_path()
    monkeypatch.setenv("EDGEPROOF_DATA_DIR", str(tmp_path))
    assert _owner_swap_snapshot_path() == (
        tmp_path / "swaps" / "edgeproof-swaps-20261210-1003-v2.tsv"
    )


def test_pinned_owner_swap_snapshot_metadata() -> None:
    specs = load_swap_snapshot(_owner_swap_snapshot_path())
    assert set(specs) == set(Instrument)
    jpy, ger40 = specs[Instrument.USDJPY], specs[Instrument.DEUIDXEUR]
    assert jpy == SwapSpec(
        Instrument.USDJPY,
        "JPY",
        SwapMode.POINTS,
        Fraction(673, 100),
        Fraction(-1069, 50),
        Fraction(1, 1000),
        Fraction(100_000),
        (1, 1, 3, 1, 1),
    )
    assert ger40 == SwapSpec(
        Instrument.DEUIDXEUR,
        "EUR",
        SwapMode.CURRENCY_SYMBOL,
        Fraction(-40107, 10000),
        Fraction(2133, 5000),
        Fraction(1, 100),
        Fraction(1),
        (1, 1, 1, 1, 3),
    )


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
