"""Synthetic source fixtures for the exact M1 adapter and its IS boundary."""

from fractions import Fraction
from hashlib import sha256
from os import environ
from pathlib import Path
from re import escape
from typing import cast

import pytest
from engine.screening import HOLDOUT_START_MS, MINUTE_MS, data, ledger, runner
from engine.screening.data import (
    FX3_SOURCE_MANIFESTS,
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
_FX3 = (Instrument.NZDUSD, Instrument.USDCAD, Instrument.USDCHF)
_FX3_MANIFEST_PATHS = tuple(
    f"{instrument}/{instrument}-m1-{side}-2005-2025.csv"
    for instrument in ("nzdusd", "usdcad", "usdchf")
    for side in ("bid", "ask")
)

_SWAP_TEST_HEADER = (
    "name path description currency_base currency_profit currency_margin digits "
    "point trade_tick_size trade_tick_value trade_contract_size trade_calc_mode "
    "swap_mode swap_long swap_short swap_rollover3days swap_sun swap_mon swap_tue "
    "swap_wed swap_thu swap_fri swap_sat bid ask trade_calc_mode_name swap_mode_name "
    "swap_rollover3days_name"
).split()


_PINNED_SWAP_FIELDS = (
    "name currency_base currency_profit swap_long swap_short "
    "trade_contract_size point swap_rollover3days swap_rollover3days_name "
    "swap_mode swap_mode_name swap_sun swap_mon swap_tue swap_wed swap_thu "
    "swap_fri swap_sat"
).split()
_PINNED_SWAP_ROWS = """\
XAUUSD.s XAU USD -66.91 29.44 100 0.01 3 WEDNESDAY 1 POINTS 0 1 1 3 1 1 0
XAGUSD.s XAG USD -5.40 3.38 5000 0.001 3 WEDNESDAY 1 POINTS 0 1 1 3 1 1 0
EURUSD.s EUR USD -5.91 1.59 100000 0.00001 3 WEDNESDAY 1 POINTS 0 1 1 3 1 1 0
GBPUSD.s GBP USD -3.65 -3.64 100000 0.00001 3 WEDNESDAY 1 POINTS 0 1 1 3 1 1 0
USDJPY.s USD JPY 6.73 -21.38 100000 0.001 3 WEDNESDAY 1 POINTS 0 1 1 3 1 1 0
AUDUSD.s AUD USD 0.49 -1.94 100000 0.00001 3 WEDNESDAY 1 POINTS 0 1 1 3 1 1 0
GER40.s EUR EUR -4.0107 0.4266 1 0.01 5 FRIDAY 2 CURRENCY_SYMBOL 0 1 1 1 1 3 0
UKOUSD.s USD USD 55.8963 -112.6407 1000 0.001 5 FRIDAY 1 POINTS 0 1 1 1 1 3 0
NZDUSD.s NZD USD -3.40 1.27 100000 0.00001 3 WEDNESDAY 1 POINTS 0 1 1 3 1 1 0
USDCAD.s USD CAD 2.38 -8.02 100000 0.00001 3 WEDNESDAY 1 POINTS 0 1 1 3 1 1 0
USDCHF.s USD CHF 6.17 -13.86 100000 0.00001 3 WEDNESDAY 1 POINTS 0 1 1 3 1 1 0
"""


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
        "NZDUSD.s",
        "USDCAD.s",
        "USDCHF.s",
        *(f"unused-{n}" for n in range(1473)),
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


def _pinned_swap_lines() -> list[str]:
    lines = _snapshot_lines()
    for index, pinned in enumerate(_PINNED_SWAP_ROWS.splitlines(), 7):
        fields = dict(zip(_SWAP_TEST_HEADER, lines[index].split("\t"), strict=True))
        fields.update(zip(_PINNED_SWAP_FIELDS, pinned.split(), strict=True))
        fields["swap_mode_name"] = f"SYMBOL_SWAP_MODE_{fields['swap_mode_name']}"
        lines[index] = "\t".join(fields.values())
    return lines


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


@pytest.mark.parametrize(
    ("instrument", "profit", "rates"),
    [
        (Instrument.NZDUSD, "USD", (Fraction(-17, 5), Fraction(127, 100))),
        (Instrument.USDCAD, "CAD", (Fraction(119, 50), Fraction(-401, 50))),
        (Instrument.USDCHF, "CHF", (Fraction(617, 100), Fraction(-693, 50))),
    ],
)
def test_fx3_swap_loader_returns_pinned_specs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    instrument: Instrument,
    profit: str,
    rates: tuple[Fraction, Fraction],
) -> None:
    path = tmp_path / "fx3-swaps.tsv"
    _write_swap_fixture(path, monkeypatch, _pinned_swap_lines())
    assert load_swap_snapshot(path)[instrument] == SwapSpec(
        instrument,
        profit,
        SwapMode.POINTS,
        *rates,
        Fraction(1, 100_000),
        Fraction(100_000),
        (1, 1, 3, 1, 1),
    )


def test_fx3_swap_loader_preserves_weekday_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = _pinned_swap_lines()
    index = next(i for i, line in enumerate(lines) if line.startswith("USDCHF.s\t"))
    fields = dict(zip(_SWAP_TEST_HEADER, lines[index].split("\t"), strict=True))
    fields["swap_mon"] = "0"
    lines[index] = "\t".join(fields.values())
    path = tmp_path / "fx3-swaps.tsv"
    _write_swap_fixture(path, monkeypatch, lines)
    assert load_swap_snapshot(path)[Instrument.USDCHF].weekday_ratios == (0, 1, 3, 1, 1)


def test_family_v1_matches_develop_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = ledger.family_manifest()
    assert ledger.FAMILY_ID == "edgeproof-screen-family-v1"
    assert ledger._digest(manifest) == (
        "72be026bfd22d5b30bb9123383ead7a6e5e8a15241f71810ea1d0393d3b13d61"
    )
    slots = cast(list[dict[str, object]], manifest["slots"])
    assert [slot["sha256"] for slot in slots if slot["status"] == "defined"] == [
        "04ccee471756772283b7ee1c6c5f8e2dbba2b5df2d13e9ff9164f2226fade41f",
        "020bed484635f475d810963ee8f4121cc329bb6c89713b6c82408d9a3f01244b",
        "8e224530a3a3897bcbc469e20a54913b906fdcf1f4d11926eecb54494fc39256",
        "9003e3a42b710557033dae22728cf3e16b60a6bf308d304ba9cfb4c35329aac9",
        "653a21668e88cc0f0342bfe048ef84817e0a79ba217ed276000d5b24143e7e6f",
        "79a4ed0c794fcb571a25490fb031ebc09fed71571541a4ae2c8a0404e57a68af",
        "02a4881ef2685eff2c34f63db175898d021158eb0d0caccec866c5d5edcd304d",
        "3c71ae8aa06bf7caf71ab18cb0726335011b1e1f6e7fb390487752143454a8af",
        "9e808eaf89d43a3a8cd6abf13e0cc225c599064ac22e699e704790df525f44dd",
        "68143cb42c9ccbf645f8040814e2194b2d967386486132b4cc593683ecd90c81",
        "fb664fed27a23af855619b136d10bbb67a2168b42d062e5e26171727ed2274ae",
        "7b0dd65827c1ad7567e7f3ea07ce45478d3e2f3121144db85e5723e1e9575b86",
        "d2719dd4797a013c21af99db00bc19ccf7517f78dcd60589107295ba8977d9ca",
        "f01e38c9e496ff87f3fad2bcca362546e7f342d3abece708ef3610b03d78715f",
        "7d2de883bf46f3d5ca5045a19be45c8c934c545ce7bc01305c1ea7dd9b1e6b1d",
        "8785e363ef00470dd0cb119783d26f4a838d97c34ff5ae53738bab08be158aea",
        "7bc67e03e6961ed30701883024cecf7a862bea5c248b628f08bc1b4bded71663",
        "d53396445f1fe95e7eca78d5028dcf2a93c37900d989b46f9e69589df48bbdaa",
        "0f9d16d50acc3b3ec6cbe994311bc8a19a51c9d01f7a9259225976e47e4e3cdf",
        "c46e06e7de67041694458dc1972a3bd8887abd674dac3d7a9d9db17078b44ff4",
    ]
    original_feeds = (
        Instrument.AUDUSD,
        Instrument.BRENTCMDUSD,
        Instrument.DEUIDXEUR,
        Instrument.EURUSD,
        Instrument.GBPUSD,
        Instrument.USDJPY,
        Instrument.XAGUSD,
        Instrument.XAUUSD,
    )
    assert [relative.as_posix() for relative, _, _ in runner._feeds()] == [
        f"{feed}/{feed}-m1-{side}-is-v1.csv"
        for feed in original_feeds
        for side in ("ask", "bid")
    ]
    path = tmp_path / "v1-swaps.tsv"
    _write_swap_fixture(path, monkeypatch, _pinned_swap_lines())
    specs = load_swap_snapshot(path)
    spec_bytes = "".join(f"{specs[feed]!r}\n" for feed in original_feeds).encode()
    assert sha256(spec_bytes).hexdigest() == (
        "55b69bd40b2f9954b082c510219bad91d6a569102136d80bf8a546f538a4d4d8"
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


@pytest.mark.parametrize("instrument", _FX3)
def test_fx3_csv_accepts_normalized_five_digit_prices(
    tmp_path: Path, instrument: Instrument
) -> None:
    source = source_path(tmp_path, instrument, "bid")
    assert source == (
        tmp_path / "dukascopy" / instrument / f"{instrument}-m1-bid-2005-2025.csv"
    )
    source.parent.mkdir(parents=True)
    source.write_bytes(
        _HEADER + _line(_FIRST_FEED_MS, b"1.234500,1.23451,0.70000,01.23450,1")
    )
    (row,) = read_is(source, instrument)
    assert row.ohlc == OHLC(123450, 123451, 70000, 123450)
    assert Fraction(row.ohlc.close_ticks, 10**instrument.digits) == Fraction("1.23450")


@pytest.mark.parametrize("instrument", _FX3)
def test_fx3_csv_rejects_six_digit_price_with_file_and_row(
    tmp_path: Path, instrument: Instrument
) -> None:
    source = source_path(tmp_path, instrument, "ask")
    source.parent.mkdir(parents=True)
    source.write_bytes(_HEADER + _line(_FIRST_FEED_MS, b"1.234501,1.3,0.7,1.2,1"))
    with pytest.raises(
        ValueError,
        match=rf"{escape(str(source))}: data row 1:.*1\.234501.*on the feed grid",
    ):
        tuple(read_is(source, instrument))


@pytest.mark.parametrize("instrument", _FX3)
def test_fx3_extract_checks_separate_pin_before_parsing(
    tmp_path: Path, instrument: Instrument
) -> None:
    source = source_path(tmp_path, instrument, "bid")
    source.parent.mkdir(parents=True)
    prefix = _HEADER + _line(_FIRST_FEED_MS)
    body = prefix + _line(HOLDOUT_START_MS, b"unparsed")
    source.write_bytes(body)
    manifest = tmp_path / "dukascopy/MANIFEST-fx3.sha256"
    relative = source.relative_to(manifest.parent).as_posix()
    entries = dict.fromkeys(_FX3_MANIFEST_PATHS, sha256(b"").hexdigest())
    assert relative in entries
    entries[relative] = sha256(body).hexdigest().upper()
    manifest.write_bytes(
        "".join(f"{digest}  {name}\r\n" for name, digest in entries.items()).encode(
            "ascii"
        )
    )
    registered_manifest = tmp_path / FX3_SOURCE_MANIFESTS[instrument]
    destination = tmp_path / "extract.csv"
    assert extract_is(source, instrument, registered_manifest, destination) == (
        sha256(prefix).hexdigest()
    )
    assert destination.read_bytes() == prefix

    invalid_body = b"invalid header\nnot-an-M1-row\n"
    source.write_bytes(invalid_body)
    mismatch = tmp_path / "mismatch.csv"
    actual_digest, pinned_digest = (
        sha256(invalid_body).hexdigest(),
        sha256(body).hexdigest().upper(),
    )
    expected = f"{source}: sha256 {actual_digest} != {pinned_digest}"
    with pytest.raises(ValueError, match=escape(expected)):
        extract_is(source, instrument, registered_manifest, mismatch)
    assert not mismatch.exists()


@pytest.mark.parametrize(
    ("instrument", "given", "expected"),
    [
        (Instrument.NZDUSD, "MANIFEST.sha256", "MANIFEST-fx3.sha256"),
        (Instrument.EURUSD, "MANIFEST-fx3.sha256", "MANIFEST.sha256"),
    ],
    ids=["fx3-with-v1", "v1-with-fx3"],
)
def test_extract_rejects_wrong_manifest_basename_before_io(
    tmp_path: Path, instrument: Instrument, given: str, expected: str
) -> None:
    source = source_path(tmp_path, instrument, "bid")
    manifest = tmp_path / "dukascopy" / given
    destination = tmp_path / "extract.csv"
    message = f"{instrument}: got manifest {given}, expected {expected}"
    with pytest.raises(ValueError, match=escape(message)):
        extract_is(source, instrument, manifest, destination)
    assert not destination.exists()


@pytest.mark.parametrize(
    ("problem", "offending_path"),
    [
        pytest.param("missing", _FX3_MANIFEST_PATHS[-1], id="missing"),
        pytest.param("duplicate", _FX3_MANIFEST_PATHS[-1], id="duplicate-same"),
        pytest.param("different", _FX3_MANIFEST_PATHS[-1], id="duplicate-different"),
        pytest.param(
            "extra", "other/nzdusd-m1-bid-2005-2025.csv", id="other-directory"
        ),
        pytest.param("extra", "../dukascopy/" + _FX3_MANIFEST_PATHS[0], id="parent"),
        pytest.param("extra", "/dukascopy/" + _FX3_MANIFEST_PATHS[0], id="absolute"),
        pytest.param("extra", "eurusd/eurusd-m1-bid-2005-2025.csv", id="v1"),
    ],
)
def test_fx3_extract_rejects_invalid_manifest_membership(
    tmp_path: Path, problem: str, offending_path: str
) -> None:
    source = source_path(tmp_path, Instrument.NZDUSD, "bid")
    source.parent.mkdir(parents=True)
    source.write_bytes(b"invalid header and mismatched digest\n")
    manifest = tmp_path / "dukascopy/MANIFEST-fx3.sha256"
    digest = sha256(b"").hexdigest()
    lines = [f"{digest}  {name}\n" for name in _FX3_MANIFEST_PATHS]
    if problem == "missing":
        lines.remove(f"{digest}  {offending_path}\n")
    else:
        extra_digest = (
            sha256(b"different").hexdigest() if problem == "different" else digest
        )
        lines.append(f"{extra_digest}  {offending_path}\n")
    manifest.write_text("".join(lines), encoding="ascii")
    destination = tmp_path / "extract.csv"
    with pytest.raises(
        ValueError, match=rf"{escape(manifest.name)}: .*{escape(offending_path)}"
    ):
        extract_is(source, Instrument.NZDUSD, manifest, destination)
    assert not destination.exists()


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
