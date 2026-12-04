"""Compare order intents and simulator events with the pinned producer traces."""

import json
import os
from dataclasses import dataclass, replace
from hashlib import file_digest
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import pytest
from engine.data import Candles, load_registered
from engine.indicators import FloatArray, atr
from engine.sim import OrderIntent, SimConfig, TradeRecord, run
from engine.sim.simulator import OpenPosition
from engine.strategy import ReferenceParams, htf_bias, reference_intents
from engine.strategy.reference import Bias

type _Row = dict[str, object]
type _Pass = Literal["raw", "filtered"]

_SLICE_COUNT = 10
_TOLERANCE = 1e-9
_PREFIX = "trading-copilot-ee60ee3"
_MANIFEST = Path(__file__).with_name("reference") / "manifest.json"
_PARAMS = ReferenceParams.parity()


class _PassSummary(TypedDict):
    trades: int
    stopped_at_bar: int | None
    final_balance: float


class _SliceSummary(TypedDict):
    slice: int
    start: int
    end: int
    start_datetime: str
    end_datetime: str
    signals_before: int
    signals_after: int
    raw: _PassSummary
    filtered: _PassSummary


@dataclass(frozen=True)
class _References:
    candles: Candles
    signals: list[_Row]
    trades: list[_Row]
    summary: list[_SliceSummary]


@dataclass(frozen=True)
class _ReplaySlice:
    candles: Candles
    atr: FloatArray
    htf: tuple[tuple[Bias, Bias], ...]
    raw: list[OrderIntent]
    filtered: list[OrderIntent]


@pytest.fixture(scope="module")
def references() -> _References:
    """Check artifact hashes before parsing the reference traces."""
    data_dir = os.environ.get("EDGEPROOF_DATA_DIR")
    assert data_dir, "Set EDGEPROOF_DATA_DIR to the pinned parity data directory"
    directory = Path(data_dir) / "parity"
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    for name in (
        f"{_PREFIX}-signals.jsonl",
        f"{_PREFIX}-trades.jsonl",
        f"{_PREFIX}-summary.json",
    ):
        artifact = directory / name
        assert artifact.is_file(), f"Missing pinned reference artifact {artifact}"
        with artifact.open("rb") as stream:
            assert (
                file_digest(stream, "sha256").hexdigest() == manifest["files"][name]
            ), name
    candles = load_registered("XAU_1h_data.csv", data_dir)
    summary = json.loads(
        (directory / f"{_PREFIX}-summary.json").read_text(encoding="utf-8")
    )
    assert candles.source_sha256 == summary["data_sha256"] == manifest["data_sha256"]
    assert summary["producer_commit"] == manifest["producer_commit"]
    assert len(summary["slices"]) == _SLICE_COUNT
    return _References(
        candles,
        _read_rows(directory / f"{_PREFIX}-signals.jsonl"),
        _read_rows(directory / f"{_PREFIX}-trades.jsonl"),
        summary["slices"],
    )


def _read_rows(path: Path) -> list[_Row]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _datetime(candles: Candles, bar: int) -> str:
    return str(np.datetime_as_string(candles.ts[bar], unit="m")).replace("T", " ")


@pytest.fixture(scope="module")
def replay_slices(references: _References) -> dict[int, _ReplaySlice]:
    """Anchor HTF globally and reuse each slice's ATR for signals and execution."""
    full = references.candles
    params = _PARAMS
    full_htf = htf_bias(full, params)
    size = len(full.ts) // _SLICE_COUNT
    replay = {}
    for number in range(1, _SLICE_COUNT + 1):
        start = (number - 1) * size
        end = len(full.ts) if number == _SLICE_COUNT else number * size
        expected = references.summary[number - 1]
        assert (expected["slice"], expected["start"], expected["end"]) == (
            number,
            start,
            end,
        )
        assert expected["start_datetime"] == _datetime(full, start)
        assert expected["end_datetime"] == _datetime(full, end - 1)
        window = slice(start, end)
        candles = replace(
            full,
            ts=full.ts[window],
            open=full.open[window],
            high=full.high[window],
            low=full.low[window],
            close=full.close[window],
            volume=full.volume[window],
        )
        volatility = atr(
            candles.high,
            candles.low,
            candles.close,
            params.atr_period,
            seed=params.atr_seed,
        )
        htf = full_htf[window]
        replay[number] = _ReplaySlice(
            candles,
            volatility,
            htf,
            reference_intents(candles, volatility, params),
            reference_intents(candles, volatility, params, htf),
        )
    return replay


def _by_bar(rows: list[_Row], key: str) -> dict[int, _Row]:
    keyed = {}
    for row in rows:
        bar = row[key]
        assert type(bar) is int and bar not in keyed, (
            f"Invalid or duplicate {key}={bar!r}"
        )
        keyed[bar] = row
    return keyed


def _flatten(value: object, path: str = "") -> _Row:
    if isinstance(value, dict):
        return {
            name: leaf
            for field, child in value.items()
            for name, leaf in _flatten(
                child, f"{path}.{field}" if path else field
            ).items()
        }
    if isinstance(value, list):
        fields: _Row = {f"{path}.count": len(value)}
        for index, child in enumerate(value):
            fields.update(_flatten(child, f"{path}[{index}]"))
        return fields
    return {path: value}


@dataclass
class _Comparison:
    mismatch_count: int = 0
    max_diff: float = 0.0
    first: str | None = None

    def _mismatch(self, message: str) -> None:
        self.mismatch_count += 1
        if self.first is None:
            self.first = message

    def compare(self, key: str, reference: _Row, python: _Row) -> None:
        """Count mismatching keys and preserve the first field and worst float diff."""
        expected, actual = _flatten(reference), _flatten(python)
        absent = sorted(expected.keys() ^ actual.keys())
        first = f"{key}, field {absent[0]} is missing from one row" if absent else None
        for field in sorted(expected.keys() & actual.keys()):
            a, b = expected[field], actual[field]
            if (
                isinstance(b, float)
                and isinstance(a, (int, float))
                and not isinstance(a, bool)
            ):
                diff = abs(a - b) / max(1.0, abs(a), abs(b))
                self.max_diff = max(self.max_diff, diff)
                matches = diff <= _TOLERANCE
            else:
                matches = type(a) is type(b) and a == b
            if not matches and first is None:
                first = f"{key}, field {field}: reference={a!r}, Python={b!r}"
        if first is not None:
            self._mismatch(first)

    def compare_rows(self, reference: dict[int, _Row], python: dict[int, _Row]) -> None:
        """Check key membership before comparing each matching pair of rows."""
        for bar in sorted(reference.keys() | python.keys()):
            if bar not in reference:
                self._mismatch(f"signal bar {bar}, field key: unexpected in Python")
            elif bar not in python:
                self._mismatch(f"signal bar {bar}, field key: missing from Python")
            else:
                self.compare(f"signal bar {bar}", reference[bar], python[bar])


def _signal_row(intent: OrderIntent, replay: _ReplaySlice, kept: set[int]) -> _Row:
    bar = intent.bar
    h4, d1 = replay.htf[bar]
    return {
        "bar": bar,
        "datetime": _datetime(replay.candles, bar),
        "direction": intent.direction,
        "strategy": intent.kind,
        "entry_price": float(replay.candles.close[bar])
        if intent.limit_price is None
        else intent.limit_price,
        "stop_loss": intent.stop_loss,
        "tp1": intent.tp1,
        "tp2": intent.tp2,
        "risk_fraction": intent.risk_fraction,
        "h4_bias": h4,
        "d1_bias": d1,
        "kept_by_htf": bar in kept,
    }


@pytest.mark.parametrize("number", range(1, _SLICE_COUNT + 1))
def test_level_1_signals(
    number: int, references: _References, replay_slices: dict[int, _ReplaySlice]
) -> None:
    """Match each signal's executable geometry, trend risk and HTF decision."""
    replay = replay_slices[number]
    ref_rows = []
    for source in references.signals:
        if source["slice"] != number:
            continue
        row = source.copy()
        del row["slice"]
        row["risk_fraction"] = (
            _PARAMS.with_trend_risk
            if row.pop("with_master_trend")
            else _PARAMS.against_trend_risk
        )
        if row["strategy"] in ("limit_pullback", "limit_retracement"):
            row["strategy"] = "limit"
        ref_rows.append(row)
    kept = {intent.bar for intent in replay.filtered}
    assert replay.filtered == [intent for intent in replay.raw if intent.bar in kept]
    py_rows = [_signal_row(intent, replay, kept) for intent in replay.raw]
    comparison = _Comparison()
    comparison.compare_rows(_by_bar(ref_rows, "bar"), _by_bar(py_rows, "bar"))
    mismatched_keys = comparison.mismatch_count
    summary = references.summary[number - 1]
    comparison.compare(
        "summary",
        {
            "signals_before": summary["signals_before"],
            "signals_after": summary["signals_after"],
        },
        {"signals_before": len(py_rows), "signals_after": len(replay.filtered)},
    )
    print(
        f"SIGNALS | {number} | {len(ref_rows)} | {len(py_rows)} | "
        f"{mismatched_keys} | {comparison.max_diff:.3g}"
    )
    assert comparison.first is None, f"slice {number}: {comparison.first}"


def _trade_row(position: TradeRecord | OpenPosition) -> _Row:
    intent = position.intent
    if isinstance(position, TradeRecord):
        status = "closed"
        stop = position.initial_stop
        net_pnl = position.net_pnl
    else:
        status = "open_at_end"
        stop = intent.stop_loss
        net_pnl = sum(fill.net_pnl for fill in position.exits) + position.swap_total
    return {
        "signal_bar": intent.bar,
        "direction": intent.direction,
        "kind": intent.kind,
        "entry_price": position.entry_price,
        "fill_bar": position.fill_bar,
        "initial_lot": position.initial_lot,
        "stop_loss": stop,
        "tp1": intent.tp1,
        "tp2": intent.tp2,
        "exits": [
            {
                "bar": fill.bar,
                "reason": fill.reason,
                "price": fill.price,
                "lot": fill.lot,
                "fee": fill.cost,
                "net_pnl": fill.net_pnl,
            }
            for fill in position.exits
        ],
        "net_pnl": net_pnl,
        "status": status,
    }


@pytest.mark.parametrize("number", range(1, _SLICE_COUNT + 1))
@pytest.mark.parametrize("mode", ["raw", "filtered"])
def test_level_2_trades(
    number: int,
    mode: _Pass,
    references: _References,
    replay_slices: dict[int, _ReplaySlice],
) -> None:
    """Match fills and ordered exits, including realized exits on open positions."""
    replay = replay_slices[number]
    intents = replay.raw if mode == "raw" else replay.filtered
    result = run(replay.candles, intents, replay.atr, SimConfig.parity())
    ref_rows = [
        {field: value for field, value in row.items() if field not in ("slice", "pass")}
        for row in references.trades
        if row["slice"] == number and row["pass"] == mode
    ]
    py_rows = [_trade_row(trade) for trade in result.trades]
    py_rows.extend(_trade_row(position) for position in result.open_at_end)
    comparison = _Comparison()
    comparison.compare_rows(
        _by_bar(ref_rows, "signal_bar"), _by_bar(py_rows, "signal_bar")
    )
    summary = references.summary[number - 1]
    expected = summary["raw"] if mode == "raw" else summary["filtered"]
    comparison.compare(
        "summary",
        {
            "trades": expected["trades"],
            "stopped_at_bar": expected["stopped_at_bar"],
            "final_balance": expected["final_balance"],
        },
        {
            "trades": len(result.trades),
            "stopped_at_bar": result.stopped_at_bar,
            "final_balance": result.final_balance,
        },
    )
    print(
        f"TRADES | {number} | {mode} | {len(ref_rows)} | {len(py_rows)} | "
        f"{len(result.trades)} | {len(result.open_at_end)} | {result.stopped_at_bar} | "
        f"{expected['final_balance']:.15g} | {result.final_balance:.15g} | "
        f"{comparison.max_diff:.3g} | {comparison.mismatch_count}"
    )
    assert comparison.first is None, f"slice {number} {mode}: {comparison.first}"
