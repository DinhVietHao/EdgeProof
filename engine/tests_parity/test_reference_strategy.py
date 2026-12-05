"""Compare order intents and simulator events with the pinned producer traces."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
from engine.sim import OrderIntent, TradeRecord
from engine.sim.simulator import OpenPosition

if TYPE_CHECKING:
    from engine.tests_parity.conftest import (
        REFERENCE_PARAMS,
        SLICE_COUNT,
        Pass,
        References,
        ReplaySlice,
        Row,
    )
    from engine.tests_parity.conftest import candle_datetime as _datetime
else:
    from conftest import REFERENCE_PARAMS, SLICE_COUNT
    from conftest import candle_datetime as _datetime

_TOLERANCE = 1e-9


def _by_bar(rows: list[Row], key: str) -> dict[int, Row]:
    keyed = {}
    for row in rows:
        bar = row[key]
        assert type(bar) is int and bar not in keyed, (
            f"Invalid or duplicate {key}={bar!r}"
        )
        keyed[bar] = row
    return keyed


def _flatten(value: object, path: str = "") -> Row:
    if isinstance(value, dict):
        return {
            name: leaf
            for field, child in value.items()
            for name, leaf in _flatten(
                child, f"{path}.{field}" if path else field
            ).items()
        }
    if isinstance(value, list):
        fields: Row = {f"{path}.count": len(value)}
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

    def compare(self, key: str, reference: Row, python: Row) -> None:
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

    def compare_rows(self, reference: dict[int, Row], python: dict[int, Row]) -> None:
        """Check key membership before comparing each matching pair of rows."""
        for bar in sorted(reference.keys() | python.keys()):
            if bar not in reference:
                self._mismatch(f"signal bar {bar}, field key: unexpected in Python")
            elif bar not in python:
                self._mismatch(f"signal bar {bar}, field key: missing from Python")
            else:
                self.compare(f"signal bar {bar}", reference[bar], python[bar])


def _signal_row(intent: OrderIntent, replay: ReplaySlice, kept: set[int]) -> Row:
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


@pytest.mark.parametrize("number", range(1, SLICE_COUNT + 1))
def test_level_1_signals(
    number: int, references: References, replay_slices: dict[int, ReplaySlice]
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
            REFERENCE_PARAMS.with_trend_risk
            if row.pop("with_master_trend")
            else REFERENCE_PARAMS.against_trend_risk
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


def _trade_row(position: TradeRecord | OpenPosition) -> Row:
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


@pytest.mark.parametrize("number", range(1, SLICE_COUNT + 1))
@pytest.mark.parametrize("mode", ["raw", "filtered"])
def test_level_2_trades(
    number: int,
    mode: Pass,
    references: References,
    replay_slices: dict[int, ReplaySlice],
) -> None:
    """Match fills and ordered exits, including realized exits on open positions."""
    replay = replay_slices[number]
    result = replay.results.raw if mode == "raw" else replay.results.filtered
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
