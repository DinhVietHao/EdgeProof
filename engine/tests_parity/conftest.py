"""Load pinned artifacts and share one reference replay across parity modules."""

import json
import os
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import pytest
from engine.data import Candles, load_registered
from engine.passes import ReferenceSliceResult, run_reference_passes
from engine.sim import OrderIntent, SimConfig
from engine.slicing import candle_window
from engine.strategy import ReferenceParams
from engine.strategy.reference import Bias

type Row = dict[str, object]
type Pass = Literal["raw", "filtered"]

SLICE_COUNT = 10
REFERENCE_PARAMS = ReferenceParams.parity()
SIM_CONFIG = SimConfig.parity()
_MIN_SLICE_ROWS = 250
_PREFIX = "trading-copilot-ee60ee3"
_MANIFEST = Path(__file__).with_name("reference") / "manifest.json"


class PassSummary(TypedDict):
    pf: float | Literal["Infinity"]
    trades: int
    max_dd: float
    stopped_at_bar: int | None
    final_balance: float


class SliceSummary(TypedDict):
    slice: int
    start: int
    end: int
    start_datetime: str
    end_datetime: str
    signals_before: int
    signals_after: int
    raw: PassSummary
    filtered: PassSummary


class Summary(TypedDict):
    data_sha256: str
    producer_commit: str
    slices: list[SliceSummary]
    raw_mean_pf: float | Literal["Infinity"]
    filtered_mean_pf: float | Literal["Infinity"]
    raw_worst_max_dd: float
    filtered_worst_max_dd: float


@dataclass(frozen=True)
class References:
    candles: Candles
    signals: list[Row]
    trades: list[Row]
    report: Summary

    @property
    def summary(self) -> list[SliceSummary]:
        return self.report["slices"]


@dataclass(frozen=True)
class ReplaySlice:
    candles: Candles
    htf: tuple[tuple[Bias, Bias], ...]
    raw: list[OrderIntent]
    filtered: list[OrderIntent]
    results: ReferenceSliceResult


def _read_rows(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def candle_datetime(candles: Candles, bar: int) -> str:
    """Format a minute timestamp like the producer trace."""
    return str(np.datetime_as_string(candles.ts[bar], unit="m")).replace("T", " ")


@pytest.fixture(scope="session")
def _references() -> References:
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
    summary: Summary = json.loads(
        (directory / f"{_PREFIX}-summary.json").read_text(encoding="utf-8")
    )
    assert candles.source_sha256 == summary["data_sha256"] == manifest["data_sha256"]
    assert summary["producer_commit"] == manifest["producer_commit"]
    assert len(summary["slices"]) == SLICE_COUNT
    return References(
        candles,
        _read_rows(directory / f"{_PREFIX}-signals.jsonl"),
        _read_rows(directory / f"{_PREFIX}-trades.jsonl"),
        summary,
    )


@pytest.fixture(scope="module")
def references(_references: References) -> References:
    """Provide the same pinned reference artifacts to each test module."""
    return _references


@pytest.fixture(scope="session")
def _reference_passes(_references: References) -> tuple[ReferenceSliceResult, ...]:
    """Execute the raw and filtered simulations once for the parity session."""
    return run_reference_passes(
        _references.candles, REFERENCE_PARAMS, SIM_CONFIG, SLICE_COUNT, _MIN_SLICE_ROWS
    )


@pytest.fixture(scope="module")
def replay_slices(
    references: References, _reference_passes: tuple[ReferenceSliceResult, ...]
) -> dict[int, ReplaySlice]:
    """Expose slice-local signals and the shared simulation results by slice number."""
    full = references.candles
    replay = {}
    for result in _reference_passes:
        bounds = result.bounds
        number, start, end = bounds.number, bounds.start, bounds.end
        expected = references.summary[number - 1]
        assert (expected["slice"], expected["start"], expected["end"]) == (
            number,
            start,
            end,
        )
        assert expected["start_datetime"] == candle_datetime(full, start)
        assert expected["end_datetime"] == candle_datetime(full, end - 1)
        replay[number] = ReplaySlice(
            candle_window(full, bounds),
            result.htf,
            list(result.raw_intents),
            list(result.filtered_intents),
            result,
        )
    return replay
