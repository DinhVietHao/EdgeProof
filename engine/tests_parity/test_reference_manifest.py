"""Verify the pinned trading-copilot artifacts and ENGINE-SPEC §4 values."""

import hashlib
import json
import os
from pathlib import Path
from typing import Literal, TypedDict

import pytest

_MANIFEST = Path(__file__).with_name("reference") / "manifest.json"
_PREFIX = "trading-copilot-ee60ee3"
_SUMMARY = f"{_PREFIX}-summary.json"
_FILES = (f"{_PREFIX}-signals.jsonl", f"{_PREFIX}-trades.jsonl", _SUMMARY)


class _PassMetrics(TypedDict):
    pf: float | Literal["Infinity"]
    trades: int


class _Slice(TypedDict):
    raw: _PassMetrics
    filtered: _PassMetrics


class _Summary(TypedDict):
    producer_commit: str
    data_sha256: str
    slices: list[_Slice]
    raw_mean_pf: float
    filtered_mean_pf: float
    raw_worst_max_dd: float
    filtered_worst_max_dd: float


class _Manifest(TypedDict):
    producer_commit: str
    data_sha256: str
    files: dict[str, str]


@pytest.fixture
def reference_dir() -> Path:
    """Return the artifact directory or fail setup with regeneration instructions."""
    data_dir = os.environ.get("EDGEPROOF_DATA_DIR")
    if not data_dir:
        pytest.fail("Set EDGEPROOF_DATA_DIR and run make parity-reference")
    directory = Path(data_dir) / "parity"
    for name in _FILES:
        path = directory / name
        if not path.is_file():
            pytest.fail(f"Missing reference file {path}. Run make parity-reference")
    return directory


def test_reference_manifest(reference_dir: Path) -> None:
    """Check all three hashes and the 44 published reference values."""
    manifest: _Manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    assert set(manifest["files"]) == set(_FILES)
    for name in _FILES:
        with (reference_dir / name).open("rb") as artifact:
            digest = hashlib.file_digest(artifact, "sha256").hexdigest()
        assert digest == manifest["files"][name], name

    summary_path = reference_dir / _SUMMARY
    summary: _Summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["producer_commit"] == manifest["producer_commit"]
    assert summary["data_sha256"] == manifest["data_sha256"]
    raw = [row["raw"] for row in summary["slices"]]
    filtered = [row["filtered"] for row in summary["slices"]]
    assert " ".join(f"{float(row['pf']):.2f}" for row in raw) == (
        "0.90 1.11 1.36 0.97 1.00 1.06 0.99 0.82 1.01 1.69"
    )
    assert " ".join(f"{float(row['pf']):.2f}" for row in filtered) == (
        "1.43 1.37 1.09 1.26 1.64 1.25 1.32 1.09 0.72 2.21"
    )
    raw_trades = [219, 264, 222, 200, 197, 203, 164, 224, 198, 143]
    filtered_trades = [61, 61, 77, 51, 41, 50, 45, 60, 50, 47]
    assert [row["trades"] for row in raw] == raw_trades
    assert [row["trades"] for row in filtered] == filtered_trades
    assert f"{summary['raw_mean_pf']:.2f}" == "1.09"
    assert f"{summary['filtered_mean_pf']:.2f}" == "1.34"
    assert f"{summary['raw_worst_max_dd']:.1f}" == "42.5"
    assert f"{summary['filtered_worst_max_dd']:.1f}" == "21.3"
