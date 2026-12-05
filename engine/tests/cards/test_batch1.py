"""Exercise the batch-1 CLI with a registered synthetic CSV."""

import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from unittest.mock import ANY, Mock, call

import numpy as np
import pytest
from engine.cards import (
    Card,
    CardBookClaim,
    batch1,
    card_book_claim,
    render_validation_json,
    render_validation_markdown,
)
from engine.data import Candles, DatasetSpec

from engine import data

from ._fixtures import candles
from .test_validation_report import REPORT_BARS

_DATASET = "XAU_1h_data.csv"
_HEAD = "1" * 40
_FAMILY = ["H-041@R11", "H-042@R11", "H-043@R11", "H-044A@R11", "H-044B@R11"]
_NOTES = [
    "H-043 control anchor was corrected from s − 1 to s − L after an engineering "
    "run at k = 20, seed 2026, had shown p = 0.048 (D-098, D-100).",
    "H1 labels are mapped to ET with a provisional bar-open clock; the feed and "
    "its label convention are unknown (D-083).",
    "M15 checks of H-041–H-044 are not run; only H1 data is available (D-085).",
]


def _git_clean(*args: str) -> str:
    if args == ("status", "--porcelain", "--untracked-files=all"):
        return ""
    assert args == ("rev-parse", "HEAD")
    return _HEAD


def _registered_fixture(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, object]:
    timestamps = [str(ts) for ts in candles(REPORT_BARS).ts]
    lines = ["Date;Open;High;Low;Close;Volume"]
    for timestamp, bar in zip(timestamps, REPORT_BARS, strict=True):
        label = timestamp.replace("-", ".").replace("T", " ")
        lines.append(";".join((label, *map(str, bar), "1")))
    content = ("\n".join(lines) + "\n").encode()
    (path / _DATASET).write_bytes(content)
    digest = sha256(content).hexdigest()
    monkeypatch.setattr(
        data,
        "REGISTERED_DATASETS",
        {
            _DATASET: DatasetSpec(digest, len(timestamps), "tick", None),
        },
    )
    return {
        "sha256": digest,
        "row_count": len(timestamps),
        "first_timestamp": timestamps[0],
        "last_timestamp": timestamps[-1],
    }


def _assert_batch_provenance(
    provenance: dict[str, object], dataset: dict[str, object]
) -> None:
    assert provenance == {
        "batch_id": "batch1",
        "dataset": dataset,
        "runtime": {
            "git_commit": _HEAD,
            "engine_version": version("engine"),
            "python_version": python_version(),
            "numpy_version": np.__version__,
        },
        "family": _FAMILY,
        "m": 5,
        "card_version_tags": ["@R11"] * 5,
        "rules_package": "R12a",
        "root_seed": 2026,
        "k": 3,
        "cost_x1": {
            "spread": 0.30,
            "slippage": 0.15,
            "commission_per_lot": 0.0,
            "contract_size": 100.0,
            "swap_short_per_lot": 0.0,
            "annual_long_swap_rate": 0.075,
            "swap_days_per_year": 365,
            "wednesday_swap_multiplier": 3,
        },
        "cost_x2_factor": 2.0,
        "superseded_versions": [],
        "declared_notes": _NOTES,
    }


def test_batch1_runs_registered_fixture_twice_with_identical_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the loader, all five cards, verdicts, renderers and file outputs."""
    dataset = _registered_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(batch1, "_git", _git_clean)
    book_calls: list[tuple[Card, int]] = []

    def record_book_seed(
        card: Card, candles: Candles, *, root_seed: int
    ) -> CardBookClaim:
        book_calls.append((card, root_seed))
        return card_book_claim(card, candles, root_seed=root_seed)

    monkeypatch.setattr(batch1, "card_book_claim", record_book_seed)
    first, second = tmp_path / "first", tmp_path / "second"
    for output in (first, second):
        batch1.main(["--data-dir", str(tmp_path), "--out-dir", str(output), "--k", "3"])
        assert sorted(path.name for path in output.iterdir()) == [
            "batch1-report.json",
            "batch1-report.md",
            "batch1-runlog.json",
        ]
        runlog = json.loads((output / "batch1-runlog.json").read_bytes())
        assert runlog.keys() == {"elapsed_seconds"} and runlog["elapsed_seconds"] >= 0
    assert (
        book_calls == [(hypothesis.split("@")[0], 2026) for hypothesis in _FAMILY] * 2
    )

    canonical, markdown = "batch1-report.json", "batch1-report.md"
    for name in (canonical, markdown):
        body = (first / name).read_bytes()
        assert body == (second / name).read_bytes()
        assert (
            b"elapsed_seconds" not in body
            and b"\r" not in body
            and body.endswith(b"\n")
        )
    report = json.loads((first / canonical).read_bytes())
    _assert_batch_provenance(report["provenance"], dataset)
    cards = report["cards"]
    assert [card["verdict"]["hypothesis_id"] for card in cards] == _FAMILY
    assert all(
        card["baseline"]["root_seed"] == 2026 and card["baseline"]["k"] == 3
        for card in cards
    )
    trend = cards[2]
    assert len(trend["baseline"]["replicates"]) == 3
    assert trend["verdict"]["sample"]["m"] != trend["verdict"]["cost_stress"]["m"]
    rendered = (first / markdown).read_text(encoding="utf-8")
    assert all(f"- {note}\n" in rendered for note in _NOTES)
    assert "Family (M = 5)" in rendered and "**Superseded versions** none" in rendered


def test_batch1_refuses_dirty_worktree_before_reading_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Use porcelain status and exit before any filesystem output."""

    def dirty(*args: str) -> str:
        assert args == ("status", "--porcelain", "--untracked-files=all")
        return "?? untracked.py"

    monkeypatch.setattr(batch1, "_git", dirty)
    out = tmp_path / "reports"
    with pytest.raises(SystemExit) as error:
        batch1.main(["--data-dir", str(tmp_path / "missing"), "--out-dir", str(out)])
    assert error.value.code == 2
    assert "requires a clean Git worktree" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    ("recheck_status", "recheck_head", "message"),
    [
        ("?? inserted.py", None, "batch1 requires a clean Git worktree"),
        ("", "2" * 40, "Git HEAD changed during batch1"),
    ],
    ids=["dirty-after-render", "head-changed"],
)
def test_batch1_aborts_before_writing_if_git_changes_during_render(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recheck_status: str,
    recheck_head: str | None,
    message: str,
) -> None:
    """Reject late Git changes after both renderers finish and before output."""
    _registered_fixture(tmp_path, monkeypatch)
    responses = ["", _HEAD, recheck_status]
    if recheck_head is not None:
        responses.append(recheck_head)
    calls = Mock()
    calls.attach_mock(Mock(side_effect=responses), "git")
    calls.attach_mock(Mock(wraps=render_validation_json), "render_json")
    calls.attach_mock(Mock(wraps=render_validation_markdown), "render_markdown")
    monkeypatch.setattr(batch1, "_git", calls.git)
    monkeypatch.setattr(batch1, "render_validation_json", calls.render_json)
    monkeypatch.setattr(batch1, "render_validation_markdown", calls.render_markdown)

    output_parent = tmp_path / "output"
    output_parent.mkdir()
    out = output_parent / "batch1"
    with pytest.raises(ValueError, match=message):
        batch1._run_batch(tmp_path, out, k=3)

    status = call.git("status", "--porcelain", "--untracked-files=all")
    head = call.git("rev-parse", "HEAD")
    expected = [status, head, call.render_json(ANY), call.render_markdown(ANY), status]
    if recheck_head is not None:
        expected.append(head)
    assert calls.mock_calls == expected
    assert not out.exists()
    assert list(output_parent.iterdir()) == []


def test_batch1_defaults_to_two_thousand_replicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the CLI default reaches the runner."""
    calls: list[tuple[Path, Path, int]] = []

    def record_run(data_dir: Path, out_dir: Path, k: int) -> None:
        calls.append((data_dir, out_dir, k))

    monkeypatch.setattr(batch1, "_run_batch", record_run)
    batch1.main(["--data-dir", str(tmp_path), "--out-dir", str(tmp_path)])
    assert calls == [(tmp_path, tmp_path, 2_000)]
