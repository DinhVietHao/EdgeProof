"""Run the declared batch-1 validation on the registered H1 dataset."""

import argparse
import json
import subprocess
from collections.abc import Sequence
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from time import perf_counter

import numpy as np

from engine.cards import (
    Card,
    CardReportInput,
    CardVerdictInput,
    ReportCostPreset,
    ReportDataset,
    ReportProvenance,
    ReportRuntime,
    ValidationReport,
    assemble_validation_report,
    batch1_signals,
    card_baseline,
    card_book_claim,
    card_costs,
    card_sim_config,
    card_verdicts,
    render_validation_json,
    render_validation_markdown,
    run_card,
)
from engine.clock import build_h4
from engine.cost_stress import stressed_costs
from engine.data import Candles, load_registered
from engine.indicators import atr
from engine.sim import SimConfig

_DATASET = "XAU_1h_data.csv"
_BATCH_ID = "batch1"
_CARDS: tuple[Card, ...] = ("H-041", "H-042", "H-043", "H-044A", "H-044B")
_FAMILY = tuple(f"{card}@R11" for card in _CARDS)
_RULES_PACKAGE = "R12a"
_ROOT_SEED = 2026
_DEFAULT_K = 2_000
_STRESS_FACTOR = 2.0
_DECLARED_NOTES = (
    "H-043 control anchor was corrected from s − 1 to s − L after an engineering "
    "run at k = 20, seed 2026, had shown p = 0.048 (D-098, D-100).",
    "H1 labels are mapped to ET with a provisional bar-open clock; the feed and "
    "its label convention are unknown (D-083).",
    "M15 checks of H-041–H-044 are not run; only H1 data is available (D-085).",
)


def _git(*args: str) -> str:
    return subprocess.run(
        [
            "git",
            "--no-optional-locks",
            "-C",
            str(Path(__file__).resolve().parent),
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _clean_head() -> str:
    if status := _git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError(
            f"batch1 requires a clean Git worktree. Dirty entries:\n{status}"
        )
    return _git("rev-parse", "HEAD")


def _provenance(
    candles: Candles, config: SimConfig, git_commit: str, k: int
) -> ReportProvenance:
    return ReportProvenance(
        batch_id=_BATCH_ID,
        dataset=ReportDataset(
            candles.source_sha256,
            len(candles.ts),
            str(candles.ts[0]),
            str(candles.ts[-1]),
        ),
        runtime=ReportRuntime(
            git_commit, version("engine"), python_version(), np.__version__
        ),
        family=_FAMILY,
        rules_package=_RULES_PACKAGE,
        root_seed=_ROOT_SEED,
        k=k,
        cost_x1=ReportCostPreset.from_config(config),
        cost_x2_factor=_STRESS_FACTOR,
        superseded_versions=(),
        declared_notes=_DECLARED_NOTES,
    )


def _evaluate_family(
    candles: Candles, config: SimConfig, k: int
) -> dict[str, CardReportInput]:
    signals = batch1_signals(candles)
    volatility = atr(candles.high, candles.low, candles.close)
    stress = replace(config, costs=stressed_costs(config.costs))
    return {
        hypothesis: CardReportInput(
            run_card(card, candles, signals, volatility, config),
            run_card(card, candles, signals, volatility, stress),
            card_baseline(card, candles, root_seed=_ROOT_SEED, k=k),
            card_book_claim(card, candles, root_seed=_ROOT_SEED),
        )
        for card, hypothesis in zip(_CARDS, _FAMILY, strict=True)
    }


def _build_report(candles: Candles, git_commit: str, k: int) -> ValidationReport:
    config = card_sim_config(card_costs(candles, build_h4(candles).session_dates))
    results = _evaluate_family(candles, config, k)
    inputs = [
        CardVerdictInput(
            hypothesis,
            item.cost_x1,
            item.baseline,
            item.book_claim.status,
            item.cost_x2,
        )
        for hypothesis, item in results.items()
    ]
    verdicts = card_verdicts(candles, _FAMILY, inputs)
    return assemble_validation_report(
        results, verdicts, _provenance(candles, config, git_commit, k)
    )


def _run_batch(data_dir: Path, out_dir: Path, k: int) -> None:
    git_commit = _clean_head()
    start = perf_counter()
    report = _build_report(load_registered(_DATASET, data_dir), git_commit, k)
    canonical_json = render_validation_json(report)
    markdown = render_validation_markdown(report)
    if _clean_head() != git_commit:
        raise ValueError("Git HEAD changed during batch1")
    runlog = json.dumps({"elapsed_seconds": perf_counter() - start}, allow_nan=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{_BATCH_ID}-report.json").write_bytes(canonical_json)
    (out_dir / f"{_BATCH_ID}-report.md").write_bytes(markdown)
    (out_dir / f"{_BATCH_ID}-runlog.json").write_bytes((runlog + "\n").encode("utf-8"))


def main(argv: Sequence[str] | None = None) -> None:
    """Parse directories and positive k, then write the batch report and run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=_DEFAULT_K)
    args = parser.parse_args(argv)
    if args.k <= 0:
        parser.error(f"--k must be positive, got {args.k}")
    try:
        _run_batch(args.data_dir, args.out_dir, args.k)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
