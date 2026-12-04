"""Match the 44 published §4 values and the unrounded producer summary."""

from dataclasses import dataclass
from math import inf, isfinite
from typing import TYPE_CHECKING, Literal

import pytest
from engine.metrics import MetricsConfig, PassMetrics, mean_pf, worst_max_dd

if TYPE_CHECKING:
    from engine.tests_parity.conftest import Pass, References, ReplaySlice

_PF_TOLERANCE = 0.01
_DRAWDOWN_TOLERANCE = 0.05
_SUMMARY_TOLERANCE = 1e-9


@dataclass(frozen=True)
class _Published:
    pfs: tuple[float, ...]
    trades: tuple[int, ...]
    mean_pf: float
    worst_max_dd: float


_SECTION_4 = {
    "raw": _Published(
        (0.90, 1.11, 1.36, 0.97, 1.00, 1.06, 0.99, 0.82, 1.01, 1.69),
        (219, 264, 222, 200, 197, 203, 164, 224, 198, 143),
        1.09,
        42.5,
    ),
    "filtered": _Published(
        (1.43, 1.37, 1.09, 1.26, 1.64, 1.25, 1.32, 1.09, 0.72, 2.21),
        (61, 61, 77, 51, 41, 50, 45, 60, 50, 47),
        1.34,
        21.3,
    ),
}


def _relative_diff(actual: float, expected: float) -> float:
    if actual == expected:
        return 0.0
    if expected == 0 or not (isfinite(actual) and isfinite(expected)):
        return inf
    return abs(actual - expected) / abs(expected)


def _check_summary(
    label: str, actual: float, reference: float | Literal["Infinity"]
) -> float:
    expected = float(reference)
    diff = _relative_diff(actual, expected)
    assert diff <= _SUMMARY_TOLERANCE, (
        f"{label}: Python={actual!r}, producer={expected!r}, relative diff={diff:.17g}"
    )
    return diff


def _check_slice(
    mode: Pass,
    metrics: PassMetrics,
    summary: References,
    number: int,
) -> tuple[float, float, float]:
    published = _SECTION_4[mode]
    expected_pf = published.pfs[number - 1]
    expected_trades = published.trades[number - 1]
    label = f"{mode} slice {number}"
    print(
        f"SECTION 4 | {mode} | {number} | {metrics.pf:.2f} | {expected_pf:.2f} | "
        f"{metrics.trades} | {expected_trades}"
    )
    assert abs(metrics.pf - expected_pf) <= _PF_TOLERANCE, (
        f"{label}: Python PF={metrics.pf!r}, §4 PF={expected_pf}"
    )
    expected = summary.summary[number - 1][mode]
    assert metrics.trades == expected_trades == expected["trades"], (
        f"{label}: Python trades={metrics.trades}, §4 trades={expected_trades}, "
        f"producer trades={expected['trades']}"
    )
    assert metrics.stopped_at_bar == expected["stopped_at_bar"], (
        f"{label}: Python stop bar={metrics.stopped_at_bar}, "
        f"producer stop bar={expected['stopped_at_bar']}"
    )
    return (
        _check_summary(f"{label} PF", metrics.pf, expected["pf"]),
        _check_summary(f"{label} maxDD", metrics.max_dd, expected["max_dd"]),
        _check_summary(
            f"{label} final balance", metrics.final_balance, expected["final_balance"]
        ),
    )


@pytest.mark.parametrize("mode", ["raw", "filtered"])
def test_section_4_golden(
    mode: Pass, references: References, replay_slices: dict[int, ReplaySlice]
) -> None:
    """Match published and producer metrics for every slice and for the full run."""
    config = MetricsConfig.parity()
    metrics_by_slice = []
    diffs = []
    for number, replay in replay_slices.items():
        sim = replay.results.raw if mode == "raw" else replay.results.filtered
        metrics = PassMetrics.from_result(sim, config)
        metrics_by_slice.append(metrics)
        diffs.append(_check_slice(mode, metrics, references, number))

    mean = mean_pf(
        [metrics.pf for metrics in metrics_by_slice], config.infinite_pf_as_zero
    )
    worst = worst_max_dd(metrics.max_dd for metrics in metrics_by_slice)
    published = _SECTION_4[mode]
    print(f"SECTION 4 MEAN PF | {mode} | {mean:.2f} | {published.mean_pf:.2f}")
    print(
        f"SECTION 4 WORST MAXDD | {mode} | {worst:.1f} | {published.worst_max_dd:.1f}"
    )
    assert abs(mean - published.mean_pf) <= _PF_TOLERANCE, (
        f"{mode}: Python mean PF={mean!r}, §4 mean PF={published.mean_pf}"
    )
    assert abs(worst - published.worst_max_dd) <= _DRAWDOWN_TOLERANCE, (
        f"{mode}: Python worst maxDD={worst!r}, §4 worst maxDD={published.worst_max_dd}"
    )
    mean_key: Literal["raw_mean_pf", "filtered_mean_pf"] = (
        "raw_mean_pf" if mode == "raw" else "filtered_mean_pf"
    )
    worst_key: Literal["raw_worst_max_dd", "filtered_worst_max_dd"] = (
        "raw_worst_max_dd" if mode == "raw" else "filtered_worst_max_dd"
    )
    mean_diff = _check_summary(mean_key, mean, references.report[mean_key])
    worst_diff = _check_summary(worst_key, worst, references.report[worst_key])
    pf_diff, dd_diff, balance_diff = map(max, zip(*diffs, strict=True))
    print(
        f"SUMMARY MAX RELATIVE DIFF | {mode} | PF={pf_diff:.17g} | "
        f"maxDD={dd_diff:.17g} | final balance={balance_diff:.17g} | "
        f"mean PF={mean_diff:.17g} | worst maxDD={worst_diff:.17g}"
    )
