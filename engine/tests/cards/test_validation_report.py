"""Verify frozen report assembly and serialized evidence from synthetic bars."""

import json
from dataclasses import FrozenInstanceError, asdict, replace
from math import inf, nan, nextafter

import numpy as np
import pytest
from engine.cards import (
    CardBaselineReplicate,
    CardReportInput,
    CardVerdict,
    CardVerdictInput,
    ReportCostPreset,
    ReportProvenance,
    ValidationReport,
    assemble_validation_report,
    batch1,
    card_costs,
    card_sim_config,
    card_verdicts,
    render_validation_json,
    render_validation_markdown,
)
from engine.clock import build_h4

from ._fixtures import BASE, UP_BAR, Bar, candles
from .test_failures import _RUN

REPORT_BARS: tuple[Bar, ...] = (
    *BASE,
    UP_BAR,
    *_RUN,
    (9, 10, 6, 7),
    (10, 20, 9, 12),
    *((12, 14, 11, 12),) * 8,
)
type ReportInputs = dict[str, CardReportInput]
type ReportCase = tuple[ReportInputs, tuple[CardVerdict, ...], ReportProvenance]


@pytest.fixture
def report_case() -> ReportCase:
    """Build report inputs from existing engine APIs using a small series with a gap."""
    data = candles(REPORT_BARS)
    labels = data.ts.copy()
    labels[-1] = np.datetime64("2025-01-06T03:00", "m")
    data = replace(data, ts=labels)
    config = card_sim_config(card_costs(data, build_h4(data).session_dates))
    inputs = batch1._evaluate_family(data, config, 3)
    provenance = batch1._provenance(data, config, "a" * 40, 3)
    verdicts = card_verdicts(
        data,
        provenance.family,
        [
            CardVerdictInput(
                key, item.cost_x1, item.baseline, item.book_claim.status, item.cost_x2
            )
            for key, item in inputs.items()
        ],
    )
    return inputs, verdicts, provenance


def _assert_round_trip(expected: object, actual: object) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        for key, item in expected.items():
            _assert_round_trip(item, actual[key])
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, list)
        for item, decoded in zip(expected, actual, strict=True):
            _assert_round_trip(item, decoded)
    elif isinstance(expected, float):
        if expected == inf:
            assert actual == "+inf"
        else:
            assert type(actual) is float
            assert actual.hex() == expected.hex()
    else:
        assert actual == expected


def _with_scores(
    report: ValidationReport, scores: tuple[float, ...]
) -> ValidationReport:
    card = report.cards[0]
    baseline = replace(
        card.baseline,
        replicates=tuple(CardBaselineReplicate(score, 0, 1, 0) for score in scores),
    )
    return replace(report, cards=(replace(card, baseline=baseline), *report.cards[1:]))


def test_assembly_freezes_evidence_in_declared_family_order(
    report_case: ReportCase,
) -> None:
    """The same results assemble identically regardless of input mapping order."""
    inputs, verdicts, provenance = report_case
    first = assemble_validation_report(inputs, verdicts, provenance)
    second = assemble_validation_report(
        dict(reversed(tuple(inputs.items()))), verdicts, provenance
    )
    assert render_validation_json(first) == render_validation_json(second)
    assert tuple(card.verdict for card in first.cards) == verdicts
    for card in first.cards:
        item = inputs[card.verdict.hypothesis_id]
        assert card.baseline == item.baseline
        assert card.book_claim == item.book_claim
        assert card.counters_x1 == item.cost_x1.counters
        assert card.counters_x2 == item.cost_x2.counters
    with pytest.raises(FrozenInstanceError):
        setattr(first, "cards", ())


def test_canonical_json_round_trips_every_float_and_positive_infinity(
    report_case: ReportCase,
) -> None:
    """Verify exact float representations, key order, UTF-8 and LF."""
    report = assemble_validation_report(*report_case)
    scores = (inf, nextafter(1.0, inf), -0.0, nextafter(0.0, 1.0))
    report = _with_scores(report, scores)
    body = render_validation_json(report)
    decoded = json.loads(body)
    assert body == (
        json.dumps(
            decoded, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
        )
        + "\n"
    ).encode("utf-8")
    assert b"\r" not in body and "×1".encode() in body
    _assert_round_trip(asdict(report), decoded)
    claim = decoded["cards"][2]["book_claim"]
    primary = report.cards[2].book_claim.primary
    _assert_round_trip(asdict(primary.pooled), claim["primary"]["pooled"])
    _assert_round_trip(primary.pooled.share, claim["primary"]["pooled"]["share"])
    assert claim["reversal_split"] is not None
    assert decoded["cards"][0]["baseline"]["replicates"][0]["score"] == "+inf"


@pytest.mark.parametrize("score", [nan, -inf], ids=["nan", "negative-infinity"])
def test_json_rejects_unsupported_nonfinite_values_with_field(
    report_case: ReportCase, score: float
) -> None:
    """Name the nested replicate field when its value cannot be serialized."""
    report = _with_scores(assemble_validation_report(*report_case), (score,))
    with pytest.raises(
        ValueError, match=r"cards\[0\]\.baseline\.replicates\[0\]\.score"
    ):
        render_validation_json(report)


@pytest.mark.parametrize(
    "spread",
    [0.3, (0.3, 0.3), (0.3, 0.4)],
    ids=[
        "scalar",
        "flat-array",
        "varying-array",
    ],
)
def test_report_computes_limits_from_supplied_costs_and_evidence(
    report_case: ReportCase, spread: float | tuple[float, float]
) -> None:
    """Report integer draw/pool sizes and gap years, with a note only for flat costs."""
    inputs, verdicts, provenance = report_case
    data = candles(REPORT_BARS[:2])
    costs = card_costs(data, build_h4(data).session_dates)
    rates = np.array(spread) if isinstance(spread, tuple) else spread
    preset = ReportCostPreset.from_config(card_sim_config(replace(costs, spread=rates)))
    report = assemble_validation_report(
        inputs, verdicts, replace(provenance, cost_x1=preset)
    )
    assert report.provenance.cost_x1.slippage == 0.15
    if spread == (0.3, 0.4):
        assert report.flat_cost_note is None
    else:
        assert report.flat_cost_note == (
            "×1 spread and slippage are constant across all bars "
            "(spread 0.3, slippage 0.15, in price units)."
        )
    for card in json.loads(render_validation_json(report))["cards"]:
        baseline = card["baseline"]
        assert card["gap_years"] == [2025]
        assert any(
            row["year"] == 2025 and row["gap"]
            for row in card["verdict"]["yearly"]["years"]
        )
        for side in ("long", "short"):
            counts = card[f"{side}_controls"]
            assert counts == {
                "draw": baseline[f"n_{side}"],
                "pool": baseline[f"pool_{side}"],
            }
            assert type(counts["draw"]) is type(counts["pool"]) is int


@pytest.mark.parametrize("spread", [0.3, None], ids=["flat-spread", "varying-spread"])
@pytest.mark.parametrize(
    "slippage",
    [
        pytest.param(np.array([0.15, 0.1509090909090909]), id="array"),
        pytest.param(np.array(0.15), id="zero-dimensional-array"),
        pytest.param(
            (np.float64(0.15), np.float64(0.1509090909090909)), id="review-tuple"
        ),
        pytest.param(nan, id="nan"),
        pytest.param(inf, id="pos-inf"),
        pytest.param(-inf, id="neg-inf"),
    ],
)
def test_assembly_rejects_invalid_x1_slippage(
    report_case: ReportCase, slippage: object, spread: float | None
) -> None:
    """Reject invalid provenance even when the report omits the flat-cost note."""
    inputs, verdicts, provenance = report_case
    preset = replace(provenance.cost_x1, spread=spread)
    object.__setattr__(preset, "slippage", slippage)
    provenance = replace(provenance, cost_x1=preset)
    with pytest.raises(
        ValueError, match=r"cost_x1\.slippage must be a finite real scalar"
    ):
        assemble_validation_report(inputs, verdicts, provenance)


def test_markdown_rounds_r_and_p_and_uses_one_sentence_per_verdict(
    report_case: ReportCase,
) -> None:
    """Keep human rounding local to Markdown and name each deciding check."""
    inputs, verdicts, provenance = report_case
    first, second, third, *rest = verdicts
    sample = replace(first.sample, m=1.23456)
    holm = replace(first.holm, adjusted_p=0.012345)
    passing = replace(first, verdict="pass", sample=sample, holm=holm)
    failing = replace(second, verdict="fail", deciding_checks=("V2", "V5"))
    inconclusive = replace(third, verdict="inconclusive", deciding_checks=("V3", "V4"))
    report = assemble_validation_report(
        inputs, (passing, failing, inconclusive, *rest), provenance
    )
    markdown = render_validation_markdown(report).decode()
    pass_line = (
        "Edge beats its own random baseline after Holm correction, "
        "with enough trades and stable years."
    )
    fail_line = "No demonstrated edge: sample rule (V2), book claim (V5)"
    uncertain_line = (
        "Not enough evidence either way: yearly stability (V3), "
        "Holm-corrected baseline (V4)"
    )
    for hypothesis, sentence in zip(
        provenance.family[:3], (pass_line, fail_line, uncertain_line), strict=True
    ):
        assert f"## {hypothesis}\n\n{sentence}\n" in markdown
    assert "mean 1.2346 R" in markdown
    assert "adjusted p 0.0123" in markdown
    decoded = json.loads(render_validation_json(report))["cards"][0]["verdict"]
    assert (
        decoded["sample"]["m"] == 1.23456 and decoded["holm"]["adjusted_p"] == 0.012345
    )
