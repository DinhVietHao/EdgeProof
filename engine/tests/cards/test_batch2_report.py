"""Verify @R12 verdict labels and evidence in both serialization formats."""

import json
from dataclasses import replace
from typing import Literal

import pytest
from engine.cards import (
    Batch2BookClaimPart,
    Batch2TwinPEvidence,
    batch2_verdicts,
    render_batch2_json,
    render_batch2_markdown,
)

from ._batch2_fixtures import (
    H059,
    SUBJECT,
    annual_candles,
    evaluate,
    family_with,
    passing_trades,
    raw_candles,
    supplied,
    trade,
    yearly_trades,
)

_LABEL = b"inconclusive \xe2\x80\x94 insufficient data"
_REASON = b'"reason": "insufficient_data"'


@pytest.mark.parametrize("n", [0, 1], ids=["no-trades", "one-positive-trade"])
def test_insufficient_data_exact_bytes_in_v2_line_and_sentence_when_tied(
    n: int,
) -> None:
    """Every deciding inconclusive V2 labels the sentence and both JSON fields."""
    item = replace(supplied(), cost_x1=(trade(0, 1.0),) * n)
    result = evaluate(raw_candles(("2025-12-31T23",)), item)
    assert result.verdict == "inconclusive" and result.deciding_checks == (
        "V2",
        "V3",
        "V4",
    )
    markdown = render_batch2_markdown((result,))
    lines = markdown.splitlines()
    assert lines[4] == (
        b"Not enough evidence either way based on sample rule (V2) ("
        + _LABEL
        + b"), yearly stability (V3), Holm-corrected baseline (V4)."
    )
    assert b"- **V2 sample rule** " + _LABEL in markdown
    assert (
        markdown.count(_LABEL) == 2
        and markdown.endswith(b"\n")
        and b"\r" not in markdown
    )
    body = render_batch2_json((result,))
    assert body.count(_REASON) == 2
    (card,) = json.loads(body)["cards"]
    assert card["sample"]["reason"] == card["reason"] == "insufficient_data"


@pytest.mark.parametrize(
    "deciders",
    [("V3",), ("V5",), ("V3", "V5")],
    ids=["v3-fail", "v5-fail", "both-fail"],
)
def test_v3_v5_fail_keep_v2_label_off_the_verdict_sentence(
    deciders: tuple[Literal["V3", "V5"], ...],
) -> None:
    """Keep the V2 line and sample reason when only failures decide the card."""
    source = annual_candles()
    returns = (
        {2015: [1.0] * 40, 2025: [-1.0] * 10} if "V3" in deciders else {2015: [1.0]}
    )
    part = Batch2BookClaimPart("claim", "fail" if "V5" in deciders else "pass")
    item = replace(
        supplied(), cost_x1=yearly_trades(source, returns), book_claim=(part,)
    )
    result = evaluate(source, item)
    assert result.verdict == "fail" and result.deciding_checks == deciders
    markdown = render_batch2_markdown((result,))
    sentence = markdown.splitlines()[4]
    assert (
        sentence.startswith(b"No demonstrated edge based on ")
        and _LABEL not in sentence
    )
    assert (b"yearly stability (V3)" in sentence) == ("V3" in deciders)
    assert (b"book claim (V5)" in sentence) == ("V5" in deciders)
    assert b"- **V2 sample rule** " + _LABEL in markdown and markdown.count(_LABEL) == 1
    body = render_batch2_json((result,))
    assert body.count(_REASON) == 1
    (card,) = json.loads(body)["cards"]
    assert card["sample"]["reason"] == "insufficient_data" and card["reason"] is None


@pytest.mark.parametrize("status", ["pass", "fail"])
def test_deciding_v2_pass_or_fail_has_no_insufficient_data_reason(
    status: Literal["pass", "fail"],
) -> None:
    """Attach the insufficient-data code only to inconclusive V2 results."""
    source = annual_candles()
    cost_x1 = (
        passing_trades(source)
        if status == "pass"
        else yearly_trades(source, {2005: [-1.0]})
    )
    result = evaluate(source, replace(supplied(), cost_x1=cost_x1))
    assert result.verdict == status and "V2" in result.deciding_checks
    assert _LABEL not in render_batch2_markdown((result,))
    (card,) = json.loads(render_batch2_json((result,)))["cards"]
    assert card["sample"]["reason"] is None and card["reason"] is None


def test_render_retains_v5_part_order_and_supplied_h059_hook() -> None:
    """Keep all supplied statuses and evidence, including report-only parts."""
    source = annual_candles()
    claim = (
        Batch2BookClaimPart("observation", "report_only", (("cases", 29),)),
        Batch2BookClaimPart("decision", "pass"),
    )
    twin = Batch2TwinPEvidence("fail", (("twin_p_r", 1.0),))
    item = replace(
        supplied(H059), cost_x1=passing_trades(source), book_claim=claim, twin_p=twin
    )
    results = batch2_verdicts(source, family_with(item))
    body = render_batch2_json(results)
    decoded = json.loads(body)
    assert (
        body
        == (
            json.dumps(decoded, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode()
    )
    assert decoded["cards"][0]["hypothesis_id"] == SUBJECT
    assert decoded["cards"][1]["book_claim_status"] == "not_applicable"
    card = decoded["cards"][-1]
    assert card["hypothesis_id"] == H059 and card["deciding_checks"] == ["twin_p"]
    assert card["book_claim"] == [
        {"name": "observation", "status": "report_only", "evidence": [["cases", 29]]},
        {"name": "decision", "status": "pass", "evidence": []},
    ]
    assert card["twin_p"] == {
        "status": "fail",
        "supplied": {"status": "fail", "evidence": [["twin_p_r", 1.0]]},
    }
    rendered = render_batch2_markdown(results)
    assert b"  - observation (report_only)\n  - decision (pass)\n" in rendered
    assert b"- **V5 book claim** not_applicable\n" in rendered
    assert b"- **mean net R strictly above twin P** fail\n" in rendered
    assert rendered.count(b"- **mean net R strictly above twin P**") == 1
