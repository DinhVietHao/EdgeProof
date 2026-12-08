"""Render the @R12 verdict results as UTF-8 JSON and Markdown."""

import json
from collections.abc import Sequence
from dataclasses import asdict

from engine.cards._batch2_verdict import Batch2Verdict
from engine.cards._validation_render import _CHECK_LABELS, _json_value, _number

_INSUFFICIENT_DATA = "inconclusive — insufficient data"
_TWIN_P_LABEL = "mean net R strictly above twin P"
_BATCH2_CHECK_LABELS = _CHECK_LABELS | {"twin_p": _TWIN_P_LABEL}


def render_batch2_json(verdicts: Sequence[Batch2Verdict]) -> bytes:
    """Return sorted UTF-8 verdict JSON with LF and round-trip float values.

    Preserve verdict order. Encode positive infinity as "+inf". Raise
    ValueError for NaN or negative infinity in report evidence.
    """
    payload = {"cards": [asdict(verdict) for verdict in verdicts]}
    body = json.dumps(
        _json_value(payload, "report"),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
    )
    return (body + "\n").encode("utf-8")


def _verdict_sentence(verdict: Batch2Verdict) -> str:
    if verdict.verdict == "pass":
        return "The card passes every applicable verdict check."
    checks = ", ".join(
        f"{_BATCH2_CHECK_LABELS[check]} ({_INSUFFICIENT_DATA})"
        if check == "V2" and verdict.reason == "insufficient_data"
        else _BATCH2_CHECK_LABELS[check]
        for check in verdict.deciding_checks
    )
    if verdict.verdict == "fail":
        return f"No demonstrated edge based on {checks}."
    return f"Not enough evidence either way based on {checks}."


def _card_lines(verdict: Batch2Verdict) -> list[str]:
    sample, yearly, holm, stress = (
        verdict.sample,
        verdict.yearly,
        verdict.holm,
        verdict.cost_stress,
    )
    v2_label = (
        _INSUFFICIENT_DATA if sample.reason == "insufficient_data" else sample.status
    )
    qualifying, recent = yearly.qualifying_years, yearly.recent_years
    lines = [
        "",
        f"## {verdict.hypothesis_id}",
        "",
        _verdict_sentence(verdict),
        "",
        f"- **V1 sample** {sample.n} trades, mean {_number(sample.m)} R, "
        f"sample SD {_number(sample.sd)} R",
        f"- **V2 sample rule** {v2_label}, required n {_number(sample.required_n)}",
        f"- **V3 yearly stability** {yearly.status}. "
        f"{qualifying.positive} of {qualifying.qualifying} qualifying years "
        f"are positive ({qualifying.status}). "
        f"The 2023–2025 pool has {recent.n} trades and mean {_number(recent.m)} R "
        f"({recent.status}).",
        f"- **V4 baseline** {holm.status}, raw p {_number(holm.raw_p)}, "
        f"p used {_number(holm.p_used)}, Holm rank {holm.rank}, "
        f"adjusted p {_number(holm.adjusted_p)}",
        f"- **V5 book claim** {verdict.book_claim_status}",
    ]
    claim = verdict.book_claim
    if isinstance(claim, tuple):
        lines.extend(f"  - {part.name} ({part.status})" for part in claim)
    elif claim == "not_run":
        lines[-1] += " (not_run)"
    if verdict.twin_p is not None:
        lines.append(f"- **{_TWIN_P_LABEL}** {verdict.twin_p.status}")
    lines.extend(
        (
            f"- **V6 verdict** {verdict.verdict}, deciding checks "
            f"{', '.join(verdict.deciding_checks)}",
            f"- **×2 cost stress** {stress.n} trades, mean {_number(stress.m)} R",
        )
    )
    return lines


def render_batch2_markdown(verdicts: Sequence[Batch2Verdict]) -> bytes:
    """Return UTF-8 verdict Markdown in supplied order with a trailing LF."""
    lines = ["# Batch-2 verdicts"]
    for verdict in verdicts:
        lines.extend(_card_lines(verdict))
    return ("\n".join(lines) + "\n").encode("utf-8")
