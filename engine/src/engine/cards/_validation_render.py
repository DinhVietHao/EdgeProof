"""Render validation reports as canonical JSON and readable Markdown."""

import json
from dataclasses import asdict
from math import inf, isfinite

from engine.cards._book_claims import BookClaimPopulation, CardBookClaim
from engine.cards._validation import CardReport, ReportProvenance, ValidationReport
from engine.cards._verdict import CardVerdict, VerdictCheck

_CHECK_LABELS: dict[VerdictCheck, str] = {
    "V2": "sample rule (V2)",
    "V3": "yearly stability (V3)",
    "V4": "Holm-corrected baseline (V4)",
    "V5": "book claim (V5)",
}


def _counts_by_side(
    population: BookClaimPopulation,
) -> dict[str, dict[str, object]]:
    return {
        side: {**asdict(counts), "share": counts.share}
        for side, counts in (
            ("long", population.long),
            ("short", population.short),
            ("pooled", population.pooled),
        )
    }


def _book_claim_result(claim: CardBookClaim) -> dict[str, object]:
    split = claim.reversal_split
    return {
        "card": claim.card,
        "primary": _counts_by_side(claim.primary),
        "control": _counts_by_side(claim.control),
        "z": claim.z,
        "p": claim.p,
        "status": claim.status,
        "reversal_split": {
            "full_reversal": _counts_by_side(split.full_reversal),
            "other": _counts_by_side(split.other),
        }
        if split is not None
        else None,
    }


def _card_result(card: CardReport) -> dict[str, object]:
    data = asdict(card)
    data["book_claim"] = _book_claim_result(card.book_claim)
    return data


def _json_value(value: object, field: str) -> object:
    if isinstance(value, dict):
        return {key: _json_value(item, f"{field}.{key}") for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [
            _json_value(item, f"{field}[{index}]") for index, item in enumerate(value)
        ]
    if isinstance(value, float) and not isfinite(value):
        if value == inf:
            return "+inf"
        raise ValueError(f"{field}: unsupported non-finite value {value!r}")
    return value


def render_validation_json(report: ValidationReport) -> bytes:
    """Return sorted UTF-8 JSON with a trailing LF and round-trip floats.

    Encode positive infinity as "+inf". Raise ValueError naming the field
    for NaN or negative infinity.
    """
    provenance = report.provenance
    payload = {
        "provenance": {
            **asdict(provenance),
            "m": provenance.m,
            "card_version_tags": provenance.card_version_tags,
        },
        "cards": [_card_result(card) for card in report.cards],
        "flat_cost_note": report.flat_cost_note,
    }
    body = json.dumps(
        _json_value(payload, "report"),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
    )
    return (body + "\n").encode("utf-8")


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def _verdict_sentence(verdict: CardVerdict) -> str:
    if verdict.verdict == "pass":
        return (
            "Edge beats its own random baseline after Holm correction, "
            "with enough trades and stable years."
        )
    checks = ", ".join(_CHECK_LABELS[check] for check in verdict.deciding_checks)
    if verdict.verdict == "fail":
        return f"No demonstrated edge: {checks}"
    return f"Not enough evidence either way: {checks}"


def _provenance_lines(provenance: ReportProvenance) -> list[str]:
    data, runtime, costs = provenance.dataset, provenance.runtime, provenance.cost_x1
    spread = "varies by bar" if costs.spread is None else repr(costs.spread)
    superseded = ", ".join(provenance.superseded_versions) or "none"
    return [
        f"# {provenance.batch_id} card validation report",
        "",
        f"- **Family (M = {provenance.m})** {', '.join(provenance.family)}",
        f"- **Card version tags** {', '.join(provenance.card_version_tags)}",
        f"- **Superseded versions** {superseded}",
        f"- Rules package {provenance.rules_package}",
        f"- Root seed {provenance.root_seed}, replicates (k) {provenance.k}",
        f"- Data SHA-256 `{data.sha256}`",
        f"- {data.row_count} data rows",
        f"- Raw bar labels from {data.first_timestamp} through {data.last_timestamp}",
        f"- Git commit `{runtime.git_commit}`",
        f"- Engine {runtime.engine_version}, Python {runtime.python_version}, "
        f"NumPy {runtime.numpy_version}",
        f"- **D-089 ×1 costs** Spread {spread} and slippage {costs.slippage!r} "
        f"in price units, commission {costs.commission_per_lot!r} per lot",
        f"- **Swap** Short {costs.swap_short_per_lot!r} per lot, "
        f"long annual debit rate {costs.annual_long_swap_rate!r} "
        f"over {costs.swap_days_per_year} days, "
        f"{costs.contract_size:g} units per lot and "
        f"Wednesday multiplier {costs.wednesday_swap_multiplier}",
        f"- ×2 cost factor {provenance.cost_x2_factor:g}",
    ]


def _verdict_lines(verdict: CardVerdict) -> list[str]:
    sample, yearly, holm, stress = (
        verdict.sample,
        verdict.yearly,
        verdict.holm,
        verdict.cost_stress,
    )
    qualifying, recent = yearly.qualifying_years, yearly.recent_years
    return [
        f"- **V1 sample** {sample.n} trades, mean {_number(sample.m)} R, "
        f"sample SD {_number(sample.sd)} R",
        f"- **V2 sample rule** {sample.status}, "
        f"required n {_number(sample.required_n)}",
        f"- **V3 yearly stability** {yearly.status}. "
        f"{qualifying.positive} of {qualifying.qualifying} qualifying years "
        f"are positive ({qualifying.status}). Recent years have {recent.n} trades "
        f"and mean {_number(recent.m)} R ({recent.status}).",
        f"- **V4 baseline** {holm.status}, raw p {_number(holm.raw_p)}, "
        f"p used {_number(holm.p_used)}, Holm rank {holm.rank}, "
        f"adjusted p {_number(holm.adjusted_p)}",
        f"- **V5 book claim** {verdict.book_claim_status}, input {verdict.book_claim}",
        f"- **V6 verdict** {verdict.verdict}, deciding checks "
        f"{', '.join(verdict.deciding_checks)}",
        f"- **×2 cost stress** {stress.n} trades, mean {_number(stress.m)} R",
    ]


def _year_lines(verdict: CardVerdict) -> list[str]:
    return [
        "| ET year | Trades | Mean R | Complete | Qualifying | Positive | Gap > 96 h |",
        "| --- | ---: | ---: | --- | --- | --- | --- |",
        *(
            f"| {year.year} | {year.n} | {_number(year.m)} | {year.complete} | "
            f"{year.qualifying} | {year.positive} | {year.gap} |"
            for year in verdict.yearly.years
        ),
    ]


def _baseline_lines(card: CardReport) -> list[str]:
    baseline = card.baseline
    long, short = card.long_controls, card.short_controls
    return [
        "### Random-entry baseline",
        "",
        f"- Card score {_number(baseline.s)} R across {baseline.closed} scored trades",
        f"- **Required draws and pool sizes** Long {long.draw}/{long.pool}, "
        f"short {short.draw}/{short.pool}",
        f"- **Anchor lags** Long {baseline.lag_long}, short {baseline.lag_short} bars",
        f"- **Overlap counts** Long {baseline.overlap_long}, "
        f"short {baseline.overlap_short}",
        f"- **Blocked** {baseline.blocked}. **Inconclusive** {baseline.inconclusive}.",
        f"- Exceedances {baseline.count}, p = {_number(baseline.p)}, "
        f"median score {_number(baseline.median)} R",
        "",
        "<details>",
        "<summary>Replicate scores and counts</summary>",
        "",
        "| Replicate | Score (R) | Closed | Placed | Skipped busy |",
        "| ---: | ---: | ---: | ---: | ---: |",
        *(
            f"| {index} | {_number(row.score)} | {row.closed} | "
            f"{row.placed} | {row.skipped_busy} |"
            for index, row in enumerate(baseline.replicates, start=1)
        ),
        "",
        "</details>",
    ]


def _population_rows(label: str, population: BookClaimPopulation) -> list[str]:
    return [
        f"| {label} | {side} | {counts.cases} | {counts.successes} | "
        f"{_number(counts.share)} | {counts.s5} | {counts.excluded_past_end} | "
        f"{counts.dropped_draws} | {counts.no_touch_draws} |"
        for side, counts in (
            ("long", population.long),
            ("short", population.short),
            ("pooled", population.pooled),
        )
    ]


def _book_lines(claim: CardBookClaim) -> list[str]:
    lines = [
        "### Book claim",
        "",
        f"Status {claim.status}, z = {_number(claim.z)}, p = {_number(claim.p)}.",
        "",
        "| Population | Side | Cases | Successes | Share | S5 | Past end | "
        "Dropped draws | No touch |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *_population_rows("Card", claim.primary),
        *_population_rows("Control", claim.control),
    ]
    split = claim.reversal_split
    if split is not None:
        lines.extend(_population_rows("Card full reversal", split.full_reversal))
        lines.extend(_population_rows("Card other", split.other))
    return lines


def _counter_lines(card: CardReport) -> list[str]:
    base, stress = asdict(card.counters_x1), asdict(card.counters_x2)
    return [
        "### Run counters",
        "",
        "| Counter | ×1 | ×2 |",
        "| --- | ---: | ---: |",
        *(f"| {name} | {count} | {stress[name]} |" for name, count in base.items()),
    ]


def _card_lines(card: CardReport) -> list[str]:
    verdict = card.verdict
    gap_years = ", ".join(map(str, card.gap_years)) or "none"
    return [
        f"## {verdict.hypothesis_id}",
        "",
        _verdict_sentence(verdict),
        "",
        *_verdict_lines(verdict),
        "",
        f"**ET session years with a gap > 96 h** {gap_years}",
        "",
        *_year_lines(verdict),
        "",
        *_baseline_lines(card),
        "",
        *_book_lines(card.book_claim),
        "",
        *_counter_lines(card),
    ]


def render_validation_markdown(report: ValidationReport) -> bytes:
    """Return a UTF-8 Markdown report with R and p displayed to four decimals."""
    lines = _provenance_lines(report.provenance)
    lines.extend(("", "## Limitations", ""))
    if report.flat_cost_note is not None:
        lines.append(f"- {report.flat_cost_note}")
    lines.extend(f"- {note}" for note in report.provenance.declared_notes)
    for card in report.cards:
        lines.extend(("", *_card_lines(card)))
    return ("\n".join(lines) + "\n").encode("utf-8")
