"""Exercise the @R12 verdict core using only synthetic evidence."""

from dataclasses import replace
from fractions import Fraction
from math import inf, nan, nextafter, sqrt
from typing import Literal

import numpy as np
import pytest
from engine.cards import (
    BATCH2_FAMILY,
    Batch2BaselineEvidence,
    Batch2BookClaimPart,
    Batch2SampleRule,
    Batch2TwinPEvidence,
    CostStressReport,
    QualifyingYearsCheck,
    RecentYearsCheck,
    VerdictStatus,
    _batch2_verdict,
    batch2_verdicts,
    card_sim_config,
)
from engine.cards._batch2_sample import _window_returns
from engine.clock import build_h4
from engine.data import Candles
from engine.sim import CardIntent, CostModel, SimResult, run

from ._batch2_fixtures import (
    H059,
    NO_CLAIM,
    QUIET,
    REPLAYS,
    SUBJECT,
    TP,
    annual_candles,
    evaluate,
    family_with,
    passing_trades,
    raw_candles,
    supplied,
    trade,
    yearly_trades,
)


def test_window_includes_exact_2005_01_01_session_date() -> None:
    """The selector accepts the lower bound even though that Saturday was closed."""
    sessions = np.array(["2004-12-31", "2005-01-01"], dtype="datetime64[D]")
    assert _window_returns((trade(0, 5.0), trade(1, 2.0)), sessions) == ((2005, 2.0),)


@pytest.mark.parametrize(
    ("raw_time", "session", "eligible"),
    [
        pytest.param("2004-12-31T23", "2004-12-31", False, id="2004-12-31-1600-et-out"),
        pytest.param(
            "2005-01-03T01", "2005-01-03", True, id="2005-01-02-sunday-1800-et-in"
        ),
        pytest.param("2025-12-31T23", "2025-12-31", True, id="2025-12-31-1600-et-in"),
        pytest.param("2026-01-01T00", "2026-01-01", False, id="2025-12-31-1700-et-out"),
        pytest.param("2026-01-01T23", "2026-01-01", False, id="2026-01-01-1600-et-out"),
        pytest.param("2026-01-02T00", "2026-01-02", False, id="2026-01-01-1700-et-out"),
    ],
)
def test_h1_window_uses_entry_session(
    raw_time: str, session: str, eligible: bool
) -> None:
    """Score the same half-open session window at ×1 and ×2 costs."""
    source = raw_candles((raw_time,))
    assert str(build_h4(source).session_dates[0]) == session
    item = replace(supplied(), cost_x1=(trade(0, 3.0),), cost_x2=(trade(0, -5.0),))
    verdict = evaluate(source, item)
    assert (verdict.sample.n, verdict.sample.m) == (
        int(eligible),
        3.0 if eligible else None,
    )
    assert verdict.cost_stress == CostStressReport(
        int(eligible), -5.0 if eligible else None
    )


@pytest.mark.parametrize(
    "raw_time",
    [
        pytest.param("2005-01-01T00", id="2004-12-31-friday-1700-et-closed"),
        pytest.param("2005-01-01T19", id="2005-01-01-saturday-1200-et-closed"),
    ],
)
def test_window_rejects_closed_market_labels(raw_time: str) -> None:
    """Retain the clock's closure rules around the lower date boundary."""
    with pytest.raises(ValueError, match="closed market time"):
        evaluate(raw_candles((raw_time,)), supplied())


def _market_run(source: Candles) -> SimResult[CardIntent]:
    intent = CardIntent(0, "long", "market", None, 95.0, 0.01, target_price=105.0)
    config = card_sim_config(CostModel(0.30, 0.15, 0, 0, 0, None))
    return run(source, (intent,), np.ones(len(source.ts)), config)


def test_pre_window_setup_with_in_window_fill_uses_real_close() -> None:
    """A market order submitted before the window can fill on the first session."""
    source = raw_candles(
        ("2004-12-31T23", "2005-01-03T01", "2005-01-03T02"), (QUIET, QUIET, TP)
    )
    simulation = _market_run(source)
    (closed,) = simulation.trades
    assert (closed.intent.bar, closed.fill_bar, closed.exits[-1].reason) == (0, 1, "tp")
    verdict = evaluate(source, replace(supplied(), cost_x1=simulation.trades))
    assert (verdict.sample.n, verdict.sample.m) == (1, closed.r_multiple)


def test_2025_session_fill_keeps_post_2025_exit() -> None:
    """Keep the simulator's closed R when the exit belongs to a 2026 session."""
    source = raw_candles(
        ("2025-12-31T22", "2025-12-31T23", "2026-01-01T00"), (QUIET, QUIET, TP)
    )
    simulation = _market_run(source)
    (closed,) = simulation.trades
    sessions = build_h4(source).session_dates
    assert (str(sessions[closed.fill_bar]), str(sessions[closed.exits[-1].bar])) == (
        "2025-12-31",
        "2026-01-01",
    )
    verdict = evaluate(source, replace(supplied(), cost_x1=simulation.trades))
    assert (verdict.sample.n, verdict.sample.m, verdict.yearly.recent_years.n) == (
        1,
        closed.r_multiple,
        1,
    )


def test_discarded_open_position_never_enters_window_sample() -> None:
    """The simulator supplies no closed trade for a position discarded at the end."""
    source = raw_candles(("2025-12-31T22", "2025-12-31T23"))
    simulation = _market_run(source)
    (discarded,) = simulation.open_at_end
    assert discarded.fill_bar == 1
    verdict = evaluate(source, replace(supplied(), cost_x1=simulation.trades))
    assert verdict.sample.n == 0 and verdict.yearly.recent_years.n == 0


def test_non_sl_tp_close_is_excluded_at_both_cost_levels() -> None:
    """Only positions whose final exit is SL or TP contribute R."""
    eligible = trade(0, -3.0)
    other = replace(
        eligible, exits=(replace(eligible.exits[-1], reason="end_of_data"),)
    )
    item = replace(supplied(), cost_x1=(other, eligible), cost_x2=(other, eligible))
    verdict = evaluate(raw_candles(("2025-12-31T23",)), item)
    assert (verdict.sample.n, verdict.sample.m) == (1, -3.0)
    assert verdict.cost_stress == CostStressReport(1, -3.0)


@pytest.mark.parametrize(
    ("returns", "expected"),
    [
        pytest.param(
            [],
            Batch2SampleRule(0, None, None, None, "inconclusive", "insufficient_data"),
            id="n-0",
        ),
        pytest.param(
            [1.0],
            Batch2SampleRule(1, 1.0, None, None, "inconclusive", "insufficient_data"),
            id="n-1-positive-undefined-sd",
        ),
        pytest.param(
            [1.0] * 99,
            Batch2SampleRule(99, 1.0, 0.0, 100, "inconclusive", "insufficient_data"),
            id="n-99",
        ),
        pytest.param(
            [1.0] * 100,
            Batch2SampleRule(100, 1.0, 0.0, 100, "pass", None),
            id="n-100-zero-variance",
        ),
        pytest.param(
            [1.0] * 101,
            Batch2SampleRule(101, 1.0, 0.0, 100, "pass", None),
            id="n-101",
        ),
        pytest.param(
            [-1.0, 1.0],
            Batch2SampleRule(2, 0.0, sqrt(2), None, "fail", None),
            id="m-zero",
        ),
        pytest.param(
            [-1.0],
            Batch2SampleRule(1, -1.0, None, None, "fail", None),
            id="m-negative-with-one-trade",
        ),
    ],
)
def test_v2_exact_sample_rules(
    returns: list[float], expected: Batch2SampleRule
) -> None:
    """Use the shared count, mean and SD gates and force only an inconclusive V2 p."""
    source = raw_candles(("2025-12-31T23",))
    item = replace(supplied(), cost_x1=tuple(trade(0, net_r) for net_r in returns))
    verdict = evaluate(source, item)
    assert verdict.sample == expected
    assert verdict.holm.raw_p == float(Fraction(1, 2001))
    assert verdict.holm.p_used == (
        1.0 if expected.status == "inconclusive" else verdict.holm.raw_p
    )


@pytest.mark.parametrize(
    ("loss", "status"),
    [
        pytest.param(-51.5, "pass", id="exact-precision-equality"),
        pytest.param(
            nextafter(-51.5, inf), "pass", id="adjacent-easier-than-threshold"
        ),
        pytest.param(
            nextafter(-51.5, -inf), "inconclusive", id="adjacent-harder-than-threshold"
        ),
    ],
)
def test_v2_uses_exact_binary64_at_precision_boundary(
    loss: float, status: VerdictStatus
) -> None:
    """A single outlier gives required n = 106 at loss −51.5 R."""
    source = raw_candles(("2025-12-31T23",))
    returns = (trade(0, loss), *((trade(0, 1.5),) * 105))
    verdict = evaluate(source, replace(supplied(), cost_x1=returns))
    exact_loss = Fraction(loss)
    required = (
        4 * 106 * ((Fraction(3, 2) - exact_loss) / (Fraction(315, 2) + exact_loss)) ** 2
    )
    assert (verdict.sample.n, verdict.sample.required_n, verdict.sample.status) == (
        106,
        float(required),
        status,
    )
    assert verdict.holm.p_used == (verdict.holm.raw_p if status == "pass" else 1.0)


def test_holm_uses_all_twenty_ids_with_declaration_order_ties() -> None:
    """Input order and lexical ordering leave declaration-order ties intact."""
    expected = tuple(
        f"{card}@R12"
        for card in (
            "H-045",
            "H-045B",
            "H-045D",
            "H-045E",
            "H-046",
            "H-054A",
            "H-054B",
            "H-055",
            "H-055B",
            "H-055C",
            "H-055R",
            "H-055L",
            "H-055V",
            "H-055D1",
            "H-056",
            "H-056C",
            "H-056V",
            "H-058",
            "H-058V",
            "H-059",
        )
    )
    source = annual_candles()
    trades = passing_trades(source)
    early, late = "H-055R@R12", "H-055L@R12"
    ordered = family_with(
        replace(supplied(early), cost_x1=trades),
        replace(supplied(late), cost_x1=trades),
    )
    results = batch2_verdicts(source, ordered[::-1])
    assert (
        tuple(verdict.hypothesis_id for verdict in results) == BATCH2_FAMILY == expected
    )
    by_id = {verdict.hypothesis_id: verdict.holm for verdict in results}
    assert (by_id[early].rank, by_id[late].rank, by_id[SUBJECT].rank) == (1, 2, 3)
    assert (
        by_id[early].adjusted_p == by_id[late].adjusted_p == float(Fraction(20, 2001))
    )
    assert (by_id[SUBJECT].p_used, by_id[SUBJECT].adjusted_p) == (1.0, 1.0)


@pytest.mark.parametrize(
    ("count", "status"),
    [
        pytest.param(4, "pass", id="4-of-2000-exceedances-at-rank-one"),
        pytest.param(5, "fail", id="5-of-2000-exceedances-at-rank-one"),
    ],
)
def test_holm_rank_one_exact_baseline_tail(count: int, status: VerdictStatus) -> None:
    """At rank one the two tails straddle α = 0.05 for the full family."""
    source = annual_candles()
    baseline = Batch2BaselineEvidence(count, REPLAYS)
    item = replace(supplied(), cost_x1=passing_trades(source), baseline=baseline)
    holm = evaluate(source, item).holm
    assert holm.rank == 1
    assert holm.raw_p == holm.p_used == float(Fraction(count + 1, 2001))
    assert holm.adjusted_p == float(Fraction(20 * (count + 1), 2001))
    assert holm.status == status


@pytest.mark.parametrize(
    ("blocked", "inconclusive", "required_replicates"),
    [
        pytest.param(False, False, REPLAYS, id="ordinary"),
        pytest.param(False, True, 0, id="inconclusive"),
        pytest.param(True, False, None, id="blocked"),
        pytest.param(True, True, None, id="blocked-inconclusive"),
    ],
)
@pytest.mark.parametrize(
    ("replicates", "exceedances"),
    [
        pytest.param(0, 0, id="replays-0-count-0"),
        pytest.param(1, 0, id="replays-1-count-0"),
        pytest.param(1_999, 0, id="replays-1999-count-0"),
        pytest.param(1_999, 3, id="replays-1999-count-3"),
        pytest.param(REPLAYS, 0, id="replays-2000-count-0"),
        pytest.param(REPLAYS, 3, id="replays-2000-count-3"),
        pytest.param(2_001, 0, id="replays-2001-count-0"),
        pytest.param(2_001, 3, id="replays-2001-count-3"),
    ],
)
def test_baseline_evidence_contract(
    blocked: bool,
    inconclusive: bool,
    required_replicates: int | None,
    replicates: int,
    exceedances: int,
) -> None:
    """Check acceptance, the raw and used p, or the named error with passing V2."""
    source = annual_candles()
    baseline = Batch2BaselineEvidence(exceedances, replicates, blocked, inconclusive)
    item = replace(supplied(), cost_x1=passing_trades(source), baseline=baseline)
    if required_replicates is not None and replicates != required_replicates:
        with pytest.raises(
            ValueError,
            match=(
                rf"^{SUBJECT}: expected {required_replicates} baseline replicates, "
                rf"got {replicates} for blocked={blocked}, inconclusive={inconclusive}$"
            ),
        ):
            evaluate(source, item)
        return

    verdict = evaluate(source, item)
    assert verdict.sample.status == "pass"
    raw_p = float(Fraction(1 + exceedances, 1 + replicates))
    assert verdict.holm.raw_p == raw_p
    if required_replicates == REPLAYS:
        assert (verdict.holm.p_used, verdict.holm.status) == (raw_p, "pass")
    else:
        assert (verdict.holm.p_used, verdict.holm.status) == (1.0, "inconclusive")


def test_holm_ordinary_raw_p_one_is_a_failure() -> None:
    """Distinguish an ordinary p equal to one from a forced p equal to one."""
    source = annual_candles()
    item = replace(
        supplied(),
        cost_x1=passing_trades(source),
        baseline=Batch2BaselineEvidence(REPLAYS, REPLAYS),
    )
    verdict = evaluate(source, item)
    assert (verdict.holm.raw_p, verdict.holm.p_used, verdict.holm.status) == (
        1.0,
        1.0,
        "fail",
    )


@pytest.mark.parametrize(
    "replicates", [1_999, 2_001], ids=["1999-rejected", "2001-rejected"]
)
def test_holm_validates_baseline_with_inconclusive_v2(
    replicates: int,
) -> None:
    """Enforce k even when V2 would force the p used to one."""
    item = replace(supplied(), baseline=Batch2BaselineEvidence(0, replicates))
    with pytest.raises(
        ValueError,
        match=rf"{SUBJECT}.*got {replicates} for blocked=False, inconclusive=False",
    ):
        evaluate(annual_candles(), item)


@pytest.mark.parametrize(
    ("baseline", "message"),
    [
        (Batch2BaselineEvidence(0, -1), "invalid baseline replicate count -1"),
        (
            Batch2BaselineEvidence(-1, REPLAYS),
            f"invalid baseline exceedance count -1 with {REPLAYS} replicates",
        ),
        (
            Batch2BaselineEvidence(2001, REPLAYS),
            f"invalid baseline exceedance count 2001 with {REPLAYS} replicates",
        ),
        (
            Batch2BaselineEvidence(0, False, blocked=True),
            "invalid baseline replicate count False",
        ),
        (
            Batch2BaselineEvidence(True, REPLAYS, blocked=True),
            f"invalid baseline exceedance count True with {REPLAYS} replicates",
        ),
        (
            Batch2BaselineEvidence(3, 0, inconclusive=True),
            "invalid baseline exceedance count 3 with 0 replicates",
        ),
    ],
    ids=[
        "negative-replicates",
        "negative-exceedances",
        "exceedances-above-replicates",
        "boolean-replicates-in-blocked-baseline",
        "boolean-exceedances-in-blocked-baseline",
        "exceedances-in-empty-inconclusive-baseline",
    ],
)
def test_holm_rejects_invalid_tail_counts(
    baseline: Batch2BaselineEvidence, message: str
) -> None:
    """Counts describe completed replays and exceedances within those replays."""
    flags = f"blocked={baseline.blocked}, inconclusive={baseline.inconclusive}"
    with pytest.raises(ValueError, match=rf"^{SUBJECT}: {message} for {flags}$"):
        evaluate(annual_candles(), replace(supplied(), baseline=baseline))


def test_invalid_baseline_aborts_family_before_holm_or_card_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invalid baseline in the last ID aborts before any result is built."""

    def unexpected_result(*_args: object) -> None:
        pytest.fail("result building began before all baselines were validated")

    monkeypatch.setattr(_batch2_verdict, "_holm_results", unexpected_result)
    monkeypatch.setattr(_batch2_verdict, "_card_verdict", unexpected_result)
    invalid = replace(
        supplied(H059), baseline=Batch2BaselineEvidence(0, REPLAYS, inconclusive=True)
    )
    with pytest.raises(
        ValueError, match=rf"{H059}.*got {REPLAYS} for blocked=False, inconclusive=True"
    ):
        batch2_verdicts(annual_candles(), family_with(invalid))


@pytest.mark.parametrize("problem", ["missing", "duplicate", "extra-r11"])
def test_family_requires_every_declared_id_exactly_once(problem: str) -> None:
    """Reject missing, repeated and out-of-family versions before evaluation."""
    inputs = family_with()
    if problem == "missing":
        bad, expected = inputs[:-1], rf"missing .*{H059}"
    elif problem == "duplicate":
        bad, expected = (*inputs, inputs[0]), rf"duplicate .*{SUBJECT}"
    else:
        bad, expected = (*inputs, supplied("H-045@R11")), r"outside .*H-045@R11"
    with pytest.raises(ValueError, match=expected):
        batch2_verdicts(annual_candles(), bad)


@pytest.mark.parametrize(
    "year_trades", [9, 10], ids=["9-trades-7-years", "10-trades-8-years"]
)
def test_v3_qualifying_complete_year_and_minimum_year_count(year_trades: int) -> None:
    """The first in-window year can qualify with ten trades on a full horizon."""
    source = annual_candles()
    returns = {year: [1.0] * 10 for year in range(2006, 2013)}
    returns[2005] = [1.0] * year_trades
    item = replace(supplied(), cost_x1=yearly_trades(source, returns))
    yearly = evaluate(source, item).yearly
    expected = (
        QualifyingYearsCheck(7, 7, "inconclusive")
        if year_trades == 9
        else (QualifyingYearsCheck(8, 8, "pass"))
    )
    assert yearly.qualifying_years == expected
    assert yearly.years[0].year == 2005 and yearly.years[-1].year == 2025
    assert yearly.years[0].gap and yearly.years[0].qualifying == (year_trades == 10)


@pytest.mark.parametrize(
    "positive", [5, 6], ids=["below-60-percent", "exactly-60-percent"]
)
def test_v3_uses_inclusive_exact_sixty_percent_rule(positive: int) -> None:
    """A positive share of exactly 6/10 meets the qualifying-years gate."""
    source = annual_candles()
    returns = {
        year: [1.0 if index < positive else -0.125] * 10
        for index, year in enumerate((2023, *range(2006, 2015)))
    }
    item = replace(supplied(), cost_x1=yearly_trades(source, returns))
    yearly = evaluate(source, item).yearly
    assert yearly.qualifying_years == QualifyingYearsCheck(
        10, positive, "pass" if positive == 6 else "fail"
    )
    assert yearly.recent_years.status == "pass"
    assert yearly.status == yearly.qualifying_years.status


@pytest.mark.parametrize(
    "pool_trades", [9, 10], ids=["9-pool-trades", "10-pool-trades"]
)
def test_v3_recent_pool_aggregates_small_and_partial_years(pool_trades: int) -> None:
    """Include all recent V1 trades even when each year is ineligible for (a)."""
    source = annual_candles(first=2005, last=2025)
    returns = {
        2005: [1.0] * 10,
        2006: [1.0] * 10,
        2023: [0.5] * 3,
        2024: [0.5] * 3,
        2025: [0.5] * (pool_trades - 6),
    }
    yearly = evaluate(
        source, replace(supplied(), cost_x1=yearly_trades(source, returns))
    ).yearly
    assert yearly.qualifying_years == QualifyingYearsCheck(1, 1, "inconclusive")
    assert yearly.recent_years == RecentYearsCheck(
        pool_trades, 0.5, "inconclusive" if pool_trades == 9 else "pass"
    )
    assert not yearly.years[0].complete and not yearly.years[-1].complete
    assert yearly.status == "inconclusive"


@pytest.mark.parametrize(
    "recent_r", [0.0, -1.0], ids=["pool-zero-mean", "pool-negative-mean"]
)
def test_v3_recent_failure_decides_despite_short_qualifying_years_and_v2(
    recent_r: float,
) -> None:
    """Each V3 subcheck can fail the card on its own data."""
    source = annual_candles()
    returns = {2015: [1.0] * 40, 2025: [recent_r] * 10}
    result = evaluate(
        source, replace(supplied(), cost_x1=yearly_trades(source, returns))
    )
    assert (
        result.sample.status == result.yearly.qualifying_years.status == "inconclusive"
    )
    assert result.yearly.recent_years == RecentYearsCheck(10, recent_r, "fail")
    assert result.yearly.status == result.verdict == "fail"
    assert result.deciding_checks == ("V3",)


def test_v3_qualifying_years_failure_decides_despite_short_recent_pool() -> None:
    """A short recent pool leaves a demonstrated qualifying-years failure intact."""
    source = annual_candles()
    returns = {
        year: [1.0 if year < 2010 else -0.125] * 10 for year in range(2006, 2014)
    }
    returns[2023] = [1.0] * 9
    result = evaluate(
        source, replace(supplied(), cost_x1=yearly_trades(source, returns))
    )
    assert result.yearly.qualifying_years == QualifyingYearsCheck(8, 4, "fail")
    assert result.yearly.recent_years == RecentYearsCheck(9, 1.0, "inconclusive")
    assert result.yearly.status == result.verdict == "fail"


@pytest.mark.parametrize(
    "last", [2025, 2028], ids=["horizon-ends-in-2025", "horizon-extends-beyond-2025"]
)
def test_v3_fixed_2023_to_2025_pool_excludes_other_years(last: int) -> None:
    """Keep the same weighted pool when more complete years become available."""
    source = annual_candles(last=last)
    returns = {
        2004: [10.0] * 10,
        2022: [-10.0] * 10,
        2023: [0.25] * 2,
        2024: [-0.5] * 3,
        2025: [0.5] * 5,
        2026: [-10.0] * 10,
        2027: [-10.0] * 10,
    }
    result = evaluate(
        source, replace(supplied(), cost_x1=yearly_trades(source, returns))
    )
    assert result.sample.n == 20
    assert result.yearly.recent_years == RecentYearsCheck(10, 0.15, "pass")


@pytest.mark.parametrize(
    ("net_r", "text"), [(nan, "nan"), (inf, "inf"), (-inf, "-inf")]
)
@pytest.mark.parametrize(
    ("fill_bar", "label"),
    [(0, "2004-12-31T23:00"), (1, "2005-01-03T01:00")],
    ids=["out-of-window", "in-window"],
)
@pytest.mark.parametrize("cost", ["×1", "×2"], ids=["cost-x1", "cost-x2"])
def test_nonfinite_trade_aborts_family_with_hypothesis_bar_and_time(
    net_r: float, text: str, fill_bar: int, label: str, cost: str
) -> None:
    """Reject every non-finite trade before any sample filters or report assembly."""
    source = raw_candles(("2004-12-31T23", "2005-01-03T01"))
    bad = (trade(fill_bar, net_r),)
    item = replace(
        supplied(H059),
        cost_x1=bad if cost == "×1" else (),
        cost_x2=bad if cost == "×2" else (),
    )
    with pytest.raises(ValueError) as error:
        batch2_verdicts(source, family_with(item))
    assert str(error.value) == (
        f"{H059}: {cost} trade with fill bar {fill_bar}, fill time {label}, "
        f"has non-finite net R {text}"
    )


def test_nonfinite_on_other_exit_kind_is_rejected_before_sl_tp_filter() -> None:
    """Validate a supplied trade even when its exit kind cannot enter V1."""
    source = raw_candles(("2025-12-31T23",))
    bad = trade(0, inf)
    bad = replace(bad, exits=(replace(bad.exits[-1], reason="max_hold"),))
    with pytest.raises(ValueError, match=rf"{SUBJECT}.*fill bar 0.*2025-12-31T23:00"):
        evaluate(source, replace(supplied(), cost_x1=(bad,)))


@pytest.mark.parametrize(
    ("parts", "status"),
    [
        pytest.param(
            ("pass", "report_only", "fail", "inconclusive"),
            "fail",
            id="fail-over-short",
        ),
        pytest.param(
            ("pass", "report_only", "inconclusive"),
            "inconclusive",
            id="short-over-pass",
        ),
        pytest.param(
            ("report_only", "pass", "pass"), "pass", id="pass-with-report-only"
        ),
        pytest.param(
            ("report_only", "report_only"), "report_only", id="all-report-only"
        ),
    ],
)
def test_v5_reduces_ordered_parts_and_retains_evidence(
    parts: tuple[VerdictStatus | Literal["report_only"], ...],
    status: VerdictStatus | Literal["report_only"],
) -> None:
    """Reduce only deciding statuses and preserve each supplied part in order."""
    source = annual_candles()
    claim = tuple(
        Batch2BookClaimPart(str(i), part, (("cases", i),))
        for i, part in enumerate(parts)
    )
    item = replace(supplied(), cost_x1=passing_trades(source), book_claim=claim)
    result = evaluate(source, item)
    assert result.book_claim == claim and result.book_claim_status == status
    if status == "report_only":
        assert result.verdict == "pass" and result.deciding_checks == ("V2", "V3", "V4")
    else:
        assert result.verdict == status and "V5" in result.deciding_checks


@pytest.mark.parametrize(
    ("card_cases", "control_cases", "variance", "status"),
    [
        pytest.param(29, 30, 1.0, "inconclusive", id="29-card-30-control"),
        pytest.param(30, 29, 1.0, "inconclusive", id="30-card-29-control"),
        pytest.param(30, 30, 1.0, "pass", id="30-cases-both"),
        pytest.param(30, 30, 0.0, "inconclusive", id="one-zero-variance-group"),
    ],
)
def test_v5_preserves_supplied_case_gate_and_variance_evidence(
    card_cases: int, control_cases: int, variance: float, status: VerdictStatus
) -> None:
    """Carry the supplied upstream outcome and named evidence into the verdict."""
    source = annual_candles()
    claim = (
        Batch2BookClaimPart(
            "one-sided part",
            status,
            (
                ("card_cases", card_cases),
                ("control_cases", control_cases),
                ("card_variance", variance),
                ("control_variance", 1.0),
            ),
        ),
    )
    item = replace(supplied(), cost_x1=passing_trades(source), book_claim=claim)
    result = evaluate(source, item)
    assert (result.book_claim, result.book_claim_status, result.verdict) == (
        claim,
        status,
        status,
    )


def test_v5_fail_fails_card_when_v2_is_short() -> None:
    """A failing part decides the verdict even with a positive single-trade sample."""
    item = replace(
        supplied(),
        cost_x1=(trade(0, 1.0),),
        book_claim=(Batch2BookClaimPart("claim", "fail"),),
    )
    result = evaluate(raw_candles(("2025-12-31T23",)), item)
    assert result.sample.status == "inconclusive"
    assert result.verdict == "fail" and result.deciding_checks == ("V5",)


def test_v5_not_run_is_inconclusive_and_decides_against_passes() -> None:
    """Keep a missing applicable claim as a deciding inconclusive check."""
    source = annual_candles()
    result = evaluate(
        source,
        replace(supplied(), cost_x1=passing_trades(source), book_claim="not_run"),
    )
    assert (result.book_claim, result.book_claim_status) == ("not_run", "inconclusive")
    assert result.verdict == "inconclusive" and result.deciding_checks == ("V5",)


@pytest.mark.parametrize("hypothesis", NO_CLAIM)
def test_v5_not_applicable_is_required_and_excluded(hypothesis: str) -> None:
    """Each of the four applicable exceptions explicitly supplies V5 not_applicable."""
    source = annual_candles()
    item = replace(supplied(hypothesis), cost_x1=passing_trades(source))
    result = evaluate(source, item)
    assert (result.book_claim, result.book_claim_status) == (
        "not_applicable",
        "not_applicable",
    )
    assert result.verdict == "pass" and result.deciding_checks == ("V2", "V3", "V4")
    with pytest.raises(ValueError, match=rf"{hypothesis}.*requires not_applicable"):
        evaluate(source, replace(item, book_claim="not_run"))


@pytest.mark.parametrize("hypothesis", [h for h in BATCH2_FAMILY if h not in NO_CLAIM])
def test_v5_not_applicable_rejected_for_every_other_id(hypothesis: str) -> None:
    """Reject the whole-claim exception for each of the sixteen applicable IDs."""
    with pytest.raises(
        ValueError, match=rf"{hypothesis}.*does not allow not_applicable"
    ):
        evaluate(
            annual_candles(), replace(supplied(hypothesis), book_claim="not_applicable")
        )


def test_v5_empty_parts_requires_explicit_not_run() -> None:
    """Require an explicit status when no V5 parts were supplied."""
    with pytest.raises(ValueError, match=rf"{SUBJECT}.*empty V5 parts"):
        evaluate(annual_candles(), replace(supplied(), book_claim=()))


@pytest.mark.parametrize(
    ("twin_p", "status"),
    [
        pytest.param(nextafter(1.0, -inf), "pass", id="supplied-above"),
        pytest.param(1.0, "fail", id="supplied-equal"),
        pytest.param(nextafter(1.0, inf), "fail", id="supplied-below"),
    ],
)
def test_h059_twin_p_uses_supplied_outcome(
    twin_p: float, status: VerdictStatus
) -> None:
    """Carry a comparison producer's outcome and evidence into the worst-of."""
    source = annual_candles()
    evidence = Batch2TwinPEvidence(status, (("twin_p_r", twin_p),))
    item = replace(supplied(H059), cost_x1=passing_trades(source), twin_p=evidence)
    result = evaluate(source, item)
    assert result.twin_p is not None
    assert (result.twin_p.status, result.twin_p.supplied) == (status, evidence)
    assert result.verdict == status
    assert result.deciding_checks == (
        ("V2", "V3", "V4", "V5", "twin_p") if status == "pass" else ("twin_p",)
    )


@pytest.mark.parametrize("status", ["pass", "fail", "inconclusive", "not_run"])
def test_h059_twin_p_forced_inconclusive_by_v2(
    status: VerdictStatus | Literal["not_run"],
) -> None:
    """A short sample makes the H-059 hook inconclusive and retains its input."""
    evidence = Batch2TwinPEvidence(status)
    item = replace(supplied(H059), cost_x1=(trade(0, 1.0),), twin_p=evidence)
    result = evaluate(raw_candles(("2025-12-31T23",)), item)
    assert result.twin_p is not None
    assert result.twin_p.supplied == evidence and result.twin_p.status == "inconclusive"
    assert result.verdict == "inconclusive"
    assert result.deciding_checks == ("V2", "V3", "V4", "twin_p")


def test_h059_twin_p_not_run_with_passing_v2_is_inconclusive() -> None:
    """An explicit not_run hook can decide independently of a passing sample."""
    source = annual_candles()
    item = replace(
        supplied(H059),
        cost_x1=passing_trades(source),
        twin_p=Batch2TwinPEvidence("not_run"),
    )
    result = evaluate(source, item)
    assert result.twin_p is not None and result.twin_p.status == "inconclusive"
    assert result.verdict == "inconclusive" and result.deciding_checks == ("twin_p",)


def test_h059_twin_p_uses_supplied_status_when_v2_fails() -> None:
    """V2's failure leaves the independently supplied hook status intact."""
    item = replace(supplied(H059), cost_x1=(trade(0, -1.0),))
    result = evaluate(raw_candles(("2025-12-31T23",)), item)
    assert result.twin_p is not None and result.twin_p.status == "pass"
    assert result.verdict == "fail"


def test_twin_p_rejected_outside_h059() -> None:
    """Supplying any H-059 hook on another versioned card is an error."""
    with pytest.raises(ValueError, match=rf"{SUBJECT}.*only applies to {H059}"):
        evaluate(
            annual_candles(), replace(supplied(), twin_p=Batch2TwinPEvidence("not_run"))
        )


def test_h059_requires_explicit_twin_p_status() -> None:
    """Require a status even when a comparison has yet to run."""
    with pytest.raises(ValueError, match=rf"{H059}.*supply a twin P status"):
        evaluate(annual_candles(), replace(supplied(H059), twin_p=None))


def test_x2_count_and_mean_are_in_window_report_only_fields() -> None:
    """Stress can show a negative mean without changing a passing verdict."""
    source = annual_candles()
    item = replace(supplied(), cost_x1=passing_trades(source))
    stress = yearly_trades(
        source, {2004: [-100.0], 2005: [-4.0], 2025: [-2.0], 2026: [100.0]}
    )
    original = evaluate(source, item)
    stressed = evaluate(source, replace(item, cost_x2=stress))
    assert stressed == replace(original, cost_stress=CostStressReport(2, -3.0))
    assert stressed.verdict == "pass"
