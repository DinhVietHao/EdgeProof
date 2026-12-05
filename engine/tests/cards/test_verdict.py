"""Card verdict boundaries on synthetic bars and closed positions."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from fractions import Fraction
from math import inf, nextafter, sqrt
from random import Random
from sys import float_info
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from engine.cards import (
    BookClaimStatus,
    CardBaselineReplicate,
    CardRun,
    CardVerdict,
    CardVerdictInput,
    CostStressReport,
    HolmResult,
    QualifyingYearsCheck,
    RecentYearsCheck,
    SampleRule,
    VerdictStatus,
    YearResult,
    batch1_signals,
    card_baseline,
    card_verdicts,
    run_card,
)
from engine.cards._verdict import _sqrt_report_float
from engine.clock import build_h4
from engine.cost_stress import stressed_costs
from engine.data import Candles
from engine.indicators import atr

from ._fixtures import BASE, UP_BAR, candles
from .test_failures import _BREAKOUT, _CONGESTION, _RUN
from .test_run import _HOLD, _QUIET, _TP, _batch, _config, _signal

_ID = "H-043@R11"
_ET = ZoneInfo("America/New_York")

type Fills = Sequence[tuple[int, float]]


def _labels(*labels: str) -> Candles:
    return replace(
        candles((_QUIET,) * len(labels)), ts=np.array(labels, "datetime64[m]")
    )


def _years(
    returns: Mapping[int, Sequence[float]], *, first: int = 2010, last: int = 2021
) -> tuple[Candles, Fills]:
    labels: list[str] = []
    fills: list[tuple[int, float]] = []
    for year in range(first, last + 1):
        yearly_returns = returns.get(year, ())
        start = datetime(year, 2, 1, tzinfo=_ET)
        bars = candles((_QUIET,) * max(1, len(yearly_returns)), start=start)
        fills.extend(enumerate(yearly_returns, start=len(labels)))
        labels.extend(map(str, bars.ts))
    return _labels(*labels), fills


def _real_card() -> tuple[Candles, CardVerdictInput]:
    data = candles(
        (*BASE, UP_BAR, *_RUN, (9, 10, 6, 7), (10, 20, 9, 12), *((12, 14, 11, 12),) * 8)
    )
    baseline = card_baseline("H-043", data, root_seed=2026, k=8)
    signals = batch1_signals(data)
    config = _config(data)
    volatility = atr(data.high, data.low, data.close)
    primary = run_card("H-043", data, signals, volatility, config)
    stress = run_card(
        "H-043",
        data,
        signals,
        volatility,
        replace(config, costs=stressed_costs(config.costs)),
    )
    return data, CardVerdictInput(_ID, primary, baseline, "pass", stress)


@pytest.fixture
def card_input() -> CardVerdictInput:
    """Supply real run records as templates for synthetic outcomes."""
    _, item = _real_card()
    return _with_baseline_tail(item, 0, 999)


def _with_baseline_tail(item: CardVerdictInput, count: int, k: int) -> CardVerdictInput:
    exceedance = CardBaselineReplicate(1.0, 1, 1, 0)
    below = CardBaselineReplicate(0.0, 1, 1, 0)
    return replace(
        item,
        baseline=replace(
            item.baseline,
            s=1.0,
            count=count,
            k=k,
            replicates=(exceedance,) * count + (below,) * (k - count),
            p=(1 + count) / (1 + k),
        ),
    )


def _run_with_fills(run: CardRun, fills: Fills) -> CardRun:
    template = run.sim.trades[0]
    trades = tuple(
        replace(
            template,
            fill_bar=bar,
            r_multiple=net_r,
            exits=(
                replace(
                    template.exits[-1], bar=bar, reason="sl" if net_r < 0 else "tp"
                ),
            ),
        )
        for bar, net_r in fills
    )
    return replace(run, sim=replace(run.sim, trades=trades))


def _evaluate(
    data: Candles, item: CardVerdictInput, fills: Fills | None = None
) -> CardVerdict:
    if fills is not None:
        item = replace(item, cost_x1=_run_with_fills(item.cost_x1, fills))
    return card_verdicts(data, [item.hypothesis_id], [item])[0]


@pytest.fixture
def passing_card(card_input: CardVerdictInput) -> tuple[Candles, CardVerdictInput]:
    """Supply a card which passes V2 through V5."""
    data, fills = _years({year: [1.0] * 13 for year in range(2011, 2019)})
    return data, replace(card_input, cost_x1=_run_with_fills(card_input.cost_x1, fills))


@pytest.mark.parametrize(
    ("returns", "expected"),
    [
        ([], SampleRule(0, None, None, None, "inconclusive")),
        ([1.0], SampleRule(1, 1.0, None, None, "inconclusive")),
        ([-1.0, 1.0], SampleRule(2, 0.0, 2**0.5, None, "fail")),
        ([1.0] * 99, SampleRule(99, 1.0, 0.0, 100, "inconclusive")),
        ([1.0] * 100, SampleRule(100, 1.0, 0.0, 100, "pass")),
    ],
    ids=["empty", "one-trade", "zero-mean", "99-trades", "100-trades-zero-sd"],
)
def test_sample_rule_boundaries(
    card_input: CardVerdictInput, returns: list[float], expected: SampleRule
) -> None:
    """Use the sample SD and enforce the inclusive count floor."""
    data, fills = _years({2011: returns})
    assert _evaluate(data, card_input, fills).sample == expected


@pytest.mark.parametrize(
    ("second_return", "expected_sd"),
    [
        (0.1, 0.07071067811865475),
        (1e-200, 7.071067811865475e-201),
        (1e200, 7.071067811865475e199),
    ],
    ids=["ordinary", "variance-underflows", "variance-overflows"],
)
def test_sample_sd_rounds_the_exact_variance_root(
    card_input: CardVerdictInput, second_return: float, expected_sd: float
) -> None:
    """Keep the correctly rounded SD across the range of the exact variance."""
    data, fills = _years({2011: [0.0, second_return]})
    assert _evaluate(data, card_input, fills).sample.sd == expected_sd


def test_fraction_square_root_rounds_at_exact_squared_midpoints() -> None:
    """Verify random roots and midpoint ties using exact rational bounds."""
    rng = Random(2026)
    variances = [
        Fraction(rng.getrandbits(180), rng.randrange(1 << 179, 1 << 180))
        * Fraction(2) ** (2 * rng.randint(-1075, 1023))
        for _ in range(1024)
    ]
    # Include ties and values closer to a midpoint than the integer step.
    for lower in (0.0, 1.0, nextafter(1.0, inf)):
        midpoint = (Fraction(lower) + Fraction(nextafter(lower, inf))) / 2
        offset = midpoint**2 / (1 << 120)
        variances.extend((midpoint**2 - offset, midpoint**2, midpoint**2 + offset))

    for variance in variances:
        root = _sqrt_report_float(variance)
        exact_root = Fraction(root)
        lower_midpoint = (Fraction(nextafter(root, -inf)) + exact_root) / 2
        upper_midpoint = (exact_root + Fraction(nextafter(root, inf))) / 2
        assert lower_midpoint <= 0 or variance >= lower_midpoint**2
        assert variance <= upper_midpoint**2
        if lower_midpoint >= 0 and variance == lower_midpoint**2:
            assert root == float(lower_midpoint)
        if variance == upper_midpoint**2:
            assert root == float(upper_midpoint)


def test_fraction_square_root_rounds_at_overflow_boundary() -> None:
    """Return infinity at the midpoint beyond the largest finite float."""
    largest = Fraction(float_info.max)
    midpoint = (largest + (1 << float_info.max_exp)) / 2
    assert _sqrt_report_float(midpoint**2 - 1) == float_info.max
    assert _sqrt_report_float(midpoint**2) == inf


@pytest.mark.parametrize(
    ("low_return", "high_return", "passes"),
    [(0.5, 72.5, True), (0.499999, 72.500143, False)],
    ids=["equal", "just-below-required-count"],
)
def test_sample_precision_threshold(
    card_input: CardVerdictInput, low_return: float, high_return: float, passes: bool
) -> None:
    """At mean 1 R and SD 6 R the precision rule requires exactly 144 trades."""
    data, fills = _years({2011: [low_return] * 143 + [high_return]})
    sample = _evaluate(data, card_input, fills).sample
    assert sample.n == 144 and sample.m == pytest.approx(1)
    if passes:
        assert sample.sd == 6 and sample.required_n == 144
        assert sample.status == "pass"
    else:
        assert sample.required_n is not None and 144 < sample.required_n < 144.001
        assert sample.status == "inconclusive"


def _precision_boundary_returns(loss: float = -51.5) -> dict[int, list[float]]:
    returns = {year: [1.5] * 10 for year in range(2011, 2020)}
    returns[2011][0] = loss
    returns[2020] = [1.5] * 16
    return returns


def test_exact_sample_equality_passes_single_card(card_input: CardVerdictInput) -> None:
    """A nonsquare count of 106 meets the exact precision requirement."""
    data, fills = _years(_precision_boundary_returns())
    result = _evaluate(data, _with_baseline_tail(card_input, 0, 19), fills)
    assert result.sample == SampleRule(106, 1.0, sqrt(26.5), 106.0, "pass")
    assert result.yearly.status == "pass"
    assert result.holm == HolmResult(0.05, 0.05, 1, 0.05, "pass")
    assert (result.verdict, result.deciding_checks) == (
        "pass",
        ("V2", "V3", "V4", "V5"),
    )


def test_exact_sample_equality_preserves_two_card_holm_ranks(
    card_input: CardVerdictInput,
) -> None:
    """A card at the precision boundary keeps its p and protects the second rank."""
    data, fills = _years(_precision_boundary_returns())
    boundary = replace(
        _with_baseline_tail(card_input, 0, 99),
        cost_x1=_run_with_fills(card_input.cost_x1, fills),
    )
    control = replace(
        _with_baseline_tail(card_input, 0, 24),
        hypothesis_id="H-041@R11",
        cost_x1=_run_with_fills(
            card_input.cost_x1, [(bar, 1.0) for bar, _ in fills[:100]]
        ),
    )
    first, second = card_verdicts(
        data, [_ID, control.hypothesis_id], [boundary, control]
    )
    assert first.sample.status == "pass"
    assert first.holm == HolmResult(0.01, 0.01, 1, 0.02, "pass")
    assert second.holm == HolmResult(0.04, 0.04, 2, 0.04, "pass")
    assert first.verdict == second.verdict == "pass"


def test_next_float_loss_above_exact_precision_threshold_is_inconclusive(
    card_input: CardVerdictInput,
) -> None:
    """The next representable loss increases required n beyond 106."""
    data, fills = _years(_precision_boundary_returns(nextafter(-51.5, -inf)))
    result = _evaluate(data, card_input, fills)
    assert result.sample.n == 106
    assert result.sample.required_n is not None and result.sample.required_n > 106
    assert result.sample.status == "inconclusive"


def test_sample_sign_survives_cancellation_and_mean_rounding(
    card_input: CardVerdictInput,
) -> None:
    """The positive exact sum survives even when its reported mean is zero."""
    data, fills = _years({2011: [1e16, nextafter(0.0, inf), -1e16]})
    sample = _evaluate(data, card_input, fills).sample
    assert sample.m == 0.0
    assert sample.status == "inconclusive"


def test_year_is_positive_when_cancellation_hides_its_exact_sum(
    card_input: CardVerdictInput,
) -> None:
    """Count the year even when its rounded mean is zero."""
    returns = [1e16, nextafter(0.0, inf), -1e16] + [0.0] * 7
    data, fills = _years({2011: returns})
    year = _evaluate(data, card_input, fills).yearly.years[1]
    assert year.m == 0.0 and year.qualifying and year.positive


def test_recent_pool_passes_when_cancellation_hides_its_exact_sum(
    card_input: CardVerdictInput,
) -> None:
    """Pool all three years before deciding the sign of their exact sum."""
    tiny = nextafter(0.0, inf)
    data, fills = _years({2018: [1e16, tiny], 2019: [-1e16], 2020: [0.0] * 7})
    assert _evaluate(data, card_input, fills).yearly.recent_years == RecentYearsCheck(
        10, 0.0, "pass"
    )


@pytest.mark.parametrize(("count", "status"), [(9, "inconclusive"), (10, "pass")])
def test_eighth_qualifying_year_requires_ten_trades(
    card_input: CardVerdictInput, count: int, status: VerdictStatus
) -> None:
    """Seven qualifying years are inconclusive and eight can pass."""
    returns = {year: [1.0] * 10 for year in range(2011, 2018)}
    returns[2018] = [1.0] * count
    data, fills = _years(returns)
    yearly = _evaluate(data, card_input, fills).yearly
    qualifies = count == 10
    assert yearly.years[8] == YearResult(2018, count, 1, True, qualifies, True, True)
    assert yearly.qualifying_years == QualifyingYearsCheck(
        7 + qualifies, 7 + qualifies, status
    )
    assert yearly.status == status


@pytest.mark.parametrize(
    ("qualifying", "positive", "status"),
    [(10, 6, "pass"), (9, 5, "fail")],
    ids=["exactly-60-percent", "below-60-percent"],
)
def test_positive_qualifying_year_share(
    card_input: CardVerdictInput, qualifying: int, positive: int, status: VerdictStatus
) -> None:
    """Count zero means as nonpositive and keep gap years in the calculation."""
    returns = {
        year: [float(offset >= qualifying - positive)] * 10
        for offset, year in enumerate(range(2021 - qualifying, 2021))
    }
    data, fills = _years(returns)
    yearly = _evaluate(data, card_input, fills).yearly
    assert yearly.qualifying_years == QualifyingYearsCheck(qualifying, positive, status)
    assert yearly.years[2021 - qualifying - 2010].gap
    assert yearly.recent_years.status == "pass"
    assert yearly.status == status


@pytest.mark.parametrize(
    ("latest", "expected"),
    [
        ([1.0] * 4, RecentYearsCheck(9, 1.0, "inconclusive")),
        ([1.0] * 5, RecentYearsCheck(10, 1.0, "pass")),
        ([-1.0] * 5, RecentYearsCheck(10, 0.0, "fail")),
    ],
    ids=["nine", "ten", "zero-mean"],
)
def test_recent_pool_includes_subthreshold_years(
    card_input: CardVerdictInput, latest: list[float], expected: RecentYearsCheck
) -> None:
    """Pool the last three complete years, including nonqualifying years."""
    data, fills = _years(
        {2017: [-20.0] * 20, 2018: [1.0] * 5, 2020: latest, 2021: [-20.0] * 20}
    )
    yearly = _evaluate(data, card_input, fills).yearly
    assert yearly.recent_years == expected
    assert yearly.qualifying_years.status == "inconclusive"
    assert yearly.status == ("fail" if expected.status == "fail" else "inconclusive")


def test_first_and_last_data_years_are_incomplete(card_input: CardVerdictInput) -> None:
    """Partial endpoints retain their returns but cannot become qualifying years."""
    returns = {year: [1.0] * 10 for year in (2010, *range(2012, 2019), 2021)}
    data, fills = _years(returns)
    result = _evaluate(data, card_input, fills)
    assert result.sample.n == 90
    assert result.yearly.years[0] == YearResult(2010, 10, 1, False, False, True, False)
    assert result.yearly.years[-1] == YearResult(2021, 10, 1, False, False, True, True)
    assert result.yearly.qualifying_years == QualifyingYearsCheck(7, 7, "inconclusive")


def test_trade_year_uses_fill_at_the_17_et_session_boundary(
    card_input: CardVerdictInput,
) -> None:
    """Dec 31 fills at 16:00 and 17:00 ET belong to different session years."""
    data = replace(
        candles((_QUIET, _QUIET, _TP, _TP, _QUIET)),
        ts=np.array(
            [
                "2017-01-02T08",
                "2018-12-31T22",
                "2018-12-31T23",
                "2019-01-01T00",
                "2020-01-01T00",
            ],
            dtype="datetime64[m]",
        ),
    )
    signals = _batch("H-043", data, (_signal("H-043", 1), _signal("H-043", 2)))
    run = run_card("H-043", data, signals, np.ones(len(data.ts)), _config(data))
    assert [(trade.fill_bar, trade.trade_year) for trade in run.trades] == [
        (2, 2018),
        (3, 2019),
    ]
    yearly = _evaluate(data, replace(card_input, cost_x1=run)).yearly
    assert [(year.year, year.n, year.complete) for year in yearly.years] == [
        (2017, 0, False),
        (2018, 1, True),
        (2019, 1, True),
        (2020, 0, False),
    ]


def test_trade_year_uses_december_fill_when_exit_is_in_next_session_year(
    card_input: CardVerdictInput,
) -> None:
    """A real fill at 16:00 ET belongs to 2018 even with a 17:00 ET close."""
    labels = _labels(
        "2017-01-02T08",
        "2018-12-31T22",
        "2018-12-31T23",
        "2019-01-01T00",
        "2020-01-01T00",
    )
    data = replace(candles((_QUIET, _QUIET, _HOLD, _TP, _QUIET)), ts=labels.ts)
    signals = _batch("H-043", data, (_signal("H-043", 1),))
    run = run_card("H-043", data, signals, np.ones(len(data.ts)), _config(data))
    (trade,) = run.sim.trades
    assert (trade.fill_bar, trade.exits[-1].bar, trade.exits[-1].reason) == (2, 3, "tp")
    dates = build_h4(data).session_dates
    assert tuple(str(dates[bar]) for bar in (2, 3)) == ("2018-12-31", "2019-01-01")
    yearly = _evaluate(data, replace(card_input, cost_x1=run)).yearly
    assert [(year.year, year.n) for year in yearly.years] == [
        (2017, 0),
        (2018, 1),
        (2019, 0),
        (2020, 0),
    ]


@pytest.mark.parametrize(
    ("earlier", "later", "gap"),
    [
        ("2019-12-27T23", "2019-12-31T23", False),
        ("2019-12-27T23", "2020-01-01T00", True),
        ("2024-10-25T20", "2024-10-29T20", True),
    ],
    ids=["96-hours", "97-hours-later-session-year", "97-elapsed-hours-across-dst"],
)
def test_gap_is_strict_and_assigned_to_later_session_year(
    card_input: CardVerdictInput, earlier: str, later: str, gap: bool
) -> None:
    """Measure elapsed hours and flag even an incomplete year with no trades."""
    result = _evaluate(_labels(earlier, later), card_input, ())
    assert {year.year for year in result.yearly.years if year.gap} == (
        {int(later[:4])} if gap else set()
    )


def test_holm_uses_declared_family_order_at_ties_and_running_max(
    passing_card: tuple[Candles, CardVerdictInput],
) -> None:
    """Hand-check ranks, monotone adjustment, cap, and rejection at alpha."""
    data, item = passing_card
    family = ("H-041@R11", "H-041@R10", "H-042@R11", _ID, "H-044A@R11", "H-044B@R11")
    tails = ((0, 99), (0, 99), (3, 4), (0, 199), (1, 4), (8, 9))
    inputs = [
        replace(_with_baseline_tail(item, count, k), hypothesis_id=name)
        for name, (count, k) in zip(family, tails, strict=True)
    ]
    results = card_verdicts(data, family, inputs[::-1])
    assert tuple(result.hypothesis_id for result in results) == family
    assert tuple(result.holm for result in results) == (
        HolmResult(0.01, 0.01, 2, 0.05, "pass"),
        HolmResult(0.01, 0.01, 3, 0.05, "pass"),
        HolmResult(0.8, 0.8, 5, 1, "fail"),
        HolmResult(0.005, 0.005, 1, 0.03, "pass"),
        HolmResult(0.4, 0.4, 4, 1, "fail"),
        HolmResult(0.9, 0.9, 6, 1, "fail"),
    )


@pytest.mark.parametrize("family_size", [4, 7])
def test_holm_rejects_at_exact_alpha(
    passing_card: tuple[Candles, CardVerdictInput], family_size: int
) -> None:
    """Both 4/80 and 7/140 reach alpha exactly before rounding."""
    data, item = passing_card
    k = 20 * family_size - 1
    family = [_ID, *(f"control-{rank}" for rank in range(1, family_size))]
    inputs = [
        _with_baseline_tail(item, 0, k),
        *(
            replace(_with_baseline_tail(item, 0, 1), hypothesis_id=name)
            for name in family[1:]
        ),
    ]
    boundary = card_verdicts(data, family, inputs)[0]
    raw_p = 1 / (k + 1)
    assert boundary.holm == HolmResult(raw_p, raw_p, 1, 0.05, "pass")
    assert boundary.verdict == "pass"


def test_holm_uses_completed_replays_when_configured_k_is_larger(
    card_input: CardVerdictInput,
) -> None:
    """Use the 18 completed replays to decide V4 with configured k of 39."""
    data, fills = _years({2011: [1.0] * 100})
    completed = _with_baseline_tail(card_input, 0, 18)
    item = replace(completed, baseline=replace(completed.baseline, k=39))
    result = _evaluate(data, item, fills)
    assert result.sample.status == "pass"
    assert result.holm == HolmResult(1 / 19, 1 / 19, 1, 1 / 19, "fail")


def test_exact_tail_matches_reported_baseline_p_for_each_replay_outcome() -> None:
    """Check the same tail formula with and without actual baseline replays."""
    _, conclusive = _real_card()
    blocked_data = candles(
        (*BASE[:9], UP_BAR, *_CONGESTION, _BREAKOUT, (8, 11, 7, 10), (11, 23, 11, 22))
    )
    blocked = card_baseline("H-041", blocked_data, root_seed=0, k=79)
    no_closes = card_baseline("H-041", candles((_QUIET,)), root_seed=0, k=79)
    assert not conclusive.baseline.inconclusive and conclusive.baseline.replicates
    assert blocked.blocked and blocked.closed > 0 and not blocked.replicates
    assert no_closes.inconclusive and not no_closes.blocked and no_closes.closed == 0
    assert not no_closes.replicates
    for baseline in (conclusive.baseline, blocked, no_closes):
        assert (
            float(Fraction(1 + baseline.count, 1 + len(baseline.replicates)))
            == baseline.p
        )


@pytest.mark.parametrize("flag", ["blocked", "inconclusive"])
def test_nonconclusive_baseline_forces_p_to_one(
    passing_card: tuple[Candles, CardVerdictInput], flag: str
) -> None:
    """Keep raw p and distinguish a forced p from a genuine p of one."""
    data, item = passing_card
    forced = replace(
        item,
        baseline=replace(
            item.baseline,
            blocked=flag == "blocked",
            inconclusive=flag == "inconclusive",
        ),
    )
    genuine = _with_baseline_tail(item, 1, 1)
    assert _evaluate(data, forced).holm == HolmResult(0.001, 1, 1, 1, "inconclusive")
    assert _evaluate(data, genuine).holm == HolmResult(1, 1, 1, 1, "fail")


@pytest.mark.parametrize(
    ("returns", "sample_status", "used", "holm_status"),
    [([1.0] * 99, "inconclusive", 1, "inconclusive"), ([-1.0], "fail", 0.001, "pass")],
    ids=["inconclusive-forces-one", "failure-retains-raw-p"],
)
def test_only_an_inconclusive_sample_forces_p_to_one(
    card_input: CardVerdictInput,
    returns: list[float],
    sample_status: str,
    used: float,
    holm_status: VerdictStatus,
) -> None:
    """Retain V2 failures in Holm with their raw p."""
    data, fills = _years({2011: returns})
    result = _evaluate(data, card_input, fills)
    assert result.sample.status == sample_status
    assert result.holm == HolmResult(0.001, used, 1, used, holm_status)


@pytest.mark.parametrize(
    ("book", "status", "verdict", "checks"),
    [
        ("pass", "pass", "pass", ("V2", "V3", "V4", "V5")),
        ("fail", "fail", "fail", ("V5",)),
        ("inconclusive", "inconclusive", "inconclusive", ("V5",)),
        ("not_run", "inconclusive", "inconclusive", ("V5",)),
        ("report_only", "report_only", "pass", ("V2", "V3", "V4")),
    ],
)
def test_book_input_controls_only_its_own_contribution(
    passing_card: tuple[Candles, CardVerdictInput],
    book: BookClaimStatus,
    status: str,
    verdict: str,
    checks: tuple[str, ...],
) -> None:
    """Carry the input and normalize its contribution to the worst-of."""
    data, item = passing_card
    result = _evaluate(data, replace(item, book_claim=book))
    assert (result.book_claim, result.book_claim_status) == (book, status)
    assert (result.verdict, result.deciding_checks) == (verdict, checks)


def test_all_failed_checks_decide_over_inconclusive_checks(
    card_input: CardVerdictInput,
) -> None:
    """Report every check at the worst status in rule order."""
    data, fills = _years({2011: [-1.0]})
    item = replace(_with_baseline_tail(card_input, 1, 1), book_claim="fail")
    result = _evaluate(data, item, fills)
    assert result.yearly.status == "inconclusive"
    assert result.verdict == "fail"
    assert result.deciding_checks == ("V2", "V4", "V5")


def test_double_cost_changes_only_the_report(
    passing_card: tuple[Candles, CardVerdictInput],
) -> None:
    """A negative stress mean cannot replace the ×1 mean or change a status."""
    data, item = passing_card
    original = _evaluate(data, item)
    item = replace(
        item, cost_x2=_run_with_fills(item.cost_x1, [(1, -10.0), (2, -20.0)])
    )
    stressed = _evaluate(data, item)
    assert original.verdict == "pass"
    assert stressed.cost_stress == CostStressReport(2, -15.0)
    assert replace(stressed, cost_stress=original.cost_stress) == original


@pytest.mark.parametrize(
    ("family", "ids", "message"),
    [
        ([_ID, "H-043@R10"], [_ID], "missing hypothesis inputs"),
        ([_ID], [_ID, "H-043@R10"], "outside the family"),
        ([_ID, _ID], [_ID], "duplicate hypothesis ids"),
        ([_ID], [_ID, _ID], "duplicate hypothesis input"),
    ],
    ids=["missing", "extra", "duplicate-family", "duplicate-input"],
)
def test_family_must_match_inputs_exactly(
    card_input: CardVerdictInput, family: list[str], ids: list[str], message: str
) -> None:
    """Require a one-to-one match before evaluating any card."""
    with pytest.raises(ValueError, match=message):
        card_verdicts(
            candles((_QUIET,)),
            family,
            [replace(card_input, hypothesis_id=key) for key in ids],
        )


def test_sample_matches_card_baseline_on_a_real_synthetic_card_run() -> None:
    """Match the actual baseline score and retain the run's actual stress returns."""
    data, item = _real_card()
    result = _evaluate(data, item)
    assert result.sample.n == item.baseline.closed == 1
    assert result.sample.m == item.baseline.s
    assert item.cost_x2.counters.open_discarded == 1
    assert result.cost_stress == CostStressReport(0, None)


def test_sample_scores_only_sl_and_tp_closes(card_input: CardVerdictInput) -> None:
    """Exclude other exit reasons even when their result records contain net R."""
    data, fills = _years({2011: [5.0, -1.0, -100.0]})
    run = _run_with_fills(card_input.cost_x1, fills)
    tp, sl, timed = run.sim.trades
    trades = (
        tp,
        replace(sl, exits=(replace(sl.exits[0], reason="sl"),)),
        replace(timed, exits=(replace(timed.exits[0], reason="max_hold"),)),
    )
    result = _evaluate(
        data,
        replace(card_input, cost_x1=replace(run, sim=replace(run.sim, trades=trades))),
    )
    assert (result.sample.n, result.sample.m) == (2, 2)
    assert result.yearly.years[1].n == 2
