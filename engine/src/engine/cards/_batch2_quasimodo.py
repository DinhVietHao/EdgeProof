"""Build the @R12 Quasimodo family inputs and their companion evidence."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import inf
from typing import Final, Literal

import numpy as np
from numpy.random import Generator, SeedSequence, default_rng
from numpy.typing import NDArray

from engine.cards._batch2_placement import (
    _FLIP,
    _SIDES,
    _control_plans,
    _ControlPlan,
    _credited_ids,
    _Placement,
    _PlacementWindow,
    _primary_placements,
    _replay_controls,
    _sell_prices,
)
from engine.cards._batch2_sample import _validate_trade_returns, _window_returns
from engine.cards._batch2_verdict import (
    _BASELINE_REPLICATES,
    Batch2BaselineEvidence,
    Batch2BookClaimPart,
    Batch2VerdictInput,
    _book_claim_status,
    _BookClaim,
)
from engine.cards._book_claims import (
    BookClaimPopulation,
    _claim_status,
    _counts,
    _Outcome,
)
from engine.cards._quasimodo_policy import _cancelled, _run_weak_base
from engine.cards._run import card_costs, card_sim_config
from engine.cards._types import _Prices
from engine.cards._verdict import VerdictStatus, _exact_sum
from engine.cards.quasimodo import (
    _ZONE_LIFE,
    QuasimodoDetection,
    QuasimodoPattern,
    QuasimodoRun,
    _first_true,
    detect_quasimodo,
    run_quasimodo,
)
from engine.clock import build_h4
from engine.cost_stress import stressed_costs
from engine.data import Candles
from engine.sim import (
    CardIntent,
    Direction,
    SimConfig,
    SimResult,
    TradeRecord,
    round_order_level,
)
from engine.sim.simulator import _Bar

type _QuasimodoId = Literal["H-045@R12", "H-045B@R12", "H-045D@R12", "H-045E@R12"]
type _SideCounts = tuple[int, int]
type _Credit = tuple[frozenset[int], frozenset[int]]
type _BreakKind = Literal["single", "multi"]

_COMPLETE: Final = "H-045@R12"
_PRIOR_HIGHS: Final = "H-045D@R12"
_FAKEOUT_BREAK: Final = "H-045E@R12"
_HYPOTHESES: tuple[_QuasimodoId, ...] = (_COMPLETE, _FLIP, _PRIOR_HIGHS, _FAKEOUT_BREAK)
_RACE_ROWS = 200
_HOLD_ROWS = 3
_BREAK_KINDS: tuple[_BreakKind, _BreakKind] = ("single", "multi")


@dataclass(frozen=True, slots=True)
class _PreparedFamily:
    detection: QuasimodoDetection
    dates: NDArray[np.datetime64]
    window: _PlacementWindow
    x1: SimConfig
    x2: SimConfig


@dataclass(frozen=True, slots=True)
class _PrimaryRuns:
    hypothesis_id: _QuasimodoId
    x1: QuasimodoRun
    x2: QuasimodoRun


@dataclass(frozen=True, slots=True)
class _SidePlans:
    long: tuple[_ControlPlan, ...]
    short: tuple[_ControlPlan, ...]

    @property
    def counts(self) -> _SideCounts:
        return len(self.long), len(self.short)


@dataclass(frozen=True, slots=True)
class _PrimarySample:
    score: Fraction | None
    requested: _SideCounts


@dataclass(frozen=True, slots=True)
class _DrawReplay:
    credited: _Credit
    score: Fraction | None

    @property
    def counts(self) -> _SideCounts:
        return len(self.credited[0]), len(self.credited[1])


@dataclass(frozen=True, slots=True)
class _Shortage:
    phase: Literal["pool", "replenishment_capacity", "replay"]
    credited: _SideCounts
    available: _SideCounts
    child: int | None = None


@dataclass(frozen=True, slots=True)
class _Attempt:
    draw: _SidePlans
    score: Fraction | None
    replenished: bool
    shortage: _Shortage | None = None


@dataclass(frozen=True, slots=True)
class _CompletedDraw:
    long_ids: tuple[int, ...]
    short_ids: tuple[int, ...]
    replenished: bool


@dataclass(frozen=True, slots=True)
class _BaselineDiagnostics:
    requested: _SideCounts
    pool: _SideCounts
    completed: tuple[_CompletedDraw, ...]
    replenishment_passes: int
    shortage: _Shortage | None = None


@dataclass(frozen=True, slots=True)
class _CardEvidence:
    hypothesis_id: _QuasimodoId
    placements_x1: tuple[_Placement, ...]
    placements_x2: tuple[_Placement, ...]
    baseline: _BaselineDiagnostics


@dataclass(frozen=True, slots=True)
class _Fill:
    bar: int
    side: Direction
    entry: float
    stop: float


@dataclass(frozen=True, slots=True)
class _FlipHold:
    single: BookClaimPopulation
    multi: BookClaimPopulation
    status: VerdictStatus


@dataclass(frozen=True, slots=True)
class _ClaimPopulations:
    strong: BookClaimPopulation
    weak: BookClaimPopulation
    cluster_free: BookClaimPopulation
    complete: BookClaimPopulation
    prior_highs: BookClaimPopulation
    flip_hold: _FlipHold


@dataclass(frozen=True, slots=True)
class Batch2QuasimodoFamily:
    """Retain the four family-ordered verdict inputs and their H1 evidence.

    Cards carry full-tape placement ledgers and child-ordered draw diagnostics.
    Claims carry the shared race populations and the descriptive B hold check.
    """

    inputs: tuple[Batch2VerdictInput, ...]
    cards: tuple[_CardEvidence, ...]
    claims: _ClaimPopulations
    root_seed: int


def _prepare_family(candles: Candles) -> _PreparedFamily:
    detection = detect_quasimodo(candles)
    dates = build_h4(candles).session_dates
    costs = card_costs(candles, dates)
    return _PreparedFamily(
        detection,
        dates,
        _PlacementWindow.from_dates(dates),
        card_sim_config(costs),
        card_sim_config(stressed_costs(costs)),
    )


def _primary_runs(prepared: _PreparedFamily, hypothesis: _QuasimodoId) -> _PrimaryRuns:
    detection = prepared.detection
    candles = detection.candles
    x1 = run_quasimodo(candles, detection, hypothesis=hypothesis, config=prepared.x1)
    x2 = run_quasimodo(candles, detection, hypothesis=hypothesis, config=prepared.x2)
    _validate_trade_returns(candles, hypothesis, "×1", x1.sim.trades)
    _validate_trade_returns(candles, hypothesis, "×2", x2.sim.trades)
    return _PrimaryRuns(hypothesis, x1, x2)


def _sample_score(
    trades: Sequence[TradeRecord[CardIntent]], dates: NDArray[np.datetime64]
) -> Fraction | None:
    returns = [net_r for _, net_r in _window_returns(trades, dates)]
    return _exact_sum(returns) / len(returns) if returns else None


def _primary_sample(
    prepared: _PreparedFamily, runs: _PrimaryRuns, placements: tuple[_Placement, ...]
) -> _PrimarySample:
    long, short = _credited_ids(placements, prepared.window)
    return _PrimarySample(
        _sample_score(runs.x1.sim.trades, prepared.dates), (len(long), len(short))
    )


def _draw_pool(plans: Sequence[_ControlPlan], window: _PlacementWindow) -> _SidePlans:
    sides: dict[Direction, list[_ControlPlan]] = {"long": [], "short": []}
    for plan in plans:
        if window.intersects(plan.intent.bar, plan.last_live_bar):
            sides[plan.intent.direction].append(plan)
    return _SidePlans(tuple(sides["long"]), tuple(sides["short"]))


def _draw_side(
    rng: Generator, pool: tuple[_ControlPlan, ...], count: int
) -> tuple[_ControlPlan, ...]:
    return tuple(
        pool[index] for index in sorted(rng.choice(len(pool), count, replace=False))
    )


def _draw(rng: Generator, pool: _SidePlans, count: _SideCounts) -> _SidePlans:
    long = _draw_side(rng, pool.long, count[0])
    short = _draw_side(rng, pool.short, count[1])
    return _SidePlans(long, short)


def _plan_ids(plans: Sequence[_ControlPlan]) -> tuple[int, ...]:
    return tuple(plan.zone.setup_id for plan in plans)


def _short_of(available: _SideCounts, needed: _SideCounts) -> bool:
    return available[0] < needed[0] or available[1] < needed[1]


def _replenish(
    rng: Generator, pool: _SidePlans, draw: _SidePlans, credited: _Credit
) -> tuple[_SidePlans | None, _SideCounts]:
    used = set(_plan_ids(draw.long)) | set(_plan_ids(draw.short))
    unused = _SidePlans(
        tuple(plan for plan in pool.long if plan.zone.setup_id not in used),
        tuple(plan for plan in pool.short if plan.zone.setup_id not in used),
    )
    missing = len(draw.long) - len(credited[0]), len(draw.short) - len(credited[1])
    if _short_of(unused.counts, missing):
        return None, unused.counts
    replacements = _draw(rng, unused, missing)
    long = credited[0] | set(_plan_ids(replacements.long))
    short = credited[1] | set(_plan_ids(replacements.short))
    return _SidePlans(
        tuple(plan for plan in pool.long if plan.zone.setup_id in long),
        tuple(plan for plan in pool.short if plan.zone.setup_id in short),
    ), unused.counts


def _replay_draw(
    prepared: _PreparedFamily, hypothesis: _QuasimodoId, draw: _SidePlans
) -> _DrawReplay:
    replay = _replay_controls(prepared.detection, draw.long + draw.short, prepared.x1)
    trades = replay.sim.trades
    _validate_trade_returns(
        prepared.detection.candles, hypothesis, "Baseline B ×1", trades
    )
    return _DrawReplay(
        _credited_ids(replay.placements, prepared.window),
        _sample_score(trades, prepared.dates),
    )


def _replicate(
    prepared: _PreparedFamily,
    hypothesis: _QuasimodoId,
    rng: Generator,
    pool: _SidePlans,
    requested: _SideCounts,
) -> _Attempt:
    draw = _draw(rng, pool, requested)
    first = _replay_draw(prepared, hypothesis, draw)
    if first.counts == requested:
        return _Attempt(draw, first.score, False)
    replacement, available = _replenish(rng, pool, draw, first.credited)
    if replacement is None:
        exhausted = _Shortage("replenishment_capacity", first.counts, available)
        return _Attempt(draw, None, False, exhausted)
    second = _replay_draw(prepared, hypothesis, replacement)
    shortage = (
        None
        if second.counts == requested
        else _Shortage("replay", second.counts, available)
    )
    return _Attempt(replacement, second.score, True, shortage)


def _baseline(
    prepared: _PreparedFamily,
    hypothesis: _QuasimodoId,
    pool: _SidePlans,
    primary: _PrimarySample,
    root_seed: int,
) -> tuple[Batch2BaselineEvidence, _BaselineDiagnostics]:
    requested, score = primary.requested, primary.score
    diagnostics = _BaselineDiagnostics(requested, pool.counts, (), 0)
    if score is None:
        return Batch2BaselineEvidence(0, 0, inconclusive=True), diagnostics
    if requested == (0, 0):
        raise ValueError(f"{hypothesis}: scored trade without an eligible placement")
    if _short_of(pool.counts, requested):
        return Batch2BaselineEvidence(0, 0, blocked=True), replace(
            diagnostics, shortage=_Shortage("pool", (0, 0), pool.counts)
        )

    completed: list[_CompletedDraw] = []
    shortage = None
    count = replenishments = 0
    for index, seed in enumerate(SeedSequence(root_seed).spawn(_BASELINE_REPLICATES)):
        attempt = _replicate(prepared, hypothesis, default_rng(seed), pool, requested)
        replenishments += attempt.replenished
        if attempt.shortage is not None:
            shortage = replace(attempt.shortage, child=index)
            break
        replay_score = inf if attempt.score is None else attempt.score
        count += replay_score >= score
        completed.append(
            _CompletedDraw(
                _plan_ids(attempt.draw.long),
                _plan_ids(attempt.draw.short),
                attempt.replenished,
            )
        )
    return Batch2BaselineEvidence(
        count, len(completed), blocked=shortage is not None
    ), replace(
        diagnostics,
        completed=tuple(completed),
        replenishment_passes=replenishments,
        shortage=shortage,
    )


def _fills(sim: SimResult[CardIntent]) -> Iterator[_Fill]:
    for trade in sim.trades:
        yield _Fill(
            trade.fill_bar,
            trade.intent.direction,
            trade.entry_price,
            trade.initial_stop,
        )
    for position in sim.open_at_end:
        yield _Fill(
            position.fill_bar,
            position.intent.direction,
            position.entry_price,
            position.stop_loss,
        )


def _race_outcome(prepared: _PreparedFamily, fill: _Fill) -> _Outcome:
    detection = prepared.detection
    candles = detection.candles
    stop_row = fill.bar + _RACE_ROWS
    if stop_row > len(candles.ts):
        return "excluded"
    digits = prepared.x1.digits
    assert digits is not None
    target = round_order_level(
        fill.entry + (fill.entry - fill.stop),
        digits=digits,
        direction=fill.side,
        role="target",
    )
    for row in range(fill.bar, stop_row):
        bar = _Bar(
            row,
            float(candles.open[row]),
            float(candles.high[row]),
            float(candles.low[row]),
            float(candles.close[row]),
            float(detection.atr_values[row]),
            prepared.x1.costs.spread_at(row),
        ).card_quote(digits, ask=fill.side == "short")
        favorable = bar.favorable_touch(fill.side, target, digits)
        if bar.adverse_touch(fill.side, fill.stop, digits):
            return "s5" if favorable else "failure"
        if favorable:
            return "success"
    return "failure"


def _race_population(
    prepared: _PreparedFamily, sim: SimResult[CardIntent]
) -> BookClaimPopulation:
    outcomes: dict[Direction, list[_Outcome]] = {"long": [], "short": []}
    for fill in _fills(sim):
        if prepared.window.contains(fill.bar):
            outcomes[fill.side].append(_race_outcome(prepared, fill))
    return BookClaimPopulation(_counts(outcomes["long"]), _counts(outcomes["short"]))


def _hold_break(
    pattern: QuasimodoPattern, prices: _Prices
) -> tuple[_BreakKind, int] | None:
    completion = pattern.completion
    if completion is None:
        return None
    b = completion.bar
    if completion.clean is True:
        return "single", b
    level = pattern.flip_level if pattern.side == "short" else -pattern.flip_level
    if prices.open[b] <= level or prices.close[b] < level:
        return None
    s = _first_true(prices.close[b + 1 : b + _ZONE_LIFE + 1] < level, b + 1)
    return None if s is None else ("multi", s)


def _hold_return(
    detection: QuasimodoDetection,
    pattern: QuasimodoPattern,
    prices: _Prices,
    break_row: int,
) -> int | None:
    completion, cluster = pattern.completion, pattern.cluster
    assert (
        completion is not None
        and cluster is not None
        and cluster.strength_bar is not None
    )
    ready = max(pattern.card_id, cluster.strength_bar, break_row)
    e = completion.bar + _ZONE_LIFE
    broken = pattern.structure_break_bar
    if ready >= e or (broken is not None and broken < ready):
        return None
    level = pattern.flip_level if pattern.side == "short" else -pattern.flip_level
    if (prices.high[break_row + 1 : ready + 1] >= level).any() or _cancelled(
        detection, pattern, ready, flip=True
    ):
        return None
    for row in range(ready + 1, min(e + 1, len(prices.close))):
        if prices.high[row] >= level:
            return row
        if _cancelled(detection, pattern, row, flip=True):
            return None
    return None


def _hold_case(
    prepared: _PreparedFamily, pattern: QuasimodoPattern, prices: _Prices
) -> tuple[_BreakKind, _Outcome] | None:
    cluster = pattern.cluster
    if (
        cluster is None
        or cluster.width_valid is not True
        or cluster.strength != "strong"
        or cluster.strength_bar is None
    ):
        return None
    breakout = _hold_break(pattern, prices)
    if breakout is None:
        return None
    kind, break_row = breakout
    row = _hold_return(prepared.detection, pattern, prices, break_row)
    if row is None or not prepared.window.contains(row):
        return None
    stop = row + _HOLD_ROWS
    if stop > len(prices.close):
        return kind, "excluded"
    level = pattern.flip_level if pattern.side == "short" else -pattern.flip_level
    return kind, "success" if (prices.close[row:stop] < level).any() else "failure"


def _share_status(
    primary: BookClaimPopulation, control: BookClaimPopulation
) -> VerdictStatus:
    status = _claim_status(primary.pooled, control.pooled)
    assert status in ("pass", "fail", "inconclusive")
    return status


def _hold_population(prepared: _PreparedFamily) -> _FlipHold:
    prices = _sell_prices(prepared.detection.candles)
    outcomes: dict[tuple[_BreakKind, Direction], list[_Outcome]] = {
        (kind, side): [] for kind in _BREAK_KINDS for side in _SIDES
    }
    for pattern in prepared.detection.patterns:
        if case := _hold_case(prepared, pattern, prices[pattern.side]):
            kind, outcome = case
            outcomes[kind, pattern.side].append(outcome)
    single = BookClaimPopulation(
        _counts(outcomes["single", "long"]), _counts(outcomes["single", "short"])
    )
    multi = BookClaimPopulation(
        _counts(outcomes["multi", "long"]), _counts(outcomes["multi", "short"])
    )
    return _FlipHold(single, multi, _share_status(single, multi))


def _claim_populations(
    prepared: _PreparedFamily, primary: dict[_QuasimodoId, _PrimaryRuns]
) -> _ClaimPopulations:
    detection, config = prepared.detection, prepared.x1
    strong = run_quasimodo(
        detection.candles, detection, hypothesis="base", config=config
    )
    weak = _run_weak_base(detection, config)
    cluster_free = _replay_controls(
        detection, _control_plans(detection, "base"), config
    )
    return _ClaimPopulations(
        _race_population(prepared, strong.sim),
        _race_population(prepared, weak),
        _race_population(prepared, cluster_free.sim),
        _race_population(prepared, primary[_COMPLETE].x1.sim),
        _race_population(prepared, primary[_PRIOR_HIGHS].x1.sim),
        _hold_population(prepared),
    )


def _claim_part(
    name: str,
    primary: BookClaimPopulation,
    control: BookClaimPopulation,
    *,
    report_only: bool = False,
) -> Batch2BookClaimPart:
    status = _share_status(primary, control)
    evidence: tuple[tuple[str, int | str], ...] = (
        ("primary_long_cases", primary.long.cases),
        ("primary_short_cases", primary.short.cases),
        ("control_long_cases", control.long.cases),
        ("control_short_cases", control.short.cases),
    )
    if report_only:
        return Batch2BookClaimPart(
            name, "report_only", (*evidence, ("comparison_status", status))
        )
    return Batch2BookClaimPart(name, status, evidence)


def _book_claims_by_id(claims: _ClaimPopulations) -> dict[_QuasimodoId, _BookClaim]:
    deciding = (
        _claim_part("strong_vs_weak", claims.strong, claims.weak),
        _claim_part("strong_vs_baseline_b", claims.strong, claims.cluster_free),
    )
    return {
        _COMPLETE: (
            *deciding,
            _claim_part("c_vs_base", claims.complete, claims.strong, report_only=True),
        ),
        _FLIP: "not_applicable",
        _PRIOR_HIGHS: (
            *deciding,
            _claim_part(
                "d_vs_c", claims.prior_highs, claims.complete, report_only=True
            ),
        ),
        _FAKEOUT_BREAK: deciding,
    }


def _card_input(
    prepared: _PreparedFamily, primary: _PrimaryRuns, claim: _BookClaim, root_seed: int
) -> tuple[Batch2VerdictInput, _CardEvidence]:
    hypothesis = primary.hypothesis_id
    x1, x2 = _primary_placements(primary.x1), _primary_placements(primary.x2)
    pool = _draw_pool(_control_plans(prepared.detection, hypothesis), prepared.window)
    baseline, diagnostics = _baseline(
        prepared, hypothesis, pool, _primary_sample(prepared, primary, x1), root_seed
    )
    item = Batch2VerdictInput(
        hypothesis_id=hypothesis,
        cost_x1=primary.x1.sim.trades,
        cost_x2=primary.x2.sim.trades,
        baseline=baseline,
        book_claim=claim,
    )
    _book_claim_status(item)
    return item, _CardEvidence(hypothesis, x1, x2, diagnostics)


def build_batch2_quasimodo_inputs(
    candles: Candles, *, root_seed: int
) -> Batch2QuasimodoFamily:
    """Build the four Quasimodo verdict inputs on full raw-bid execution H1.

    Supply chronological Candles with feed labels and an explicit nonnegative
    integer root seed. Each hypothesis uses an independent child stream from
    that root. Raise ValueError for invalid clocks, prices, seed or evidence.
    """
    if type(root_seed) is not int or root_seed < 0:
        raise ValueError(f"root_seed must be a nonnegative integer, got {root_seed!r}")
    if not len(candles.ts):
        raise ValueError("Quasimodo verdict inputs require at least one H1 bar")
    prepared = _prepare_family(candles)
    primary = {
        hypothesis: _primary_runs(prepared, hypothesis) for hypothesis in _HYPOTHESES
    }
    claims = _claim_populations(prepared, primary)
    by_id = _book_claims_by_id(claims)
    assembled = tuple(
        _card_input(prepared, primary[hypothesis], by_id[hypothesis], root_seed)
        for hypothesis in _HYPOTHESES
    )
    return Batch2QuasimodoFamily(
        tuple(item for item, _ in assembled),
        tuple(card for _, card in assembled),
        claims,
        root_seed,
    )
