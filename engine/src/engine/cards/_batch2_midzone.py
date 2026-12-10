"""Build the H-046@R12 input for the fixed batch-2 verdict family."""

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import isfinite
from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.random import Generator, SeedSequence, default_rng
from numpy.typing import NDArray

from engine.cards._batch2_placement import (
    _SIDES,
    _credited_ids,
    _Placement,
    _placement_ledger,
    _PlacementOrigin,
    _PlacementWindow,
)
from engine.cards._batch2_quasimodo import _sample_score, _share_status
from engine.cards._batch2_sample import _validate_trade_returns
from engine.cards._batch2_verdict import (
    _BASELINE_REPLICATES,
    Batch2BaselineEvidence,
    Batch2BookClaimPart,
    Batch2VerdictInput,
)
from engine.cards._book_claims import BookClaimPopulation, _counts
from engine.cards._midzone_policy import (
    _LIFE_ROWS,
    _STOP_ATR,
    _TERMINAL_EVENTS,
    _initial_order,
    _zone,
)
from engine.cards._resting_target import _replace_improved_target
from engine.cards._run import _RISK_FRACTION, card_costs, card_sim_config
from engine.cards._swing import DOWN, UNDEFINED, UP, swing_series
from engine.cards.live_zones import (
    ZoneCandidate,
    filter_live_zones,
    first_touch_end_bar,
)
from engine.cards.midzone import (
    MidzoneDetection,
    MidzoneObservation,
    MidzoneRecord,
    MidzoneRun,
    detect_midzone,
    run_midzone,
)
from engine.clock import build_h4
from engine.cost_stress import stressed_costs
from engine.data import Candles
from engine.indicators import FloatArray
from engine.sim import (
    CardIntent,
    Direction,
    OrderEvent,
    ReplaceOrder,
    SimConfig,
    SimResult,
    run_policy,
)
from engine.sim.simulator import _Bar, _Simulation

_HYPOTHESIS = "H-046@R12"
_ROOT_SEED = 2026
_ANCHOR_ROWS = 12
_MAX_ATTEMPTS = 100
_RACE_ROWS = 200
_CENT_SCALE = 100
_SIDE_STATE: Mapping[Direction, int] = {"long": UP, "short": DOWN}

type _Rows = NDArray[np.intp]
type _LiveZones = Mapping[int, Sequence[ZoneCandidate]]
type _SideCredits = tuple[frozenset[int], frozenset[int]]
type _KnownStrength = Literal["strong", "weak"]
type _TrendGroup = Literal["with_trend", "counter_trend", "unclassified"]
type _RaceOutcome = Literal["success", "failure", "s5", "excluded"]


@dataclass(frozen=True, slots=True)
class _Execution:
    detection: MidzoneDetection
    dates: NDArray[np.datetime64]
    window: _PlacementWindow
    config: SimConfig

    @property
    def candles(self) -> Candles:
        return self.detection.candles

    def quote(self, row: int, *, ask: bool) -> _Bar:
        candles = self.candles
        digits = self.config.digits
        assert digits is not None
        return _Bar(
            row,
            float(candles.open[row]),
            float(candles.high[row]),
            float(candles.low[row]),
            float(candles.close[row]),
            float(self.detection.atr_values[row]),
            self.config.costs.spread_at(row),
        ).card_quote(digits, ask=ask)


def _primary_placements(run: MidzoneRun) -> tuple[_Placement, ...]:
    sources = {}
    for record in run.records:
        if record.placement is None:
            continue
        pair = record.observation.pair
        origin = record.observation.leg_in.origin_bar
        assert origin is not None
        sources[record.placement.intent_index] = _PlacementOrigin(
            pair.c2_bar, pair.side, origin
        )
    try:
        return _placement_ledger(run.sim, sources)
    except (KeyError, AssertionError, ValueError) as error:
        raise ValueError(
            f"{_HYPOTHESIS}: inconsistent primary placement ledger"
        ) from error


def _require_fill_links(
    execution: _Execution, run: MidzoneRun, placements: Sequence[_Placement]
) -> None:
    eligible = {
        item.setup_id: (item.fill_bar, item.origin.side)
        for item in placements
        if execution.window.contains(item.credit_bar)
    }
    for trade in run.sim.trades:
        if not execution.window.contains(trade.fill_bar):
            continue
        setup_id = trade.setup_id
        if setup_id is None or eligible.get(setup_id) != (
            trade.fill_bar,
            trade.intent.direction,
        ):
            raise ValueError(
                f"{_HYPOTHESIS}: fill at row {trade.fill_bar} has no eligible "
                f"original placement for setup {trade.setup_id}"
            )


def _primary_live_zones(run: MidzoneRun, length: int) -> _LiveZones:
    live: dict[int, list[ZoneCandidate]] = defaultdict(list)
    for record in run.records:
        if record.placement is None:
            continue
        zone = _zone(record.observation)
        stop = length if record.end_bar is None else record.end_bar
        for row in range(zone.form_bar, stop):
            live[row].append(zone)
    return live


@dataclass(frozen=True, slots=True)
class _Profile:
    card_id: int
    side: Direction
    offset_atr: float
    width_atr: float
    leg_atr: float


def _profile(record: MidzoneRecord, placement: _Placement) -> _Profile:
    pair, leg, follow = (
        record.observation.pair,
        record.observation.leg_in,
        record.observation.follow,
    )
    assert follow is not None and follow.atr is not None
    assert leg.high is not None and leg.low is not None
    assert follow.bar == placement.submission_bar
    if pair.side == "short":
        offset, swing = pair.bottom - follow.close, leg.high - follow.low
    else:
        offset, swing = follow.close - pair.top, follow.high - leg.low
    d = offset / follow.atr
    width = (pair.top - pair.bottom) / follow.atr
    leg_atr = swing / follow.atr
    if width < 0 or not all(map(isfinite, (d, width, leg_atr))):
        raise ValueError(f"{_HYPOTHESIS}: invalid control profile at c2={pair.c2_bar}")
    return _Profile(pair.c2_bar, pair.side, d, width, leg_atr)


def _credited_profiles(
    placements: Sequence[_Placement], run: MidzoneRun, window: _PlacementWindow
) -> tuple[_Profile, ...]:
    records = {record.observation.pair.c2_bar: record for record in run.records}
    credited = (item for item in placements if window.contains(item.credit_bar))
    ordered = sorted(credited, key=lambda item: (item.origin.side, item.origin.card_id))
    return tuple(_profile(records[item.origin.card_id], item) for item in ordered)


@dataclass(frozen=True, slots=True)
class _SideAnchors:
    rows: _Rows
    far_edges: FloatArray
    leg_sizes: FloatArray


def _side_anchors(execution: _Execution) -> dict[Direction, _SideAnchors]:
    candles, atr_values = execution.candles, execution.detection.atr_values
    states = swing_series(candles.high, candles.low, candles.close).state
    window = execution.window
    # With ordered ET dates, these limits select exactly the observed spans
    # [s, s + life] that intersect W and still have a possible fill row.
    first = max(_ANCHOR_ROWS - 1, window.first - _LIFE_ROWS)
    stop = min(len(candles.ts) - 1, window.stop)
    rows = (
        np.arange(first, stop, dtype=np.intp)
        if window.first < window.stop
        else np.empty(0, dtype=np.intp)
    )
    value = atr_values[rows]
    rows = rows[
        np.isfinite(value) & (value > 0) & (candles.high[rows] > candles.low[rows])
    ]
    return {
        side: _anchor_extrema(candles, rows[states[rows] == _SIDE_STATE[side]], side)
        for side in _SIDES
    }


def _anchor_extrema(candles: Candles, rows: _Rows, side: Direction) -> _SideAnchors:
    if not len(rows):
        return _SideAnchors(rows, np.empty(0), np.empty(0))
    indices = rows - (_ANCHOR_ROWS - 1)
    if side == "short":
        far_edges = sliding_window_view(candles.high, _ANCHOR_ROWS).max(axis=1)[indices]
        sizes = far_edges - candles.low[rows]
    else:
        far_edges = sliding_window_view(candles.low, _ANCHOR_ROWS).min(axis=1)[indices]
        sizes = candles.high[rows] - far_edges
    return _SideAnchors(rows, far_edges, sizes)


@dataclass(frozen=True, slots=True)
class _MatchedAnchors:
    profile: _Profile
    rows: _Rows
    far_edges: FloatArray


def _match_anchors(
    profile: _Profile, anchors: _SideAnchors, atr_values: FloatArray
) -> _MatchedAnchors:
    eligible = anchors.leg_sizes >= profile.leg_atr * atr_values[anchors.rows]
    return _MatchedAnchors(profile, anchors.rows[eligible], anchors.far_edges[eligible])


def _raw_band(
    profile: _Profile, close: float, atr_value: float, far_edge: float
) -> tuple[float, float] | None:
    if profile.side == "short":
        bottom = close + profile.offset_atr * atr_value
        top = bottom + profile.width_atr * atr_value
        inside = top < far_edge
    else:
        top = close - profile.offset_atr * atr_value
        bottom = top - profile.width_atr * atr_value
        inside = bottom > far_edge
    if not inside or not (isfinite(bottom) and isfinite(top) and bottom <= top):
        return None
    return bottom, top


def _clears_primary(
    band: tuple[float, float], atr_value: float, zones: Sequence[ZoneCandidate]
) -> bool:
    bottom, top = band
    return all(
        max(zone.bottom - top, bottom - zone.top, 0.0) >= atr_value for zone in zones
    )


def _control_intent(
    candles: Candles, zone: ZoneCandidate, atr_value: float
) -> CardIntent | None:
    row = zone.form_bar
    buffer = _STOP_ATR * atr_value
    if zone.side == "short":
        entry, stop, target = zone.bottom, zone.top + buffer, float(candles.low[row])
        risk, reward = stop - entry, entry - target
    else:
        entry, stop, target = zone.top, zone.bottom - buffer, float(candles.high[row])
        risk, reward = entry - stop, target - entry
    if not (isfinite(risk) and risk > 0 and isfinite(reward) and reward > 0):
        return None
    return CardIntent(
        row,
        zone.side,
        "limit",
        entry,
        stop,
        _RISK_FRACTION,
        target_price=target,
        pending_bars=_LIFE_ROWS,
    )


@dataclass(frozen=True, slots=True)
class _ControlPlan:
    zone: ZoneCandidate
    intent: CardIntent


def _control_plan(
    execution: _Execution,
    profile: _Profile,
    row: int,
    far_edge: float,
    live: _LiveZones,
) -> _ControlPlan | None:
    candles = execution.candles
    value = float(execution.detection.atr_values[row])
    band = _raw_band(profile, float(candles.close[row]), value, far_edge)
    if band is None or not _clears_primary(band, value, live.get(row, ())):
        return None
    zone = ZoneCandidate(
        bottom=band[0],
        top=band[1],
        side=profile.side,
        form_bar=row,
        origin_bar=row - (_ANCHOR_ROWS - 1),
        setup_id=profile.card_id,
    )
    intent = _control_intent(candles, zone, value)
    return _ControlPlan(zone, intent) if intent is not None else None


@dataclass(frozen=True, slots=True)
class _DrawState:
    rng: Generator
    used: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class _Draw:
    plan: _ControlPlan | None
    attempts: int


def _draw_control(
    execution: _Execution,
    pool: _MatchedAnchors,
    live: _LiveZones,
    state: _DrawState,
    attempts: int = 0,
) -> _Draw:
    remaining = np.flatnonzero(~state.used[pool.rows])
    available = len(remaining)
    while available and attempts < _MAX_ATTEMPTS:
        index = int(state.rng.integers(available))
        offset = int(remaining[index])
        row = int(pool.rows[offset])
        state.used[row] = True
        # Swap with the last available draw so retries remain uniform without
        # scanning the eligible rows again. The next profile starts in row order.
        available -= 1
        remaining[index] = remaining[available]
        attempts += 1
        plan = _control_plan(
            execution, pool.profile, row, float(pool.far_edges[offset]), live
        )
        if plan is not None:
            return _Draw(plan, attempts)
    return _Draw(None, attempts)


@dataclass(slots=True)
class _RestingControl:
    plan: _ControlPlan
    target: float


class _ControlPolicy:
    def __init__(self, candles: Candles, plans: Sequence[_ControlPlan]) -> None:
        self.candles = candles
        self.formations: dict[int, list[_ControlPlan]] = defaultdict(list)
        for plan in plans:
            self.formations[plan.zone.form_bar].append(plan)
        self.submissions: list[_ControlPlan] = []
        self.resting: dict[int, _RestingControl] = {}

    def _consume(self, events: Sequence[OrderEvent]) -> None:
        for event in events:
            if event.kind == "placed":
                plan = self.submissions[event.intent_index]
                target = plan.intent.target_price
                assert target is not None and event.setup_id is not None
                self.resting[event.setup_id] = _RestingControl(plan, target)
            elif event.kind in _TERMINAL_EVENTS:
                assert event.setup_id is not None
                self.resting.pop(event.setup_id, None)

    def _replacements(self, row: int) -> list[ReplaceOrder]:
        actions = []
        for setup_id, resting in self.resting.items():
            action = _replace_improved_target(
                self.candles, row, setup_id, resting.plan.intent, resting.target
            )
            if action is not None:
                assert action.target_price is not None
                resting.target = action.target_price
                actions.append(action)
        return actions

    def _admit(self, plans: Sequence[_ControlPlan]) -> list[CardIntent]:
        by_id = {plan.zone.setup_id: plan for plan in plans}
        formed = filter_live_zones(
            (
                *(item.plan.zone for item in self.resting.values()),
                *(p.zone for p in plans),
            )
        )
        submitted = [by_id[zone.setup_id] for zone in formed if zone.setup_id in by_id]
        self.submissions.extend(submitted)
        return [plan.intent for plan in submitted]

    def on_bar(
        self, row: int, events: Sequence[OrderEvent]
    ) -> Sequence[CardIntent | ReplaceOrder]:
        """Retire observed terminals, then update and submit close actions."""
        self._consume(events)
        plans = self.formations.get(row)
        if not self.resting and plans is None:
            return ()
        updates = self._replacements(row)
        return [*updates, *self._admit(plans)] if plans is not None else updates


@dataclass(frozen=True, slots=True)
class _ControlReplay:
    sim: SimResult[CardIntent]
    placements: tuple[_Placement, ...]
    credits: _SideCredits


def _replay_controls(
    execution: _Execution, plans: Sequence[_ControlPlan]
) -> _ControlReplay:
    policy = _ControlPolicy(execution.candles, plans)
    sim = run_policy(
        execution.candles, policy, execution.detection.atr_values, execution.config
    )
    sources = {
        index: _PlacementOrigin(
            plan.zone.setup_id, plan.zone.side, plan.zone.origin_bar
        )
        for index, plan in enumerate(policy.submissions)
    }
    placements = _placement_ledger(sim, sources)
    if len({item.origin.card_id for item in placements}) != len(placements):
        raise ValueError(f"{_HYPOTHESIS}: repeated matched order in a control replay")
    _validate_trade_returns(execution.candles, _HYPOTHESIS, "×1 control", sim.trades)
    return _ControlReplay(sim, placements, _credited_ids(placements, execution.window))


def _replay_draws(execution: _Execution, draws: Sequence[_Draw]) -> _ControlReplay:
    return _replay_controls(
        execution, tuple(draw.plan for draw in draws if draw.plan is not None)
    )


def _requested_credits(
    pools: Sequence[_MatchedAnchors], side: Direction
) -> frozenset[int]:
    return frozenset(
        pool.profile.card_id for pool in pools if pool.profile.side == side
    )


def _replica(
    execution: _Execution,
    pools: Sequence[_MatchedAnchors],
    live: _LiveZones,
    rng: Generator,
) -> _ControlReplay | None:
    requested = (_requested_credits(pools, "long"), _requested_credits(pools, "short"))
    state = _DrawState(rng, np.zeros(len(execution.candles.ts), dtype=np.bool_))
    draws = tuple(_draw_control(execution, pool, live, state) for pool in pools)
    replay = _replay_draws(execution, draws)
    if any(draw.plan is None for draw in draws):
        return None
    if replay.credits == requested:
        return replay
    credited = replay.credits[0] | replay.credits[1]
    amended = tuple(
        draw
        if pool.profile.card_id in credited
        else _draw_control(execution, pool, live, state, draw.attempts)
        for pool, draw in zip(pools, draws, strict=True)
    )
    replay = _replay_draws(execution, amended)
    return replay if replay.credits == requested else None


def _baseline(
    execution: _Execution, primary: MidzoneRun, placements: Sequence[_Placement]
) -> Batch2BaselineEvidence:
    score = _sample_score(primary.sim.trades, execution.dates)
    if score is None:
        return Batch2BaselineEvidence(0, 0, inconclusive=True)
    anchors = _side_anchors(execution)
    pools = tuple(
        _match_anchors(profile, anchors[profile.side], execution.detection.atr_values)
        for profile in _credited_profiles(placements, primary, execution.window)
    )
    live = _primary_live_zones(primary, len(execution.candles.ts))
    count = 0
    for completed, child in enumerate(
        SeedSequence(_ROOT_SEED).spawn(_BASELINE_REPLICATES)
    ):
        replay = _replica(execution, pools, live, default_rng(child))
        if replay is None:
            return Batch2BaselineEvidence(count, completed, blocked=True)
        replay_score = _sample_score(replay.sim.trades, execution.dates)
        if replay_score is None or replay_score >= score:
            count += 1
    return Batch2BaselineEvidence(count, _BASELINE_REPLICATES)


@dataclass(frozen=True, slots=True)
class _ClaimZone:
    zone: ZoneCandidate
    intent: CardIntent
    touch: int | None
    trend: int


def _eligible_follow(observation: MidzoneObservation, strength: _KnownStrength) -> bool:
    follow = observation.follow
    return (
        observation.leg_in.valid is True
        and observation.c2_marubozu is True
        and observation.width_valid is True
        and follow is not None
        and follow.strength == strength
        and follow.atr is not None
        and isfinite(follow.atr)
        and follow.atr > 0
    )


def _claim_zones(
    execution: _Execution, strength: _KnownStrength
) -> dict[int, _ClaimZone]:
    length = len(execution.candles.ts)
    zones = {}
    for observation in execution.detection.observations:
        if not _eligible_follow(observation, strength):
            continue
        intent = _initial_order(observation, length)
        if not isinstance(intent, CardIntent):
            continue
        follow = observation.follow
        assert follow is not None
        zone = _zone(observation)
        touch = first_touch_end_bar(execution.candles, intent, execution.config)
        expiry = zone.form_bar + _LIFE_ROWS
        end = touch if touch is not None else (expiry if expiry < length else None)
        zones[zone.setup_id] = _ClaimZone(
            replace(zone, end_bar=end), intent, touch, follow.trend
        )
    return zones


@dataclass(frozen=True, slots=True)
class _ClaimFill:
    row: int
    side: Direction
    entry: float
    stop: float
    trend: int


def _intent_at_touch(candles: Candles, intent: CardIntent, touch: int) -> CardIntent:
    target = intent.target_price
    assert target is not None
    wait = slice(intent.bar + 1, touch)
    if wait.start == wait.stop:
        return intent
    # For a singleton order only the last strict improvement matters. The
    # fill row's extreme is invisible until after the first touch.
    if intent.direction == "short":
        target = min(target, float(candles.low[wait].min()))
    else:
        target = max(target, float(candles.high[wait].max()))
    return replace(intent, target_price=target)


def _first_valid_fill(execution: _Execution, case: _ClaimZone) -> _ClaimFill | None:
    row = case.touch
    if row is None:
        return None
    intent = _intent_at_touch(execution.candles, case.intent, row)
    simulator = _Simulation[CardIntent](execution.config)
    order = simulator._build_card_order(intent, 0, 0)
    entry = order.entry_level
    assert entry is not None
    quote = execution.quote(row, ask=intent.direction == "long")
    if not simulator._fill(order, quote, entry):
        return None
    return _ClaimFill(row, intent.direction, entry, order.stop, case.trend)


def _cohort_fills(
    execution: _Execution, strength: _KnownStrength
) -> Iterator[_ClaimFill]:
    candidates = _claim_zones(execution, strength)
    for zone in filter_live_zones(case.zone for case in candidates.values()):
        fill = _first_valid_fill(execution, candidates[zone.setup_id])
        if fill is not None:
            yield fill


def _trend_group(fill: _ClaimFill) -> _TrendGroup:
    if fill.trend == UNDEFINED:
        return "unclassified"
    return "with_trend" if fill.trend == _SIDE_STATE[fill.side] else "counter_trend"


def _race_outcome(execution: _Execution, fill: _ClaimFill) -> _RaceOutcome:
    end = fill.row + _RACE_ROWS
    if end > len(execution.candles.ts):
        return "excluded"
    entry_ticks = round(Fraction(fill.entry) * _CENT_SCALE)
    stop_ticks = round(Fraction(fill.stop) * _CENT_SCALE)
    target = float(Fraction(2 * entry_ticks - stop_ticks, _CENT_SCALE))
    digits = execution.config.digits
    assert digits is not None
    for row in range(fill.row, end):
        quote = execution.quote(row, ask=fill.side == "short")
        favorable = quote.favorable_touch(fill.side, target, digits)
        if quote.adverse_touch(fill.side, fill.stop, digits):
            return "s5" if favorable else "failure"
        if favorable:
            return "success"
    return "failure"


@dataclass(frozen=True, slots=True)
class _ClaimCensus:
    with_trend: BookClaimPopulation
    counter_trend: BookClaimPopulation
    unclassified: BookClaimPopulation


def _claim_census(execution: _Execution, strength: _KnownStrength) -> _ClaimCensus:
    outcomes: dict[tuple[_TrendGroup, Direction], list[_RaceOutcome]] = defaultdict(
        list
    )
    for fill in _cohort_fills(execution, strength):
        if execution.window.contains(fill.row):
            outcomes[_trend_group(fill), fill.side].append(
                _race_outcome(execution, fill)
            )

    def population(group: _TrendGroup) -> BookClaimPopulation:
        return BookClaimPopulation(
            _counts(outcomes[group, "long"]), _counts(outcomes[group, "short"])
        )

    return _ClaimCensus(
        population("with_trend"),
        population("counter_trend"),
        population("unclassified"),
    )


def _population_evidence(
    name: str, population: BookClaimPopulation
) -> Iterator[tuple[str, int]]:
    for side, totals in (("long", population.long), ("short", population.short)):
        yield f"{name}_{side}_cases", totals.cases
        yield f"{name}_{side}_s5", totals.s5
        yield f"{name}_{side}_excluded_past_end", totals.excluded_past_end


def _claim_part(
    name: str,
    first: tuple[str, BookClaimPopulation],
    second: tuple[str, BookClaimPopulation],
    *extra: tuple[str, BookClaimPopulation],
) -> Batch2BookClaimPart:
    evidence = tuple(
        item
        for group in (first, second, *extra)
        for item in _population_evidence(*group)
    )
    return Batch2BookClaimPart(name, _share_status(first[1], second[1]), evidence)


def _book_claims(
    execution: _Execution,
) -> tuple[Batch2BookClaimPart, Batch2BookClaimPart]:
    strong = _claim_census(execution, "strong")
    weak = _claim_census(execution, "weak")
    return (
        _claim_part(
            "with_trend_vs_counter_trend",
            ("with_trend", strong.with_trend),
            ("counter_trend", strong.counter_trend),
            ("strong_unclassified", strong.unclassified),
        ),
        _claim_part(
            "strong_vs_weak_with_trend",
            ("strong", strong.with_trend),
            ("weak", weak.with_trend),
            ("strong_unclassified", strong.unclassified),
            ("weak_unclassified", weak.unclassified),
        ),
    )


def build_batch2_midzone_input(candles: Candles) -> Batch2VerdictInput:
    """Build the H-046@R12 verdict input on full chronological raw bid H1.

    Candles use feed bar-open labels and prices in quote units. The returned
    input carries both costs' closed trades, ×1 Baseline B and two ×1 claim
    parts. Raise ValueError for invalid candles, clock, fills or ledger.
    """
    if not len(candles.ts):
        raise ValueError(f"{_HYPOTHESIS}: verdict input requires at least one H1 bar")
    detection = detect_midzone(candles)
    dates = build_h4(candles).session_dates
    costs = card_costs(candles, dates)
    execution = _Execution(
        detection, dates, _PlacementWindow.from_dates(dates), card_sim_config(costs)
    )
    primary = run_midzone(candles, detection, config=execution.config)
    stress = run_midzone(
        candles, detection, config=card_sim_config(stressed_costs(costs))
    )
    _validate_trade_returns(candles, _HYPOTHESIS, "×1", primary.sim.trades)
    _validate_trade_returns(candles, _HYPOTHESIS, "×2", stress.sim.trades)
    placements = _primary_placements(primary)
    _require_fill_links(execution, primary, placements)
    _require_fill_links(execution, stress, _primary_placements(stress))
    return Batch2VerdictInput(
        hypothesis_id=_HYPOTHESIS,
        cost_x1=primary.sim.trades,
        baseline=_baseline(execution, primary, placements),
        book_claim=_book_claims(execution),
        cost_x2=stress.sim.trades,
    )
