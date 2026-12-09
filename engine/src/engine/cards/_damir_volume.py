"""H-055V volume observations and close-time participation policy."""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from operator import gt, lt

from engine.cards._damir_retest_evidence import (
    DamirRetestRecord,
    DamirStaticVolume,
    DamirVolumeCancel,
    DamirVolumeEnd,
    DamirVolumeEpisodeEnd,
    DamirVolumeGate,
    DamirVolumeGateStatus,
    DamirVolumeRecord,
    DamirVolumeTerminal,
)
from engine.cards.inputs import _VOLUME_WINDOW, PreparedVolumeSeries, volume_ma20
from engine.data import Candles
from engine.sim import CancelOrder, CardIntent, OrderEvent

_LEG_VOLUME_ROWS = 10
_VOLUME_LABEL = "tick volume, single MT4 feed, broker unknown"


class _VolumeInputs:
    def __init__(self, candles: Candles) -> None:
        if candles.volume_kind != "tick":
            raise ValueError(
                f"H-055V@R12 requires tick volume, got {candles.volume_kind!r}"
            )
        self.raw = candles.volume
        self.prepared = PreparedVolumeSeries(self.raw)
        self.ma20 = volume_ma20(self.raw)

    def _gate(
        self,
        first: int,
        close: int,
        value: float | None,
        compare: Callable[[float, float], bool],
    ) -> DamirVolumeGate:
        ma20 = float(self.ma20[close])
        status: DamirVolumeGateStatus
        if not isfinite(ma20):
            return DamirVolumeGate(first, close, value, None, "ma20_unavailable")
        if value is None:
            status = "mean_unavailable"
        else:
            status = "passed" if compare(value, ma20) else "comparison_failed"
        return DamirVolumeGate(first, close, value, ma20, status)

    def _mean_gate(
        self, first: int, close: int, compare: Callable[[float, float], bool]
    ) -> DamirVolumeGate:
        value = self.prepared.spike_excluded_mean(first, close)
        return self._gate(first, close, value, compare)

    def static(self, price: DamirRetestRecord) -> DamirStaticVolume:
        """Return the three static gate witnesses in ticks for one admitted box."""
        a = price.box.origin_bar
        start = a - _LEG_VOLUME_ROWS + 1
        k = price.first_break.bar if price.first_break is not None else None
        return DamirStaticVolume(
            self._mean_gate(start, a, gt),
            self._mean_gate(a, price.box.form_bar, lt),
            self._gate(k, k, float(self.raw[k]), gt) if k is not None else None,
            # The first bar in the leg-in mean has its own spike lookback.
            max(0, start - (_VOLUME_WINDOW - 1)),
        )

    def retests(self, price: DamirRetestRecord) -> tuple[DamirVolumeGate, ...]:
        """Return preceding-close gates from price readiness through nominal life."""
        first, window = price.first_break, price.window
        if first is None or window is None or window.price_ready_bar is None:
            return ()
        end = window.break_leg.end
        assert end is not None
        stop = min(window.last_observed_bar + 1, first.window_end)
        return tuple(
            self._mean_gate(end.extreme_index + 1, close, lt)
            for close in range(window.price_ready_bar - 1, stop)
        )


def _consumption_reason(event: OrderEvent, *, placed: bool) -> DamirVolumeEnd | None:
    if event.kind in ("filled", "skipped_busy"):
        return event.kind
    if event.kind == "both_sides":
        return "resting_both_sides" if placed else "submission_t1"
    if event.kind == "rejected":
        return "gap_invalid" if event.reason == "gap_invalid" else "rejected"
    return None


@dataclass(slots=True)
class _VolumeSetup:
    record: DamirVolumeRecord
    resting: OrderEvent | None = None
    terminal: DamirVolumeTerminal | None = None
    no_next_bar: int | None = None


@dataclass(slots=True)
class _VolumeSubmission:
    setup: _VolumeSetup
    intent: CardIntent
    cancel_reason: DamirVolumeCancel | None = None

    def end_reason(
        self, outcome: OrderEvent, placement: OrderEvent | None
    ) -> DamirVolumeEpisodeEnd:
        """Return the terminal cause of this simulator episode."""
        consumed = _consumption_reason(outcome, placed=placement is not None)
        if consumed is not None:
            return consumed
        if outcome.kind == "expired":
            return "horizon" if outcome.reason == "end_of_data" else "window_end"
        assert outcome.kind == "cancelled" and self.cancel_reason is not None
        return self.cancel_reason


class _VolumePolicy:
    def __init__(self, records: tuple[DamirVolumeRecord, ...]) -> None:
        self.setups = tuple(_VolumeSetup(record) for record in records)
        self.submissions: list[_VolumeSubmission] = []
        self._closes: dict[int, list[_VolumeSetup]] = defaultdict(list)
        for setup in self.setups:
            self._schedule(setup)

    def _schedule(self, setup: _VolumeSetup) -> None:
        record = setup.record
        if record.reason not in ("armed", "no_next_bar"):
            return
        window = record.window
        assert window is not None and window.price_ready_bar is not None
        assert record.retest_gates
        for bar in range(window.price_ready_bar - 1, window.last_observed_bar + 1):
            self._closes[bar].append(setup)

    def _observe(self, events: Sequence[OrderEvent]) -> None:
        for event in events:
            if event.setup_id is None:
                continue
            setup = self.submissions[event.intent_index].setup
            if event.kind == "placed":
                setup.resting = event
                continue
            reason = _consumption_reason(event, placed=setup.resting is not None)
            if reason is not None:
                setup.terminal = DamirVolumeTerminal(event.bar, reason)
                setup.resting = None

    def _cancel(
        self, setup: _VolumeSetup, bar: int, reason: DamirVolumeCancel
    ) -> CancelOrder | None:
        placement = setup.resting
        if placement is None:
            return None
        assert placement.setup_id is not None
        self.submissions[placement.intent_index].cancel_reason = reason
        setup.resting = None
        return CancelOrder(bar, placement.setup_id)

    def _arm(self, setup: _VolumeSetup, bar: int, end: int) -> CardIntent | None:
        if setup.resting is not None:
            return None
        prototype = setup.record.intent
        assert prototype is not None
        intent = replace(prototype, bar=bar, pending_bars=end - bar)
        self.submissions.append(_VolumeSubmission(setup, intent))
        return intent

    def _at_close(
        self, setup: _VolumeSetup, bar: int
    ) -> CardIntent | CancelOrder | None:
        if setup.terminal is not None:
            return None
        record = setup.record
        first, window = record.first_break, record.window
        assert first is not None and window is not None
        if bar == first.window_end:
            setup.terminal = DamirVolumeTerminal(bar, "window_end")
            return None
        if bar == window.first_midpoint_bar:
            setup.terminal = DamirVolumeTerminal(bar, "midpoint")
            return self._cancel(setup, bar, "midpoint")

        gate = record.retest_gates[bar - record.retest_gates[0].close_bar]
        if bar == window.last_observed_bar:
            if setup.resting is None and gate.passed:
                setup.no_next_bar = bar
            return None
        if not gate.passed:
            return self._cancel(setup, bar, "volume_suspended")
        return self._arm(setup, bar, first.window_end)

    def on_bar(
        self, bar: int, events: Sequence[OrderEvent]
    ) -> Sequence[CardIntent | CancelOrder]:
        """Observe resting touches and submission vetoes before close decisions."""
        self._observe(events)
        actions: list[CardIntent | CancelOrder] = []
        for setup in self._closes.pop(bar, ()):
            action = self._at_close(setup, bar)
            if action is not None:
                actions.append(action)
        return actions
