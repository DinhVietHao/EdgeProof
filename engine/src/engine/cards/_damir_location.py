"""H-055L location evidence from D1 pivots confirmed by H1 formation."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from engine.cards._damir_daily import _DailyInput
from engine.cards._damir_retest_evidence import (
    DamirLocationEvidence,
    DamirLocationWitness,
    DamirPivotKind,
)
from engine.cards._swing import Pivot, SwingSeries
from engine.cards.damir_box import DamirBox
from engine.cards.inputs import available_atr, has_lookback
from engine.indicators import FloatArray

_LOCATION_ROWS = 250
_LOCATION_ATR = 0.5

type _TaggedPivot = tuple[DamirPivotKind, Pivot]


def _confirmation(pivot: _TaggedPivot) -> int:
    return pivot[1].confirm_index


@dataclass(frozen=True, slots=True)
class _LocationIndex:
    daily: _DailyInput
    atr_values: FloatArray
    pivots: tuple[_TaggedPivot, ...]

    @classmethod
    def build(
        cls, daily: _DailyInput, atr_values: FloatArray, swings: SwingSeries
    ) -> _LocationIndex:
        tagged: list[_TaggedPivot] = [("high", pivot) for pivot in swings.pivot_highs]
        tagged.extend(("low", pivot) for pivot in swings.pivot_lows)
        # The confirmation-order ordinal is a stable ID. Sort ties keep
        # highs before lows and the input order within each kind.
        return cls(daily, atr_values, tuple(sorted(tagged, key=_confirmation)))

    def _witness(self, box: DamirBox, pivot_id: int) -> DamirLocationWitness:
        kind, pivot = self.pivots[pivot_id]
        distance = max(box.bottom - pivot.price, 0.0, pivot.price - box.top)
        return DamirLocationWitness(pivot_id, kind, pivot, distance)

    def _nearest(
        self, box: DamirBox, start: int, end: int
    ) -> DamirLocationWitness | None:
        left = bisect_left(self.pivots, start, key=_confirmation)
        right = bisect_right(self.pivots, end, key=_confirmation)
        return min(
            (self._witness(box, index) for index in range(left, right)),
            key=lambda item: (item.distance, item.pivot.confirm_index, item.pivot_id),
            default=None,
        )

    def query(self, box: DamirBox) -> DamirLocationEvidence:
        end = self.daily.last_closed_d1[box.form_bar]
        value = available_atr(self.atr_values, end)
        if end < 0:
            return DamirLocationEvidence(end, None, value, "no_closed_d1")
        if not has_lookback(end, _LOCATION_ROWS):
            return DamirLocationEvidence(end, None, value, "short_history")
        start = end - _LOCATION_ROWS + 1
        first_h1 = self.daily.sessions[start].first_h1_index
        if value is None:
            return DamirLocationEvidence(
                end, start, value, "atr_unavailable", first_h1_index=first_h1
            )
        witness = self._nearest(box, start, end)
        if witness is None:
            return DamirLocationEvidence(
                end, start, value, "no_pivot", first_h1_index=first_h1
            )
        first_d1 = min(start, witness.pivot.extreme_index)
        return DamirLocationEvidence(
            end,
            start,
            value,
            "passed"
            if witness.distance <= _LOCATION_ATR * value
            else "outside_threshold",
            witness,
            self.daily.sessions[first_d1].first_h1_index,
        )
