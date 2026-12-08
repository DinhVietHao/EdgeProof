"""Compute raw target improvements for surviving R12 limits."""

from engine.data import Candles
from engine.sim import CardIntent, ReplaceOrder


def _replace_improved_target(
    candles: Candles,
    bar: int,
    setup_id: int,
    intent: CardIntent,
    current_target: float,
) -> ReplaceOrder | None:
    assert intent.pending_bars is not None
    remaining = intent.bar + intent.pending_bars - bar
    if bar + 1 >= len(candles.ts) or remaining <= 0:
        return None
    if intent.direction == "short":
        target = float(candles.low[bar])
        improved = target < current_target
    else:
        target = float(candles.high[bar])
        improved = target > current_target
    if not improved:
        return None
    return ReplaceOrder(
        bar,
        setup_id,
        entry_level=intent.entry_level,
        stop_level=intent.stop_level,
        target_price=target,
        pending_bars=remaining,
    )
