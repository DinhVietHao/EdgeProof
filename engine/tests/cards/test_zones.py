import pytest
from engine.cards import Zone, batch1_signals
from engine.sim import Direction

from ._fixtures import BASE, SIDES, Bar, candles

_FORMED: tuple[Bar, ...] = (
    *BASE,
    (10, 12, 8, 10),
    (10, 12, 9, 11),
    (11, 12, 10, 12),
    (12, 14, 12, 13),
)
_BROKEN: tuple[Bar, ...] = (*_FORMED, (14, 16, 12, 15), (14, 17, 13, 16.5))
_PRIOR_BEARISH: Bar = (14, 15, 13, 13)
_PIN: Bar = (15, 15, 12, 15)


@pytest.mark.parametrize("side", SIDES)
def test_h042_emits_both_sides_long_first(side: Direction) -> None:
    result = batch1_signals(
        candles(
            (
                *_BROKEN,
                # A higher zone breaks down while the lower zone stays long.
                (16, 18, 14, 16),
                (16, 18, 15, 16),
                (16, 18, 15, 17),
                (17, 18, 15, 16),
                (14, 14.5, 11, 13),
                (14, 14.5, 11, 13),
                # The final bar engulfs and has an opposite pin wick.
                (12, 23, 12, 14),
            ),
            side,
        )
    )
    assert result.both_side_conflicts["H-042"] == 1
    long_zone, short_zone = ((0,), (1,)) if side == "long" else ((1,), (0,))
    assert [
        (signal.signal_index, signal.side, signal.setup_ids)
        for signal in result.signals["H-042"]
    ] == [(26, "long", long_zone), (26, "short", short_zone)]


@pytest.mark.parametrize("side", SIDES)
def test_h042_fixes_zone_from_inside_closes_before_first_strict_breakout(
    side: Direction,
) -> None:
    data = candles(_BROKEN, side)
    zone = batch1_signals(data).zones[0]
    bottom, top = (10, 12) if side == "long" else (88, 90)
    assert zone == Zone(0, bottom, top, 17, (), 19, side, False)
    assert batch1_signals(candles(_FORMED, side)).zones[0].breakout_index is None
    assert batch1_signals(candles(_BROKEN[:-1], side)).zones[0].breakout_index is None


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("signal_bar", "tags"),
    [
        ((13, 15, 11, 14.5), ("engulfing",)),
        ((12, 15, 12, 13.75), ("piercing",)),
        ((14.5, 15, 10, 14), ("pin_bar",)),
        ((12, 15, 12, 14.5), ("engulfing", "piercing")),
        (_PIN, ("pin_bar",)),
    ],
    ids=["engulfing", "piercing", "bearish_pin", "multiple_tags", "doji_edge_touch"],
)
def test_h042_retest_patterns_touch_and_breakout_anchor(
    side: Direction, signal_bar: Bar, tags: tuple[str, ...]
) -> None:
    result = batch1_signals(candles((*_BROKEN, _PRIOR_BEARISH, signal_bar), side))
    (signal,) = result.signals["H-042"]
    assert (signal.side, signal.signal_index, signal.anchor_index) == (side, 21, 19)
    assert signal.setup_ids == (0,)
    assert signal.tags == tags


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "bar",
    [(15, 15, 13, 15), (12, 12, 12, 12), (13, 15, 12, 14), (12, 15, 12, 13.5)],
    ids=["no_touch", "zero_range", "equal_body", "equal_midpoint"],
)
def test_h042_rejects_non_touch_zero_range_and_pattern_equalities(
    side: Direction, bar: Bar
) -> None:
    result = batch1_signals(candles((*_BROKEN, _PRIOR_BEARISH, bar), side))
    assert not result.signals["H-042"]


@pytest.mark.parametrize("side", SIDES)
def test_h042_breakout_anchor_must_match_even_when_retest_state_matches(
    side: Direction,
) -> None:
    bars = (
        *_FORMED[:-1],
        (12, 24, 12, 13),
        (12, 24, 7, 14),
        (14, 15, 13, 15),
        (15, 16, 13, 16),
        (25, 26, 12, 25),
    )
    result = batch1_signals(candles(bars, side))
    assert result.zones[0].breakout_index == 19
    assert result.h1_swing.state[19] == (-1 if side == "long" else 1)
    assert result.h1_swing.state[21] == (1 if side == "long" else -1)
    assert not result.signals["H-042"]


@pytest.mark.parametrize("side", SIDES)
def test_h042_life_includes_breakout_plus_50_and_excludes_plus_51(
    side: Direction,
) -> None:
    result = batch1_signals(
        candles((*_BROKEN, *((14, 16, 13, 15),) * 49, _PIN, _PIN), side)
    )
    assert [signal.signal_index for signal in result.signals["H-042"]] == [69]


@pytest.mark.parametrize("side", SIDES)
def test_h042_flips_to_invalidation_anchor_and_dies_before_a_second_flip(
    side: Direction,
) -> None:
    result = batch1_signals(
        candles((*_BROKEN, (8, 9, 7, 8), (8, 12, 7, 8), (14, 15, 13, 14), _PIN), side)
    )
    flipped_side = "short" if side == "long" else "long"
    (signal,) = result.signals["H-042"]
    assert (signal.side, signal.signal_index, signal.anchor_index) == (
        flipped_side,
        21,
        20,
    )
    assert signal.setup_ids == (0,)
    assert signal.tags == ("pin_bar", "flipped")
    assert result.zones[0].side == flipped_side
    assert result.zones[0].breakout_index == 20


_MERGE: tuple[Bar, ...] = (
    (14, 16, 12, 14),
    (14, 15, 12, 12),
    (14, 15, 12, 13),
    (15, 17, 14, 16),
    (15, 18, 14, 18),
    (16, 19, 15, 19),
    (16, 17, 14, 17),
)


@pytest.mark.parametrize("side", SIDES)
def test_h042_edge_merge_records_parents_needs_new_breakout_and_can_flip(
    side: Direction,
) -> None:
    result = batch1_signals(
        candles((*_BROKEN, *_MERGE, (8, 9, 7, 8), (8, 12, 7, 8)), side)
    )
    original, incoming, merged = result.zones
    assert original.breakout_index == 19
    assert incoming.breakout_index is None
    bounds = (10, 14) if side == "long" else (86, 90)
    assert (merged.bottom, merged.top) == bounds
    assert (merged.fixed_index, merged.parent_ids) == (23, (0, 1))
    buy, flip = result.signals["H-042"]
    assert (buy.signal_index, buy.anchor_index, buy.setup_ids) == (26, 25, (2,))
    assert buy.tags == ("pin_bar", "merged")
    assert (flip.signal_index, flip.anchor_index, flip.setup_ids) == (28, 27, (2,))
    assert flip.tags == ("pin_bar", "merged", "flipped")


@pytest.mark.parametrize("side", SIDES)
def test_h042_retest_selects_latest_fixed_eligible_zone(side: Direction) -> None:
    result = batch1_signals(
        candles(
            (
                *_BROKEN,
                (14, 16, 13, 14),
                (14, 16, 13, 15),
                (15, 16, 13, 14),
                (16, 19, 15, 18),
                (17, 20, 16, 18),
                (19, 20, 10, 19),
            ),
            side,
        )
    )
    assert len(result.zones) == 2
    (signal,) = result.signals["H-042"]
    assert (signal.signal_index, signal.anchor_index, signal.setup_ids) == (
        25,
        24,
        (1,),
    )


@pytest.mark.parametrize("side", SIDES)
def test_h042_prefers_latest_fix_when_older_zone_breaks_out_later(
    side: Direction,
) -> None:
    data = candles(
        (
            *_FORMED,
            (7, 9, 6, 7),  # The older zone breaks down first.
            (7, 9, 6, 7),
            (7, 9, 6, 8),
            (8, 9, 6, 7),
            (9, 9.75, 8, 9.5),  # Fix the lower zone from closes 7 through 8.
            (9, 11, 8.5, 11),  # The lower zone breaks up.
            (14, 15, 13, 14),  # The older zone now flips up.
            (14, 15, 7, 14),  # One pin bar touches both zones.
        ),
        side,
    )
    result = batch1_signals(data)

    older, newer = result.zones
    assert (older.fixed_index, older.breakout_index, older.side, older.flipped) == (
        17,
        24,
        side,
        True,
    )
    assert (newer.fixed_index, newer.breakout_index, newer.side) == (22, 23, side)
    anchor_state = 1 if side == "long" else -1
    assert result.h1_swing.state[23] == result.h1_swing.state[24] == anchor_state
    assert data.low[25] <= min(older.top, newer.top)
    assert data.high[25] >= max(older.bottom, newer.bottom)
    (signal,) = result.signals["H-042"]
    assert (signal.signal_index, signal.anchor_index, signal.setup_ids) == (
        25,
        23,
        (newer.zone_id,),
    )


@pytest.mark.parametrize("side", SIDES)
def test_h042_unbroken_zone_stays_live_past_50_bars(side: Direction) -> None:
    straddle: tuple[Bar, ...] = ((3, 12, 3, 3), (18, 18, 10, 18))
    result = batch1_signals(candles((*_FORMED, *straddle * 28, (19, 20, 17, 19)), side))
    (zone,) = result.zones
    assert zone.breakout_index == 74


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    "interlude",
    [
        ((18, 19, 17, 18), (21, 22, 20, 21)) * 26,
        ((8, 9, 7, 8), (14, 15, 13, 14)),
    ],
    ids=["expired", "dead_after_flip"],
)
def test_h042_dead_zone_cannot_merge(
    side: Direction, interlude: tuple[Bar, ...]
) -> None:
    result = batch1_signals(
        candles(
            (
                *_BROKEN,
                *interlude,
                (11, 13, 10, 11),
                (11, 13, 10, 11),
                (11, 13, 10, 12),
                (11, 13, 10, 11),
                (14, 15, 13, 14),
            ),
            side,
        )
    )
    assert len(result.zones) == 2
    assert all(not zone.parent_ids for zone in result.zones)


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("interlude", "flipped", "fixing_bar"),
    [
        (((8, 9, 7, 8),), True, 25),
        (((18, 19, 17, 18), (21, 22, 20, 21)) * 23, False, 70),
    ],
    ids=["invalidation_after_flip", "first_expired_bar"],
)
def test_h042_removes_dead_zone_before_same_bar_overlapping_fix(
    side: Direction, interlude: tuple[Bar, ...], flipped: bool, fixing_bar: int
) -> None:
    result = batch1_signals(
        candles(
            (
                *_BROKEN,
                *interlude,
                (11, 13, 10, 11),
                (11, 13, 10, 11),
                (11, 13, 10, 12),
                (11, 13, 10, 11),
                # Strictly above the old zone and, at bar 70, its first expired bar.
                (14, 15, 13, 14),
            ),
            side,
        )
    )

    bottom, top = (10, 12) if side == "long" else (88, 90)
    incoming_bottom, incoming_top = (11, 12) if side == "long" else (88, 89)
    original_breakout = 20 if flipped else 19
    opposite: Direction = "short" if side == "long" else "long"
    original_side = opposite if flipped else side
    assert result.zones == (
        Zone(0, bottom, top, 17, (), original_breakout, original_side, flipped),
        Zone(1, incoming_bottom, incoming_top, fixing_bar, (), None, None, False),
    )


@pytest.mark.parametrize("side", SIDES)
def test_h042_uses_older_touched_zone_when_newer_anchor_does_not_match(
    side: Direction,
) -> None:
    result = batch1_signals(
        candles(
            (
                *_BROKEN,
                (14, 16, 13, 14),
                (14, 16, 13, 15),
                (15, 25, 13, 14),
                (16, 24, 12, 12),
                (17, 20, 16, 18),
                (19, 20, 10, 19),
            ),
            side,
        )
    )
    older, newer = result.zones
    assert (older.breakout_index, newer.breakout_index) == (19, 24)
    assert result.h1_swing.state[24] == (-1 if side == "long" else 1)
    (signal,) = result.signals["H-042"]
    assert (signal.signal_index, signal.anchor_index, signal.setup_ids) == (
        25,
        19,
        (0,),
    )
