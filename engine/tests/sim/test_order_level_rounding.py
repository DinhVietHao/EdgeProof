"""Check the public R12 helper against the exact decimal grid rule."""

from math import inf, nan, nextafter
from random import Random

import numpy as np
import pytest
from engine.sim import Direction, round_order_level
from engine.sim._price_grid import OrderLevelRole

_CASES: tuple[tuple[Direction, OrderLevelRole, bool], ...] = (
    ("long", "entry", True),
    ("short", "entry", False),
    ("long", "stop", False),
    ("short", "stop", True),
    ("long", "target", True),
    ("short", "target", False),
)
_CANONICAL_TICK_SEED = 20261206
_CANONICAL_TICK_SAMPLES = 1000
_MAX_CANONICAL_LEVEL = 25_000_000


@pytest.mark.parametrize(("direction", "role", "_up"), _CASES)
def test_every_cent_tick_is_unchanged(
    direction: Direction, role: OrderLevelRole, _up: bool
) -> None:
    for index in range(400_001):
        tick = round(index / 100, 2)
        assert round_order_level(tick, digits=2, direction=direction, role=role) == tick


@pytest.mark.parametrize(("direction", "role", "_up"), _CASES)
@pytest.mark.parametrize(
    ("tick", "digits"),
    [(20.01, 8), (25_000_000.01, 2), (337.27102894, 8), (4_501_906.11966243, 8)],
)
def test_canonical_tick_takes_precedence_over_epsilon(
    direction: Direction, role: OrderLevelRole, _up: bool, tick: float, digits: int
) -> None:
    rounded = round_order_level(tick, digits=digits, direction=direction, role=role)
    assert rounded == tick


@pytest.mark.parametrize(("direction", "role", "_up"), _CASES)
def test_numpy_canonical_tick_matches_builtin_float(
    direction: Direction, role: OrderLevelRole, _up: bool
) -> None:
    level = float.fromhex("0x1.00633d2b36ebcp+25")
    builtin_rounded = round_order_level(level, digits=8, direction=direction, role=role)
    numpy_rounded = round_order_level(
        np.float64(level), digits=8, direction=direction, role=role
    )
    assert type(builtin_rounded) is type(numpy_rounded) is float
    assert builtin_rounded.hex() == numpy_rounded.hex() == level.hex()


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("digits", [309, 323])
def test_negative_zero_keeps_its_sign_at_high_precision(digits: int) -> None:
    for level in (-0.0, np.float64(-0.0)):
        rounded = round_order_level(
            level, digits=digits, direction="long", role="entry"
        )
        assert type(rounded) is float
        assert rounded.hex() == "-0x0.0p+0"


@pytest.mark.parametrize(("direction", "role", "_up"), _CASES)
@pytest.mark.parametrize("digits", [2, 8])
def test_seeded_canonical_ticks_are_unchanged(
    direction: Direction, role: OrderLevelRole, _up: bool, digits: int
) -> None:
    rng = Random(_CANONICAL_TICK_SEED)
    scale = 10**digits
    max_index = _MAX_CANONICAL_LEVEL * scale
    for _ in range(_CANONICAL_TICK_SAMPLES):
        tick = rng.randint(-max_index, max_index) / scale
        assert round(tick, digits) == tick
        rounded = round_order_level(tick, digits=digits, direction=direction, role=role)
        assert rounded == tick


@pytest.mark.parametrize(
    ("direction", "expected"), [("long", 25_000_000.02), ("short", 25_000_000.01)]
)
def test_adjacent_noncanonical_price_outside_epsilon_rounds_directionally(
    direction: Direction, expected: float
) -> None:
    level = nextafter(25_000_000.01, inf)
    rounded = round_order_level(level, digits=2, direction=direction, role="entry")
    assert rounded == expected


@pytest.mark.parametrize(("direction", "role", "up"), _CASES)
def test_snap_and_direction_at_epsilon_edges(
    direction: Direction, role: OrderLevelRole, up: bool
) -> None:
    tick = 1980.01
    for offset in (-0.5e-9, 0.5e-9):
        assert (
            round_order_level(tick + offset, digits=2, direction=direction, role=role)
            == tick
        )
    assert round_order_level(tick + 2e-9, digits=2, direction=direction, role=role) == (
        1980.02 if up else tick
    )
    assert round_order_level(tick - 2e-9, digits=2, direction=direction, role=role) == (
        tick if up else 1980.00
    )


@pytest.mark.parametrize("rounding", _CASES)
@pytest.mark.parametrize(
    ("level", "digits", "bounds"),
    [
        (1980.013, 2, (1980.01, 1980.02)),
        (1979.505, 2, (1979.50, 1979.51)),
        (-1979.505, 2, (-1979.51, -1979.50)),
        (19.25, 0, (19.0, 20.0)),
        (0.123456, 5, (0.12345, 0.12346)),
    ],
)
def test_off_grid_price_rounds_against_the_trader(
    rounding: tuple[Direction, OrderLevelRole, bool],
    level: float,
    digits: int,
    bounds: tuple[float, float],
) -> None:
    direction, role, up = rounding
    assert (
        round_order_level(level, digits=digits, direction=direction, role=role)
        == bounds[up]
    )


@pytest.mark.parametrize("level", [nan, inf, -inf])
def test_nonfinite_order_level_raises(level: float) -> None:
    with pytest.raises(ValueError, match="level must be finite"):
        round_order_level(level, digits=2, direction="long", role="entry")


def test_precision_beyond_binary64_grid_resolution() -> None:
    for level in (-5e-324, np.float64(-5e-324)):
        rounded = round_order_level(
            level, digits=10**10, direction="long", role="entry"
        )
        assert type(rounded) is float
        assert rounded == level
