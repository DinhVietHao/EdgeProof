"""Price-independent definition and null contract for the screening portfolio."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import cache
from types import MappingProxyType
from typing import Final

from engine.screening import HOLDOUT_START_MS
from engine.screening.clock import (
    SCHEDULE_VERSION,
    ScheduledSession,
    session_calendar,
    session_key,
)
from engine.screening.data import Instrument
from engine.screening.rules import Rule, permitted_first_key

FAMILY_ID_V2: Final = "edgeproof-screen-family-v2"
RULE_DEF_VERSION_V2: Final = "edgeproof-rule-def-v2"
NULL_VERSION_V2: Final = "edgeproof-screen-null-v2"
PORTFOLIO_ID: Final = "fx7xau"
SLOT_ID_V2: Final = f"{Rule.R2}.{PORTFOLIO_ID}"
PORTFOLIO_MEMBERS: Final = MappingProxyType(
    {
        PORTFOLIO_ID: (
            Instrument.AUDUSD,
            Instrument.EURUSD,
            Instrument.GBPUSD,
            Instrument.NZDUSD,
            Instrument.USDCAD,
            Instrument.USDCHF,
            Instrument.USDJPY,
            Instrument.XAUUSD,
        ),
    }
)
_MEMBERS = PORTFOLIO_MEMBERS[PORTFOLIO_ID]
_LOOKBACKS = (21, 63, 252)
_EARLIEST_START = date(2006, 1, 1)
_FIRST_KEY = date(2006, 12, 29)
_DRAWS = 9999
_MIN_ORBIT = 780
_MAX_PROBABILITY_LENGTH = 10
_DECIMAL_PROBABILITY = re.compile(r"-?[0-9]+(/[1-9][0-9]*)?")

type PortfolioCalendars = Mapping[Instrument, tuple[ScheduledSession, ...]]


def null_config_v2() -> dict[str, object]:
    """Return the fixed null configuration for v2 trial fingerprints."""
    return {
        "version": NULL_VERSION_V2,
        "domain": "EdgeProof/screen-family-v2/null",
        "draws": _DRAWS,
        "min_orbit": _MIN_ORBIT,
    }


@cache
def v2_calendars() -> PortfolioCalendars:
    """Build scheduled IS calendars, rejecting a shared ET date before 2006."""
    first = max(map(permitted_first_key, _MEMBERS))
    if first < _EARLIEST_START:
        raise ValueError(
            f"{SLOT_ID_V2} calendar start is earlier than {_EARLIEST_START}"
        )
    last = session_key(HOLDOUT_START_MS - 1)
    return MappingProxyType(
        {member: session_calendar(member, first, last) for member in _MEMBERS}
    )


def joint_first_key(calendars: PortfolioCalendars) -> date:
    """Return the first common month-end with ordinal at least 252 for all members.

    Calendars contain ET17 scheduled sessions in order, with zero-based ordinals
    from the common permitted start. Raise ValueError on unequal month-end keys,
    missing or extra members, or insufficient lookback history.
    """
    if calendars.keys() != set(_MEMBERS):
        raise ValueError(f"{SLOT_ID_V2} calendar members must match the portfolio")
    ordinals = {
        member: {
            session.interval.key: session.ordinal
            for session in calendars[member]
            if session.is_month_end
        }
        for member in _MEMBERS
    }
    keys = tuple(ordinals[_MEMBERS[0]])
    for member, month_ends in ordinals.items():
        if tuple(month_ends) != keys:
            raise ValueError(f"{SLOT_ID_V2} month-end keys differ for {member}")
    for key in keys:
        if all(month_ends[key] >= max(_LOOKBACKS) for month_ends in ordinals.values()):
            return key
    raise ValueError(f"{SLOT_ID_V2} first_key has insufficient scheduled lookback")


@cache
def _scheduled_first_key() -> date:
    return joint_first_key(v2_calendars())


def _definition_fields() -> dict[str, object]:
    return {
        "schema": RULE_DEF_VERSION_V2,
        "slot": SLOT_ID_V2,
        "rule": Rule.R2.value,
        "lookbacks": list(_LOOKBACKS),
        "target": "sum(signs)/3",
        "weighting": "equal",
        "schedule_version": SCHEDULE_VERSION,
        "null": NULL_VERSION_V2,
    }


def rule_definition_v2() -> dict[str, object]:
    """Return the portfolio definition or raise ValueError on a schedule mismatch."""
    definition = {
        **_definition_fields(),
        "members": [member.value for member in _MEMBERS],
        "first_key": _FIRST_KEY.isoformat(),
    }
    _validate_definition(definition)
    return definition


def _require_fields(value: object, expected: set[str], field: str) -> dict[str, object]:
    if type(value) is not dict:
        raise ValueError(f"{SLOT_ID_V2} {field} must be an object")
    if value.keys() != expected:
        raise ValueError(
            f"{SLOT_ID_V2} {field} fields differ: {value.keys() ^ expected!r}"
        )
    return value


def _validate_members(value: object) -> None:
    registered = {member.value for member in Instrument}
    if PORTFOLIO_ID in registered:
        raise ValueError(f"{SLOT_ID_V2} portfolio id collides with a registered feed")
    if type(value) is not list or any(
        type(member) is not str or member not in registered for member in value
    ):
        raise ValueError(f"{SLOT_ID_V2} members must contain registered feed IDs")
    if len(value) != len(set(value)):
        raise ValueError(f"{SLOT_ID_V2} members must be distinct")
    if tuple(value) != tuple(member.value for member in _MEMBERS):
        raise ValueError(f"{SLOT_ID_V2} members differ from the pinned order")


def _validate_definition(value: object) -> None:
    fixed = _definition_fields()
    fields = _require_fields(value, {*fixed, "members", "first_key"}, "definition")
    for name, expected in fixed.items():
        actual = fields[name]
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"{SLOT_ID_V2} invalid definition {name}: {actual!r}")
    lookbacks = fields["lookbacks"]
    if type(lookbacks) is not list or any(type(lag) is not int for lag in lookbacks):
        raise ValueError(f"{SLOT_ID_V2} lookbacks require exact integers")
    _validate_members(fields["members"])
    first_key = fields["first_key"]
    if (
        type(first_key) is not str
        or first_key != _FIRST_KEY.isoformat()
        or _scheduled_first_key() != _FIRST_KEY
    ):
        raise ValueError(f"{SLOT_ID_V2} invalid first_key: {first_key!r}")


def parse_probability_v2(value: object) -> Fraction:
    """Parse a canonical ASCII decimal Fraction in [0, 1], or raise ValueError."""
    if type(value) is not str:
        raise ValueError("probability must be a decimal fraction string")
    if len(value) > _MAX_PROBABILITY_LENGTH:
        raise ValueError("probability string is too long")
    if _DECIMAL_PROBABILITY.fullmatch(value) is None:
        raise ValueError(f"invalid decimal probability {value!r}")
    exact = Fraction(value)
    if str(exact) != value or not 0 <= exact <= 1:
        raise ValueError(f"noncanonical or out-of-range probability {value!r}")
    return exact


def completed_probability(exceedances: object) -> Fraction:
    """Return exact p for an integer count in [0, 9999], or raise ValueError."""
    if type(exceedances) is not int or not 0 <= exceedances <= _DRAWS:
        raise ValueError(f"invalid null exceedances: {exceedances!r}")
    return Fraction(1 + exceedances, 1 + _DRAWS)


@dataclass(frozen=True, slots=True)
class NullInputs:
    """Semantic inputs for v2 p validation, with orbit and b measured in counts."""

    observed_status: object
    reason: object
    p: object
    b: object
    orbit: object
    null_config: object


def _expected_probability(inputs: NullInputs) -> Fraction:
    reason = inputs.reason
    observed_status = inputs.observed_status
    if reason not in (None, "observed_inconclusive", "small_orbit", "null_invalid"):
        raise ValueError(f"invalid null reason: {reason!r}")
    if observed_status not in ("ok", "inconclusive") or (
        observed_status == "inconclusive"
    ) != (reason == "observed_inconclusive"):
        raise ValueError(
            f"null reason does not match observed status: {observed_status!r}"
        )
    assignments = inputs.orbit
    exceedances = inputs.b
    if reason == "observed_inconclusive":
        if assignments is not None or exceedances is not None:
            raise ValueError(
                "observed_inconclusive requires null assignments and exceedances"
            )
        return Fraction(1)
    if type(assignments) is not int or assignments < 0:
        raise ValueError(f"invalid null assignments: {assignments!r}")
    if (assignments < _MIN_ORBIT) != (reason == "small_orbit"):
        raise ValueError(
            f"null assignments {assignments} do not match reason {reason!r}"
        )
    if reason is None:
        return completed_probability(exceedances)
    if exceedances is not None:
        raise ValueError(f"{reason} requires null exceedances")
    return Fraction(1)


def parse_null_v2(inputs: NullInputs) -> Fraction:
    """Return exact p or raise ValueError for inconsistent v2 null inputs."""
    config = null_config_v2()
    actual = _require_fields(inputs.null_config, set(config), "null config")
    for name, expected in config.items():
        if type(actual[name]) is not type(expected) or actual[name] != expected:
            raise ValueError(f"invalid null config {name}: {actual[name]!r}")
    expected_p = _expected_probability(inputs)
    if parse_probability_v2(inputs.p) != expected_p:
        raise ValueError(f"null p {inputs.p!r} does not match {expected_p}")
    return expected_p
