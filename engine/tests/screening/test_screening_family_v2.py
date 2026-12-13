"""Verify the v2 contract against invalid content, including rehashed records."""

import hashlib
import json
from dataclasses import replace
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import cast

import pytest
from engine.screening import family_v2, runner
from engine.screening.data import Instrument
from engine.screening.family_v2 import (
    FAMILY_ID_V2,
    PORTFOLIO_MEMBERS,
    SLOT_ID_V2,
    completed_probability,
    joint_first_key,
    null_config_v2,
    parse_probability_v2,
    v2_calendars,
)
from engine.screening.ledger import (
    FAMILY_ID,
    LedgerEvent,
    LedgerRecord,
    append_event,
    append_event_v2,
    family_manifest,
    family_manifest_v2,
    family_v2_disclosure,
    verify_ledger,
    verify_ledger_v2,
)
from engine.screening.runner import _parse_probability

_UTC = "2026-12-13T00:00:00Z"
_FP = "f" * 64


def _clock() -> str:
    return _UTC


def _encode(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def _digest(value: object) -> str:
    return hashlib.sha256(_encode(value)).hexdigest()


def _object(value: object) -> dict[str, object]:
    return cast(dict[str, object], value)


def _slots(payload: dict[str, object]) -> list[dict[str, object]]:
    return cast(list[dict[str, object]], payload["slots"])


def _reservation() -> LedgerEvent:
    return LedgerEvent("family_reserved", family_manifest_v2())


def _outcome() -> LedgerEvent:
    return LedgerEvent(
        "outcome",
        {
            "x1": {"status": "ok"},
            "null": {
                "config": null_config_v2(),
                "p": "9999/10000",
                "reason": None,
                "assignments": 780,
                "exceedances": 9998,
            },
        },
        SLOT_ID_V2,
        _FP,
    )


def _stored(record: LedgerRecord, **changes: object) -> bytes:
    unsigned = dict(record)
    unsigned.pop("record_hash")
    unsigned.update(changes)
    return _encode({**unsigned, "record_hash": _digest(unsigned)}) + b"\n"


@pytest.fixture
def v2_path(tmp_path: Path) -> Path:
    path = tmp_path / "portfolio.jsonl"
    append_event_v2(path, _reservation(), clock=_clock)
    return path


def test_manifest_definition_pins_and_member_order() -> None:
    manifest = family_manifest_v2()
    members = "audusd eurusd gbpusd nzdusd usdcad usdchf usdjpy xauusd".split()
    assert {key: value for key, value in manifest.items() if key != "slots"} == {
        "rule_def_version": "edgeproof-rule-def-v2",
        "null_version": "edgeproof-screen-null-v2",
        "cost_version": "edgeproof-screen-cost-v1",
        "schedule_version": "et17-sched-v1",
    }
    (slot,) = _slots(manifest)
    definition = {
        "schema": "edgeproof-rule-def-v2",
        "slot": "R2.fx7xau",
        "rule": "R2",
        "lookbacks": [21, 63, 252],
        "target": "sum(signs)/3",
        "members": members,
        "weighting": "equal",
        "schedule_version": "et17-sched-v1",
        "first_key": "2006-12-29",
        "null": "edgeproof-screen-null-v2",
    }
    assert slot == {
        "slot_id": "R2.fx7xau",
        "status": "defined",
        "definition": definition,
        "sha256": _digest(definition),
    }
    assert PORTFOLIO_MEMBERS["fx7xau"] == tuple(map(Instrument, members))
    assert "fx7xau" not in set(Instrument)
    assert null_config_v2() == {
        "version": "edgeproof-screen-null-v2",
        "domain": "EdgeProof/screen-family-v2/null",
        "draws": 9999,
        "min_orbit": 780,
    }


def test_disclosure_uses_and_checks_frozen_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert family_v2_disclosure() == (40, 1, Fraction(1, 20))
    shortened = {"slots": _slots(family_manifest())[:-1]}
    monkeypatch.setattr("engine.screening.ledger.family_manifest", lambda: shortened)
    with pytest.raises(AssertionError, match="39"):
        family_v2_disclosure()


def test_calendar_requires_identical_month_ends() -> None:
    calendars = dict(v2_calendars())
    assert joint_first_key(calendars) == date(2006, 12, 29)
    aud = calendars[Instrument.AUDUSD]
    calendars[Instrument.AUDUSD] = tuple(
        replace(session, is_month_end=False)
        if session.interval.key == date(2007, 1, 31)
        else session
        for session in aud
    )
    with pytest.raises(ValueError, match="month-end keys"):
        joint_first_key(calendars)


def test_all_10000_completed_probabilities() -> None:
    for b in range(10_000):
        expected = Fraction(1 + b, 10_000)
        assert completed_probability(b) == expected
        assert parse_probability_v2(str(expected)) == expected
    print("Verified all 10,000 completed exceedance counts and canonical p strings")


@pytest.mark.parametrize("b", [10_000, -1, True, 1.0])
def test_completed_probability_requires_integer_count_in_range(b: object) -> None:
    with pytest.raises(ValueError, match="exceedances"):
        completed_probability(b)


def test_probability_length_is_checked_before_fraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert parse_probability_v2("1234/9999") == Fraction(1234, 9999)
    assert parse_probability_v2("9999/10000") == Fraction(9999, 10_000)
    with pytest.raises(ValueError, match="too long"):
        _parse_probability("9999/10000")

    def unexpected_fraction(value: str) -> Fraction:
        pytest.fail(f"oversize input reached Fraction: {value}")

    monkeypatch.setattr("engine.screening.family_v2.Fraction", unexpected_fraction)
    with pytest.raises(ValueError, match="too long"):
        parse_probability_v2("9999/100001")


@pytest.mark.parametrize("p", ["2/4", "01", "١", "-1", "2", "3/2", 0.5, True])
def test_v2_parser_rejects_invalid_probability(p: object) -> None:
    with pytest.raises(ValueError, match="probability"):
        parse_probability_v2(p)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        (
            "members",
            "eurusd audusd gbpusd nzdusd usdcad usdchf usdjpy xauusd".split(),
            "members",
        ),
        ("members", ["audusd"] * 8, "members"),
        (
            "members",
            [*("audusd eurusd gbpusd nzdusd usdcad usdchf usdjpy".split()), "fake"],
            "members",
        ),
        ("first_key", "2007-01-31", "first_key"),
        ("first_key", "2006-12-30", "first_key"),
        ("lookbacks", [True, 63, 252], "lookbacks"),
        ("extra", "equal", "extra"),
        ("schema", "edgeproof-rule-def-v1", "schema"),
    ],
)
def test_hash_valid_definition_is_checked_on_read_and_append(
    tmp_path: Path,
    field: str,
    value: object,
    match: str,
) -> None:
    path = tmp_path / "injected.jsonl"
    valid = _reservation()
    genesis = append_event_v2(path, valid, clock=_clock)
    payload = family_manifest_v2()
    (slot,) = _slots(payload)
    definition = _object(slot["definition"])
    definition[field] = value
    slot["sha256"] = _digest(definition)
    path.write_bytes(_stored(genesis, payload=payload))
    with pytest.raises(ValueError, match=match):
        verify_ledger_v2(path)
    path.unlink()
    with pytest.raises(ValueError, match=match):
        append_event_v2(path, replace(valid, payload=payload), clock=_clock)
    assert not path.exists()


@pytest.mark.parametrize("count", [0, 2])
def test_reservation_requires_exactly_one_slot(tmp_path: Path, count: int) -> None:
    path = tmp_path / "absent.jsonl"
    event = _reservation()
    event.payload["slots"] = _slots(event.payload) * count
    with pytest.raises(ValueError, match="slots"):
        append_event_v2(path, event, clock=_clock)
    assert not path.exists()


def test_v2_checks_event_clock_and_family_before_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "absent.jsonl"
    valid = _reservation()

    def unexpected_open(*args: object, **kwargs: object) -> int:
        pytest.fail("validation opened a file")

    monkeypatch.setattr("engine.screening.ledger.os.open", unexpected_open)
    with pytest.raises(ValueError, match="UTC"):
        append_event_v2(path, valid, clock=lambda: "invalid")
    with pytest.raises(ValueError, match="family"):
        append_event_v2(path, replace(valid, payload=family_manifest()), clock=_clock)
    with pytest.raises(ValueError, match="slot"):
        append_event_v2(path, replace(_outcome(), slot_id="R2.xauusd"), clock=_clock)
    assert not path.exists()


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        (
            {
                "config": {
                    "version": "edgeproof-screen-null-v1",
                    "domain": "EdgeProof/B-99-1/null/v1",
                    "draws": 999,
                    "min_orbit": 780,
                }
            },
            "config",
        ),
        ({"p": "1/2"}, "p"),
        ({"p": "10001/10000", "exceedances": 10000}, "exceedances"),
        ({"exceedances": -1}, "exceedances"),
        ({"exceedances": True}, "exceedances"),
        ({"exceedances": 1.0}, "exceedances|JSON"),
        ({"reason": "small_orbit", "assignments": 779, "exceedances": None}, "p"),
        ({"p": "1", "assignments": 779, "exceedances": 9999}, "assignments"),
        ({"assignments": True}, "assignments"),
        ({"assignments": 780.0}, "assignments|JSON"),
        ({"p": 0.5}, "probability|JSON"),
    ],
)
def test_parser_rejects_invalid_null_inputs(
    changes: dict[str, object],
    match: str,
) -> None:
    values = _object(_outcome().payload["null"]) | changes
    with pytest.raises(ValueError, match=match):
        family_v2.parse_null_v2(
            family_v2.NullInputs(
                observed_status="ok",
                reason=values["reason"],
                p=values["p"],
                b=values["exceedances"],
                orbit=values["assignments"],
                null_config=values["config"],
            )
        )


@pytest.mark.parametrize(
    ("reason", "assignments", "b", "status"),
    [
        (None, 780, 9999, "ok"),
        ("small_orbit", 779, None, "ok"),
        ("null_invalid", 780, None, "ok"),
        ("observed_inconclusive", None, None, "inconclusive"),
    ],
)
def test_p_one_branches_round_trip(
    v2_path: Path,
    reason: str | None,
    assignments: int | None,
    b: int | None,
    status: str,
) -> None:
    assert (
        family_v2.parse_null_v2(
            family_v2.NullInputs(
                observed_status=status,
                reason=reason,
                p="1",
                b=b,
                orbit=assignments,
                null_config=null_config_v2(),
            )
        )
        == 1
    )
    event = _outcome()
    _object(event.payload["x1"])["status"] = status
    _object(event.payload["null"]).update(
        p="1",
        reason=reason,
        assignments=assignments,
        exceedances=b,
    )
    stored = append_event_v2(v2_path, event, clock=_clock)
    assert append_event_v2(v2_path, event, clock=_clock) == stored
    assert verify_ledger_v2(v2_path).records[-1] == stored


def test_payload_field_cannot_select_probability_parser(v2_path: Path) -> None:
    event = _outcome()
    event.payload["family_id"] = FAMILY_ID
    stored = append_event_v2(v2_path, event, clock=_clock)
    assert verify_ledger_v2(v2_path).records[-1] == stored


def test_v1_foreign_genesis_keeps_legacy_message(v2_path: Path) -> None:
    with pytest.raises(ValueError, match=f"seq 0.*{FAMILY_ID_V2}") as read:
        verify_ledger(v2_path)
    with pytest.raises(ValueError, match=f"seq 0.*{FAMILY_ID_V2}") as append:
        append_event(v2_path, _outcome(), clock=_clock)
    expected = "ledger line 1: invalid ledger schema or family ID"
    assert str(read.value) == str(append.value) == expected


@pytest.mark.parametrize("seq", [0, 1])
@pytest.mark.parametrize("append", [False, True], ids=["verify", "append"])
def test_v2_foreign_family_message(tmp_path: Path, seq: int, append: bool) -> None:
    v2_path = tmp_path / "portfolio.jsonl"
    if seq == 0:
        append_event(
            v2_path, LedgerEvent("family_reserved", family_manifest()), clock=_clock
        )
    else:
        append_event_v2(v2_path, _reservation(), clock=_clock)
        foreign = append_event_v2(v2_path, _outcome(), clock=_clock)
        genesis = v2_path.read_bytes().splitlines(keepends=True)[0]
        v2_path.write_bytes(genesis + _stored(foreign, family_id=FAMILY_ID))

    with pytest.raises(ValueError) as exc:
        if append:
            append_event_v2(v2_path, _outcome(), clock=_clock)
        else:
            verify_ledger_v2(v2_path)
    assert f"ledger line {seq + 1}: seq {seq} family {FAMILY_ID!r}" in str(exc.value)


@pytest.mark.parametrize("definition_event", [True, False])
def test_v1_preserves_opaque_payloads(tmp_path: Path, definition_event: bool) -> None:
    path = tmp_path / "legacy.jsonl"
    genesis = append_event(
        path, LedgerEvent("family_reserved", family_manifest()), clock=_clock
    )
    event = replace(_outcome(), slot_id="R2.xauusd")
    if definition_event:
        definition = _slots(family_manifest_v2())[0]["definition"]
        payload = {"definition": definition, "sha256": _digest(definition)}
        event = LedgerEvent("slot_defined", payload, "R5.deuidxeur")
    stored = append_event(path, event, clock=_clock)
    assert path.read_bytes() == _stored(genesis) + _stored(
        stored, payload=event.payload
    )
    assert verify_ledger(path).records[-1] == stored
    assert append_event(path, event, clock=_clock) == stored


@pytest.mark.parametrize(
    ("prefix", "payload", "message"),
    [
        (b" ", {}, "ledger record is not canonically encoded"),
        (b"", {"counter": 1.5}, "invalid JSON value 1.5"),
        (b"", {}, "invalid ledger schema or family ID"),
    ],
)
def test_v1_failure_order(
    tmp_path: Path, prefix: bytes, payload: dict[str, object], message: str
) -> None:
    path = tmp_path / "legacy.jsonl"
    genesis = append_event(
        path, LedgerEvent("family_reserved", family_manifest()), clock=_clock
    )
    event = LedgerEvent("outcome", {}, "R2.xauusd", _FP)
    record = append_event(path, event, clock=_clock)
    path.write_bytes(
        _stored(genesis)
        + prefix
        + _stored(record, family_id=FAMILY_ID_V2, payload=payload)
    )
    with pytest.raises(ValueError) as read:
        verify_ledger(path)
    with pytest.raises(ValueError) as append:
        append_event(path, event, clock=_clock)
    assert str(read.value) == str(append.value) == f"ledger line 2: {message}"


def test_v2_object_outcome_needs_no_layout(v2_path: Path) -> None:
    event = replace(_outcome(), payload={"family_id": FAMILY_ID})
    stored = append_event_v2(v2_path, event, clock=_clock)
    assert verify_ledger_v2(v2_path).records[-1] == stored
    assert append_event_v2(v2_path, event, clock=_clock) == stored


def test_selector_uses_only_record_zero_envelope(v2_path: Path, tmp_path: Path) -> None:
    append_event_v2(v2_path, _outcome(), clock=_clock)
    verified = verify_ledger_v2(v2_path)
    verified.records[0]["payload"]["family_id"] = FAMILY_ID
    parser, config = runner.probability_contract(verified)
    assert parser("9999/10000") == Fraction(9999, 10000)
    assert config == {
        "version": "edgeproof-screen-null-v2",
        "domain": "EdgeProof/screen-family-v2/null",
        "draws": 9999,
        "min_orbit": 780,
    }
    path = tmp_path / "legacy.jsonl"
    append_event(path, LedgerEvent("family_reserved", family_manifest()), clock=_clock)
    append_event(
        path,
        LedgerEvent("outcome", {"family_id": FAMILY_ID_V2}, "R2.xauusd", _FP),
        clock=_clock,
    )
    parser, config = runner.probability_contract(verify_ledger(path))
    assert parser is _parse_probability
    assert config == {
        "version": "edgeproof-screen-null-v1",
        "domain": "EdgeProof/B-99-1/null/v1",
        "draws": 999,
        "min_orbit": 780,
    }


def test_identical_second_reservation_fails(v2_path: Path) -> None:
    before = v2_path.read_bytes()
    with pytest.raises(ValueError, match="seq 0"):
        append_event_v2(v2_path, _reservation(), clock=_clock)
    assert v2_path.read_bytes() == before


@pytest.mark.parametrize(
    ("field", "value"),
    [("cost_version", "bad"), ("null_version", None), ("outcome_version", "extra")],
)
def test_invalid_pin_names_field(v2_path: Path, field: str, value: str | None) -> None:
    genesis = verify_ledger_v2(v2_path).records[0]
    event = _reservation()
    if value is None:
        del event.payload[field]
    else:
        event.payload[field] = value
    v2_path.write_bytes(_stored(genesis, payload=event.payload))
    with pytest.raises(ValueError, match=field):
        verify_ledger_v2(v2_path)
    v2_path.unlink()
    with pytest.raises(ValueError, match=field):
        append_event_v2(v2_path, event, clock=_clock)
    assert not v2_path.exists()


def test_drifted_calendar_cannot_move_pin(
    v2_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    genesis = verify_ledger_v2(v2_path).records[0]
    event = _reservation()
    slot = _slots(event.payload)[0]
    definition = _object(slot["definition"])
    shifted = {
        member: tuple(
            replace(session, ordinal=index)
            for index, session in enumerate(sessions[8:])
        )
        for member, sessions in v2_calendars().items()
    }
    key = joint_first_key(shifted)
    assert key == date(2007, 1, 31)
    monkeypatch.setattr(family_v2, "_scheduled_first_key", lambda: key)
    with pytest.raises(ValueError, match="first_key"):
        family_manifest_v2()
    definition["first_key"] = key.isoformat()
    slot["sha256"] = _digest(definition)
    v2_path.write_bytes(_stored(genesis, payload=event.payload))
    with pytest.raises(ValueError, match="first_key"):
        verify_ledger_v2(v2_path)
    with pytest.raises(ValueError, match="first_key"):
        append_event_v2(v2_path, _outcome(), clock=_clock)
    v2_path.unlink()
    with pytest.raises(ValueError, match="first_key"):
        append_event_v2(v2_path, event, clock=_clock)
    assert not v2_path.exists()


def test_v2_propagates_io_errors(tmp_path: Path) -> None:
    path = tmp_path / "missing_directory" / "portfolio.jsonl"
    with pytest.raises(FileNotFoundError):
        append_event_v2(path, _reservation(), clock=_clock)
    with pytest.raises(FileNotFoundError):
        verify_ledger_v2(path)


def test_consistent_full_chain_rewrite_requires_external_anchoring(
    v2_path: Path,
) -> None:
    before = verify_ledger_v2(v2_path)
    v2_path.write_bytes(_stored(before.records[0], utc="2026-12-13T00:00:01Z"))
    assert verify_ledger_v2(v2_path).head != before.head
