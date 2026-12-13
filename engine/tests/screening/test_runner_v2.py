"""Synthetic family v2 runner, including the boundary of ledger verification.

Hash-valid semantic errors must fail. Neither the producing commit nor a
consistent full-chain replacement can be authenticated by this local chain.
"""

import json
from collections import defaultdict
from collections.abc import Iterator, Sequence
from datetime import date
from fractions import Fraction
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from engine.screening import (
    HOLDOUT_START_MS,
    MINUTE_MS,
    clock,
    data,
    ledger,
    outcome_v2,
    rules,
    runner,
)
from engine.screening import runner_v2 as v2
from engine.screening.data import OHLC, Instrument
from engine.screening.family_v2 import (
    SLOT_ID_V2,
    NullInputs,
    null_config_v2,
    v2_calendars,
)
from engine.screening.family_v2_portfolio import Member
from engine.screening.rules import Rule

# Deliberately allow arbitrary JSON mutations at nested wire paths.
type Payload = dict[str, Any]
_NAMES = "audusd eurusd gbpusd nzdusd usdcad usdchf usdjpy xauusd".split()
_SHARED = "audusd eurusd gbpusd usdjpy xauusd".split()
_FIRST = date(2006, 12, 29)
_INTERVALS = 3915
_FP = "a" * 64
_CODE = {"commit": "c" * 40, "engine_version": "old", "python": "3.14"}
_TAIL = b"1640988000000,poison\n"
_HEADER = b"timestamp,open,high,low,close,volume\n"
_DISCLOSURE = {
    "cumulative_trials": 40,
    "v1_trials": 39,
    "v2_family_size": 1,
    "alpha": "1/20",
    "selected_after_v1": True,
    "shared_members": _SHARED,
    "text": "R2.fx7xau was chosen after reviewing v1 results on the same in-sample "
    "period (before 1640988000000). Five of eight members were also in v1. "
    "The two families declared 39 + 1 = 40 trials cumulatively. V2 tests "
    "one slot at alpha 1/20. Confirmation requires the holdout and a 3–6 "
    "month paper run.",
}


@pytest.fixture(scope="module", autouse=True)
def schedule() -> Iterator[None]:
    """Reuse exact minute counts across the synthetic feeds."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            clock, "scheduled_minute_count", cache(clock.scheduled_minute_count)
        )
        yield


def _quotes(name: Instrument, index: int) -> Iterator[tuple[int, int]]:
    sessions = v2_calendars()[name]
    first = next(s.ordinal for s in sessions if s.interval.key == _FIRST)
    # Only the first decision and its three endpoints have eligible bars.
    full = {first - lag for lag in (0, 21, 63, 252)}
    for s in sessions:
        end = s.interval.close_ms
        start = s.interval.open_ms if s.ordinal in full else end - MINUTE_MS
        mid = 100000 + index * 10000 + s.ordinal
        yield from (
            (t, mid)
            for t in range(start, end, MINUTE_MS)
            if clock.is_scheduled(name, t)
        )


def _source(rows: Sequence[tuple[int, int]], offset: int) -> bytes:
    lines = []
    for t, mid in rows:
        whole, part = divmod(mid + offset, 1000)
        p = f"{whole}.{part:03d}"
        lines.append(f"{t},{p},{p},{p},{p},1\n")
    return _HEADER + "".join(lines).encode() + _TAIL


def _sources(root: Path, *, full: bool = False) -> None:
    manifests: dict[str, list[str]] = defaultdict(list)
    for i, symbol in enumerate(_NAMES):
        name = Instrument(symbol)
        rows = (
            list(_quotes(name, i)) if full else [(HOLDOUT_START_MS - MINUTE_MS, 100000)]
        )
        for side, offset in (("bid", -1), ("ask", 1)):
            path = root / "dukascopy" / symbol / f"{symbol}-m1-{side}-2005-2025.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            body = _source(rows, offset)
            path.write_bytes(body)
            key = "MANIFEST.sha256" if symbol in _SHARED else "MANIFEST-fx3.sha256"
            manifests[key].append(f"{sha256(body).hexdigest()}  {symbol}/{path.name}\n")
    for key, lines in manifests.items():
        (root / "dukascopy" / key).write_text("".join(lines))


def _swaps(root: Path, patch: pytest.MonkeyPatch) -> None:
    template = dict.fromkeys(data._SWAP_HEADER, "0")
    template.update(
        swap_mode_name="SYMBOL_SWAP_MODE_POINTS", trade_contract_size="1", point="0.001"
    )
    rows = [*(f"{key}\tfixture" for key in data._SWAP_METADATA), "\t".join(template)]
    for symbol, name in data._SWAP_SYMBOLS.items():
        template.update(name=symbol, currency_profit=name.value[-3:].upper())
        rows.append("\t".join(template.values()))
    raw = ("\r\n".join(rows) + "\r\n").encode()
    path = root / runner._SWAP_PATH
    path.parent.mkdir()
    path.write_bytes(raw)
    patch.setattr(data, "_SWAP_SYMBOL_COUNT", len(data._SWAP_SYMBOLS))
    patch.setattr(data, "SWAP_SNAPSHOT_SHA256", sha256(raw).hexdigest())


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create tiny verified sources and a synthetic pinned swap TSV."""
    _sources(tmp_path)
    _swaps(tmp_path, monkeypatch)
    v2.extract(tmp_path)
    return tmp_path


def _bar(s: clock.ScheduledSession) -> clock.D1Bar:
    price = 500 + (s.ordinal * 17) % 101
    return clock.D1Bar(
        s, s.scheduled_minutes, 0, OHLC(price, price, price, price), Fraction(1)
    )


def test_candidates_equal_every_shared_v1_r2_field() -> None:
    """Match full records and decisions, including skipped and undefined dates."""
    window = outcome_v2.window()
    for name, sessions in v2_calendars().items():
        months = [s for s in sessions if s.is_month_end and s.interval.key >= _FIRST]
        omitted = {months[2].ordinal, months[4].ordinal - 21}
        bars = [_bar(s) for s in sessions if s.ordinal not in omitted]
        actual = v2._candidates(name, bars, window)
        assert [r.month_end_key for r in actual.records] == [
            s.interval.key for s in months
        ]
        assert {r.status for r in actual.records} == set(runner._RULE_COUNTS)
        if name.value in _SHARED:
            expected = rules.evaluate_rule(
                Rule.R2, runner._calendar(name, {}), bars, window.split
            )
            assert actual == expected


def _null_spy(members: Sequence[Member], fingerprint: str) -> NullInputs:
    assert [m.swap.instrument.value for m in members] == _NAMES
    assert len(fingerprint) == 64
    for m in members:
        points = m.result.checkpoints
        assert len(points) == _INTERVALS + 1
        assert len({p.mark.price for p in points if p.mark}) == len(points)
        assert len(m.result.fills) == 1
        assert len(list(m.minutes)) > len(points)
    return NullInputs("ok", None, "1/10000", 0, 800, null_config_v2())


def _json(path: Path) -> Payload:
    result: Payload = json.loads(path.read_bytes())
    assert path.read_bytes() == ledger._canonical(result) + b"\n"
    return result


def test_real_intervals_cli_and_stored_code_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use full IS checkpoints with distinct denominators and a stubbed null."""
    _sources(tmp_path, full=True)
    _swaps(tmp_path, monkeypatch)
    path = tmp_path / "L"
    out = tmp_path / "O"
    args = ["--ledger", str(path)]
    directory = ["--data-dir", str(tmp_path)]
    v2.main(["reserve", *args])
    v2.main(["extract", *directory])
    head = Mock(return_value="b" * 40)
    monkeypatch.setattr(runner, "_clean_head", head)
    monkeypatch.setattr(v2, "joint_null", _null_spy)
    v2.main(["run", *directory, *args])
    assert head.call_count == 2
    before = path.read_bytes()
    record = ledger.verify_ledger_v2(path).records[1]
    payload: Payload = record["payload"]
    assert payload["schema"] == "edgeproof-screen-family-v2-outcome-v1"
    assert payload["x1"]["status"] == "ok"
    assert len(payload["x1"]["score"]) > 4300
    assert payload["null"] == {
        "assignments": 800,
        "exceedances": 0,
        "p": "1/10000",
        "reason": None,
        "config": null_config_v2(),
    }
    monkeypatch.setattr(v2, "version", lambda _: "new")
    head.return_value = "d" * 40
    monkeypatch.setattr(data, "read_is", Mock(side_effect=AssertionError))
    monkeypatch.setattr(v2, "append_event_v2", Mock(side_effect=AssertionError))
    assert v2.run(tmp_path, path) == "already_recorded"
    v2.main(["report", *args, "--out", str(out)])
    report = _json(out)
    assert report["provenance"] == {
        **payload["provenance"],
        "fingerprint": record["fingerprint"],
    }
    assert report["provenance"]["commit"] == "b" * 40
    assert report["slot"]["promoted"] is True
    assert report["complete"] and report["ledger_head"] == record["record_hash"]
    assert path.read_bytes() == before


def test_exclusive_extract_and_strict_manifests(inputs: Path) -> None:
    root = inputs / "is-extracts-v2"
    assert not (inputs / "is-extracts").exists()
    expected = []
    for path in sorted(root.glob("*/*.csv")):
        source = (
            inputs
            / "dukascopy"
            / path.parent.name
            / path.name.replace("is-v1", "2005-2025")
        )
        assert path.read_bytes() + _TAIL == source.read_bytes()
        expected.append(
            f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}\n"
        )
    manifest = root / "IS-MANIFEST.sha256"
    assert len(expected) == 16 and manifest.read_bytes() == "".join(expected).encode()
    with pytest.raises(ValueError, match="already exist"):
        v2.extract(inputs)
    fx = inputs / "dukascopy/MANIFEST-fx3.sha256"
    fx.write_bytes((inputs / "dukascopy/MANIFEST.sha256").read_bytes())
    with pytest.raises(ValueError, match="unexpected"):
        v2.run(inputs, inputs / "L")
    manifest.write_bytes("".join(reversed(expected)).encode())
    with pytest.raises(ValueError, match="line 1"):
        v2.run(inputs, inputs / "L")


def test_reservation_required_and_family_mixing_rejected(inputs: Path) -> None:
    path = inputs / "L"
    for state in ("missing", "empty", "v1"):
        if state == "empty":
            path.touch()
        if state == "v1":
            ledger.append_event(
                path,
                ledger.LedgerEvent("family_reserved", ledger.family_manifest()),
                clock=runner._utc_second,
            )
        with pytest.raises(ValueError):
            v2.run(inputs, path)
        with pytest.raises(ValueError):
            v2.report(path, inputs / "O")
    assert not (inputs / "O").exists()
    with pytest.raises(ValueError):
        v2.reserve(path)


def test_unrecorded_disclosure_and_exclusive_output(tmp_path: Path) -> None:
    path, out = tmp_path / "L", tmp_path / "O"
    path.touch()
    v2.reserve(path)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        v2.reserve(path)
    v2.report(path, out)
    report = _json(out)
    assert report["schema"] == "edgeproof-screen-report-v2"
    assert report["disclosure"] == _DISCLOSURE
    assert not report["complete"] and report["provenance"] is None
    empty = {"display": None, "reason": None, "member": None}
    assert report["slot"] == {
        "slot_id": SLOT_ID_V2,
        "status": "defined",
        "recorded": False,
        "x1": empty,
        "x2": empty,
        "p": "1",
        "adjusted_p": "1",
        "reject": False,
        "promoted": False,
    }
    assert report["caveats"]["lookback_conservative"] == (
        "The quarter-block null is conservative when lookbacks span the same "
        "quarter of the prior year."
    )
    with pytest.raises(FileExistsError):
        v2.report(path, out)
    assert path.read_bytes() == before


def _payload() -> Payload:
    members = []
    for name in _NAMES:
        members.append(
            {
                "instrument": name,
                "bars": {"total": len(v2_calendars()[Instrument(name)]), "eligible": 4},
                "rule_records": {
                    "decided": 1,
                    "skipped_month_end": 180,
                    "undefined_lookback": 0,
                },
                "execution": {
                    "fills": 1,
                    "zero_spread_fills": 0,
                    "expired": 0,
                    "split_end": 0,
                    "no_orders": 0,
                    "wait_ms_max": 0,
                },
                "x1_issues": [],
                "x2_issues": [],
            }
        )
    score = {
        "status": "ok",
        "score": "0x1/0x1",
        "display": "1.000000",
        "reason": None,
        "member": None,
    }
    return {
        "schema": "edgeproof-screen-family-v2-outcome-v1",
        "slot_id": SLOT_ID_V2,
        "rule": "R2",
        "portfolio_id": "fx7xau",
        "members": members,
        "provenance": dict(_CODE),
        "window": runner._window_fields(outcome_v2.window()),
        "x1": score,
        "x2": score.copy(),
        "null": {
            "p": "1237/10000",
            "reason": None,
            "assignments": 780,
            "exceedances": 1236,
            "config": null_config_v2(),
        },
        "caveats": [*runner._CAVEAT_IDS, "lookback_conservative"],
    }


def _store(path: Path, payload: Payload, fp: str = _FP) -> None:
    v2.reserve(path)
    ledger.append_event_v2(
        path,
        ledger.LedgerEvent("outcome", payload, SLOT_ID_V2, fp),
        clock=runner._utc_second,
    )
    assert ledger.verify_ledger_v2(path).records[1]["payload"] == payload


def _absent(reason: str, member: str | None) -> Payload:
    return {
        "status": "inconclusive",
        "reason": reason,
        "member": member,
        "score": None,
        "display": None,
    }


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("schema", "edgeproof-screen-outcome-v2"),
        ("portfolio_id", "audusd"),
        ("extra", 0),
        ("provenance.commit", "B" * 40),
        ("provenance.engine_version", ""),
        ("window.score_start_ms", 0),
        ("x1.member", "eurusd"),
        ("x2.status", "inconclusive"),
        ("x1.display", "0.000000"),
        ("x2.score", "0x2/0x2"),
        ("x2.score", "0xf4240/0x1"),
        ("x2", _absent("no_fill", None)),
        ("x2", _absent("no_mark", "eurusd")),
        ("null.assignments", 779),
        ("null.exceedances", True),
        ("null.config.draws", 999),
        ("null.p", "10001/20000"),
        ("null.reason", "observed_inconclusive"),
        ("caveats", list(reversed([*runner._CAVEAT_IDS, "lookback_conservative"]))),
    ],
)
def test_hash_valid_invalid_outcomes(inputs: Path, key: str, bad: object) -> None:
    payload = _payload()
    target = payload
    *parents, field = key.split(".")
    for parent in parents:
        target = target[parent]
    target[field] = bad
    path, out = inputs / "L", inputs / "O"
    _store(path, payload)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="invalid outcome for R2.fx7xau"):
        v2.run(inputs, path)
    expected = (
        "probability string is too long"
        if key == "null.p"
        else "invalid outcome for R2.fx7xau"
    )
    with pytest.raises(ValueError, match=expected):
        v2.report(path, out)
    assert not out.exists() and path.read_bytes() == before


def test_member_order_and_issue_priority(tmp_path: Path) -> None:
    payload = _payload()
    members = payload["members"]
    members.reverse()
    _store(tmp_path / "reversed", payload)
    with pytest.raises(ValueError, match="expected audusd"):
        v2.report(tmp_path / "reversed", tmp_path / "O")
    members.reverse()
    for member, reason in zip(
        members,
        ("short_sample", "no_mark", "missing_mark", "missing_mark"),
        strict=False,
    ):
        member["x2_issues"] = [{"reason": reason, "timestamp_ms": HOLDOUT_START_MS}]
    for name, reason in (
        ("audusd", "short_sample"),
        ("eurusd", "no_mark"),
        ("nzdusd", "upstream_inconclusive"),
    ):
        payload["x2"] = _absent(reason, name)
        _store(tmp_path / name, payload)
        with pytest.raises(ValueError, match="gbpusd"):
            v2.report(tmp_path / name, tmp_path / "O")
    payload["x2"] = _absent("upstream_inconclusive", "gbpusd")
    _store(tmp_path / "valid", payload)
    v2.report(tmp_path / "valid", tmp_path / "O")
    assert _json(tmp_path / "O")["slot"]["x2"]["member"] == "gbpusd"


def test_no_fill_requires_every_member_flat(tmp_path: Path) -> None:
    payload = _payload()
    for member in payload["members"]:
        member["execution"].update(fills=0, expired=1, wait_ms_max=None)
    _store(tmp_path / "bad", payload)
    with pytest.raises(ValueError, match="no_fill"):
        v2.report(tmp_path / "bad", tmp_path / "O")
    payload["x1"] = payload["x2"] = _absent("no_fill", None)
    payload["null"].update(
        p="1", reason="observed_inconclusive", assignments=None, exceedances=None
    )
    _store(tmp_path / "valid", payload)
    v2.report(tmp_path / "valid", tmp_path / "O")
    assert not _json(tmp_path / "O")["slot"]["promoted"]


@pytest.mark.parametrize(
    ("p", "sign", "reject", "promoted"),
    [
        ("1237/10000", "", False, False),
        ("1/20", "", True, True),
        ("1/20", "-", True, False),
    ],
)
def test_exact_promotion_and_ten_character_probability(
    tmp_path: Path, p: str, sign: str, reject: bool, promoted: bool
) -> None:
    payload = _payload()
    payload["null"].update(p=p, exceedances=int(Fraction(p) * 10000) - 1)
    payload["x2"].update(score=f"{sign}0x1/0x1000000", display=f"{sign}0.000000")
    _store(tmp_path / "L", payload)
    v2.report(tmp_path / "L", tmp_path / "O")
    report = _json(tmp_path / "O")
    slot = report["slot"]
    assert slot["p"] == slot["adjusted_p"] == p
    assert slot["reject"] is reject and slot["promoted"] is promoted
    assert report["disclosure"] == _DISCLOSURE
    assert report["provenance"] == {**_CODE, "fingerprint": _FP}


def test_order_and_changed_inputs_before_prices(
    inputs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rebuild with old code only after parsing, binding all 32 digests."""
    root = inputs / "is-extracts-v2"
    path = inputs / "L"
    groups = v2._groups(
        v2._source_digests(inputs), v2._extract_digests(root), outcome_v2.window()
    )
    maps: Payload = groups
    assert maps["schema"] == "edgeproof-trial-fp-v2"
    reservation: Payload = ledger.family_manifest_v2()
    assert maps["slice"] == {
        "schedule_version": "et17-sched-v1",
        "rule_def_sha256": reservation["slots"][0]["sha256"],
        "first_key": "2006-12-29",
        "score_start_ms": clock.session_bin(_FIRST).close_ms,
        "split_start_ms": clock.session_bin(date(2006, 12, 28)).close_ms,
        "split_end_ms": HOLDOUT_START_MS,
    }
    assert maps["cost"] == {
        "version": "edgeproof-screen-cost-v1",
        "swap_sha256": data.SWAP_SNAPSHOT_SHA256,
    }
    assert maps["null"] == null_config_v2()
    assert maps["slot_id"] == SLOT_ID_V2
    assert maps["data"]["cut_ms"] == HOLDOUT_START_MS
    for key in ("source_sha256", "is_extract_sha256"):
        assert len(maps["data"][key]) == 16
    fp = ledger._digest(
        {**groups, "code": {"commit": "c" * 40, "engine_version": "old"}}
    )
    _store(path, _payload(), fp)
    trace = Mock()
    for module, name in (
        (v2, "_groups"),
        (v2, "verify_ledger_v2"),
        (runner, "probability_contract"),
        (outcome_v2, "parse"),
        (v2, "_fingerprint"),
    ):
        spy = Mock(wraps=getattr(module, name))
        trace.attach_mock(spy, name)
        monkeypatch.setattr(module, name, spy)
    monkeypatch.setattr(v2, "_evaluate", Mock(side_effect=AssertionError))
    monkeypatch.setattr(runner, "_clean_head", Mock(side_effect=AssertionError))
    assert v2.run(inputs, path) == "already_recorded"
    assert [call[0] for call in trace.mock_calls] == [
        "_groups",
        "verify_ledger_v2",
        "probability_contract",
        "parse",
        "_fingerprint",
    ]
    fx = inputs / "dukascopy/MANIFEST-fx3.sha256"
    original = fx.read_bytes()
    fx.write_bytes(b"f" * 64 + original[64:])
    with pytest.raises(ValueError, match="fingerprint conflict for R2.fx7xau"):
        v2.run(inputs, path)
    fx.write_bytes(original)
    csv = sorted(root.glob("*/*.csv"))[-1]
    csv.write_bytes(b"not prices")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        v2.run(inputs, path)
    manifest = root / "IS-MANIFEST.sha256"
    lines = manifest.read_bytes().splitlines(keepends=True)
    lines[-1] = sha256(csv.read_bytes()).hexdigest().encode() + lines[-1][64:]
    manifest.write_bytes(b"".join(lines))
    with pytest.raises(ValueError, match="fingerprint conflict for R2.fx7xau"):
        v2.run(inputs, path)


def test_invalid_new_null_and_head_drift_leave_reservation(
    inputs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = inputs / "L"
    v2.reserve(path)
    before = path.read_bytes()
    payload = _payload()
    monkeypatch.setattr(v2, "_evaluate", Mock(return_value=payload))
    monkeypatch.setattr(
        runner, "_clean_head", Mock(side_effect=["c" * 40, "c" * 40, "d" * 40])
    )
    payload["null"]["exceedances"] = 0
    with pytest.raises(ValueError, match="null p") as error:
        v2.run(inputs, path)
    assert error.value.__notes__ == ["slot R2.fx7xau"]
    payload["null"]["exceedances"] = 1236
    with pytest.raises(ValueError, match="HEAD changed"):
        v2.run(inputs, path)
    assert path.read_bytes() == before


def test_sparse_quotes_use_real_inconclusive_null(
    inputs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = inputs / "L"
    v2.reserve(path)
    monkeypatch.setattr(runner, "_clean_head", lambda: "c" * 40)
    assert v2.run(inputs, path) == "recorded"
    payload: Payload = ledger.verify_ledger_v2(path).records[1]["payload"]
    assert payload["x1"] == _absent("no_mark", "audusd")
    assert payload["null"]["reason"] == "observed_inconclusive"


def test_corruption_and_hash_valid_wrong_reservation(inputs: Path) -> None:
    path = inputs / "L"
    v2.reserve(path)
    raw = json.loads(path.read_bytes())
    raw["payload"]["null_version"] = "edgeproof-screen-null-v1"
    path.write_bytes(ledger._canonical(raw) + b"\n")
    with pytest.raises(ValueError, match="record hash"):
        v2.report(path, inputs / "O")
    del raw["record_hash"]
    raw["record_hash"] = ledger._digest(raw)
    path.write_bytes(ledger._canonical(raw) + b"\n")
    with pytest.raises(ValueError, match="null_version"):
        v2.run(inputs, path)
    with pytest.raises(ValueError, match="null_version"):
        v2.report(path, inputs / "O")
    assert not (inputs / "O").exists()


@pytest.mark.parametrize("group", ["slice", "cost", "null"])
def test_other_bound_inputs_conflict_before_evaluation(
    inputs: Path, group: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = inputs / "L"
    groups: Payload = v2._groups(
        v2._source_digests(inputs),
        v2._extract_digests(inputs / "is-extracts-v2"),
        outcome_v2.window(),
    )
    groups[group]["schedule_version" if group == "slice" else "version"] = "previous"
    _store(
        path,
        _payload(),
        v2._fingerprint(groups, runner.Provenance("c" * 40, "old", "3.14")),
    )
    monkeypatch.setattr(v2, "_evaluate", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="fingerprint conflict for R2.fx7xau"):
        v2.run(inputs, path)
