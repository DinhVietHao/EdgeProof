"""Exercise the provisional XAU clock and scheduled D1/W1 closes."""

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from engine.clock import LABEL, PeriodBar, build_d1_w1, raw_to_et
from engine.data import Candles


def _candles(*labels: str) -> Candles:
    values = np.arange(1, len(labels) + 1, dtype=np.float64)
    return Candles(
        ts=np.array(labels, dtype="datetime64[m]"),
        open=values + 100,
        high=values + 103,
        low=values + 98,
        close=values + 102,
        volume=values,
        volume_kind="tick",
        timezone=None,
        source_sha256="synthetic",
    )


@pytest.mark.parametrize(
    ("raw", "et"),
    [
        ("2020-10-23T23:00", "2020-10-23T16:00"),
        ("2020-10-26T00:00", "2020-10-25T18:00"),
        ("2021-03-15T00:00", "2021-03-14T18:00"),
        ("2021-03-22T00:00", "2021-03-21T18:00"),
        ("2021-03-29T00:00", "2021-03-28T17:00"),
        ("2021-10-25T00:00", "2021-10-24T17:00"),
        ("2021-11-01T00:00", "2021-10-31T18:00"),
        ("2021-11-08T00:00", "2021-11-07T17:00"),
    ],
    ids=[
        "pre-cutoff",
        "cutoff-week",
        "us-spring-transition-week",
        "second-spring-discordant-week",
        "athens-spring-transition-week",
        "pre-fall-transition-week",
        "fall-discordant-week",
        "us-fall-transition-week",
    ],
)
def test_raw_to_et_maps_cutoff_and_us_eu_dst_weeks(raw: str, et: str) -> None:
    assert raw_to_et(np.datetime64(raw, "m")) == datetime.fromisoformat(et)


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("2020-10-24T12:00", "closed market time"),
        ("2021-03-20T12:00", "closed market time"),
        ("2021-03-21T22:59", "closed market time"),
        ("2021-03-28T03:30", "nonexistent Europe/Athens"),
        ("2021-10-31T03:30", "ambiguous Europe/Athens"),
    ],
    ids=["legacy-saturday", "athens-saturday", "sunday-before-open", "gap", "fold"],
)
def test_raw_to_et_rejects_invalid_labels(raw: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        raw_to_et(datetime.fromisoformat(raw))


@pytest.mark.parametrize(
    ("zone", "utc", "wall", "offset_h"),
    [
        ("Europe/Athens", "2021-03-28T00:59", "2021-03-28T02:59", 2),
        ("Europe/Athens", "2021-03-28T01:00", "2021-03-28T04:00", 3),
        ("Europe/Athens", "2021-10-31T00:59", "2021-10-31T03:59", 3),
        ("Europe/Athens", "2021-10-31T01:00", "2021-10-31T03:00", 2),
        ("America/New_York", "2021-03-14T06:59", "2021-03-14T01:59", -5),
        ("America/New_York", "2021-03-14T07:00", "2021-03-14T03:00", -4),
        ("America/New_York", "2021-11-07T05:59", "2021-11-07T01:59", -4),
        ("America/New_York", "2021-11-07T06:00", "2021-11-07T01:00", -5),
    ],
    ids=[
        "athens-before-spring",
        "athens-after-spring",
        "athens-before-fall",
        "athens-after-fall",
        "ny-before-spring",
        "ny-after-spring",
        "ny-before-fall",
        "ny-after-fall",
    ],
)
def test_zoneinfo_offsets_at_known_transition_instants(
    zone: str, utc: str, wall: str, offset_h: int
) -> None:
    instant = datetime.fromisoformat(utc).replace(tzinfo=UTC)
    local = instant.astimezone(ZoneInfo(zone))
    assert local.replace(tzinfo=None) == datetime.fromisoformat(wall)
    assert local.utcoffset() == timedelta(hours=offset_h)


def test_session_bars_aggregate_ohlcv_and_turn_over_at_1700_et() -> None:
    assert LABEL == "open"
    result = build_d1_w1(
        _candles(
            "2020-10-19T00:00",  # Sunday 17:00 ET belongs to Monday.
            "2020-10-19T01:00",
            "2020-10-19T23:00",  # Monday 16:00 ET closes at 17:00.
            "2020-10-20T00:00",  # Monday 17:00 ET belongs to Tuesday.
            "2020-10-23T23:00",  # Friday 16:00 ET closes the week.
            "2020-10-24T00:00",  # Friday 17:00 ET is outside Monday–Friday W1.
            "2020-10-26T00:00",
        )
    )

    assert result.d1[0] == PeriodBar(date(2020, 10, 19), 101, 106, 99, 105, 6, 0, 2, 3)
    assert result.w1[0] == PeriodBar(date(2020, 10, 19), 101, 108, 99, 107, 15, 0, 4, 5)
    assert [bar.period_start for bar in result.d1] == [
        date(2020, 10, 19),
        date(2020, 10, 20),
        date(2020, 10, 23),
        date(2020, 10, 24),
        date(2020, 10, 26),
    ]
    assert [bar.period_start for bar in result.w1] == [
        date(2020, 10, 19),
        date(2020, 10, 26),
    ]
    assert result.last_closed_d1 == (-1, -1, 0, 0, 2, 2, 3)
    assert result.last_closed_w1 == (-1, -1, -1, -1, 0, 0, 0)


def test_early_close_friday_waits_for_scheduled_d1_and_w1_close() -> None:
    result = build_d1_w1(
        _candles("2004-06-17T23:00", "2004-06-18T22:00", "2004-06-21T01:00")
    )

    assert [bar.period_start for bar in result.d1] == [
        date(2004, 6, 17),
        date(2004, 6, 18),
        date(2004, 6, 21),
    ]
    assert [bar.period_start for bar in result.w1] == [
        date(2004, 6, 14),
        date(2004, 6, 21),
    ]
    assert result.last_closed_d1 == (0, 0, 1)
    assert result.last_closed_w1 == (-1, -1, 0)


def test_sep_oct_outage_omits_empty_days_and_weeks() -> None:
    result = build_d1_w1(
        _candles("2025-09-12T23:00", "2025-10-15T07:00", "2025-10-15T23:00")
    )

    assert [(bar.period_start, bar.n_h1) for bar in result.d1] == [
        (date(2025, 9, 12), 1),
        (date(2025, 10, 15), 2),
    ]
    assert [bar.period_start for bar in result.w1] == [
        date(2025, 9, 8),
        date(2025, 10, 13),
    ]
    assert result.last_closed_d1 == (0, 0, 1)
    assert result.last_closed_w1 == (0, 0, 0)


def test_january_outage_keeps_partial_periods_with_scheduled_closes() -> None:
    result = build_d1_w1(
        _candles(
            "2026-01-09T23:00",
            "2026-01-12T23:00",
            "2026-01-13T14:00",
            "2026-01-22T18:00",
            "2026-01-22T23:00",
        )
    )

    assert [(bar.period_start, bar.n_h1) for bar in result.d1] == [
        (date(2026, 1, 9), 1),
        (date(2026, 1, 12), 1),
        (date(2026, 1, 13), 1),
        (date(2026, 1, 22), 2),
    ]
    assert [(bar.period_start, bar.n_h1) for bar in result.w1] == [
        (date(2026, 1, 5), 1),
        (date(2026, 1, 12), 2),
        (date(2026, 1, 19), 2),
    ]
    assert result.last_closed_d1 == (0, 1, 1, 2, 3)
    assert result.last_closed_w1 == (0, 0, 0, 1, 1)
