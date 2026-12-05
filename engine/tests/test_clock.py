"""Exercise the provisional XAU clock and scheduled D1/W1/H4 closes."""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from engine.clock import (
    LABEL,
    H4Bar,
    PeriodBar,
    build_d1_w1,
    build_h4,
    raw_to_et,
    session_dates_at,
)
from engine.data import Candles, read_candles_csv
from numpy.typing import NDArray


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
        ("2021-03-29T01:00", "2021-03-28T18:00"),
        ("2021-10-25T01:00", "2021-10-24T18:00"),
        ("2021-11-01T00:00", "2021-10-31T18:00"),
        ("2021-11-08T01:00", "2021-11-07T18:00"),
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
        ("2021-03-28T03:30", "nonexistent Europe/Athens"),
        ("2021-10-31T03:30", "ambiguous Europe/Athens"),
    ],
    ids=["gap", "fold"],
)
def test_raw_to_et_rejects_invalid_labels(raw: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        raw_to_et(datetime.fromisoformat(raw))


@pytest.mark.parametrize(
    ("raw", "et"),
    [
        pytest.param("2020-10-17T00:00", "2020-10-16 17:00", id="legacy-fri-1700"),
        pytest.param("2020-10-17T06:00", "2020-10-16 23:00", id="legacy-fri-2300"),
        pytest.param("2020-10-17T19:00", "2020-10-17 12:00", id="legacy-sat"),
        pytest.param("2020-10-19T00:00", "2020-10-18 17:00", id="legacy-sun-1700"),
        pytest.param("2020-10-19T00:59", "2020-10-18 17:59", id="legacy-sun-1759"),
        pytest.param("2021-03-19T23:00", "2021-03-19 17:00", id="athens-fri-1700"),
        pytest.param("2021-03-20T05:00", "2021-03-19 23:00", id="athens-fri-2300"),
        pytest.param("2021-03-20T18:00", "2021-03-20 12:00", id="athens-sat"),
        pytest.param("2021-03-21T23:00", "2021-03-21 17:00", id="athens-sun-1700"),
        pytest.param("2021-03-21T23:59", "2021-03-21 17:59", id="athens-sun-1759"),
    ],
)
def test_weekend_closure_rejects_et_labels(raw: str, et: str) -> None:
    with pytest.raises(ValueError, match=f"closed market time {et}:00 ET"):
        build_d1_w1(_candles(raw))


@pytest.mark.parametrize(
    ("raw", "et", "session_day", "week_start"),
    [
        pytest.param(
            "2020-10-16T23:00",
            "2020-10-16T16:00",
            "2020-10-16",
            "2020-10-12",
            id="legacy-fri-1600",
        ),
        pytest.param(
            "2020-10-19T01:00",
            "2020-10-18T18:00",
            "2020-10-19",
            "2020-10-19",
            id="legacy-sun-1800",
        ),
        pytest.param(
            "2020-10-20T00:00",
            "2020-10-19T17:00",
            "2020-10-20",
            "2020-10-19",
            id="legacy-mon-1700",
        ),
        pytest.param(
            "2021-03-19T22:00",
            "2021-03-19T16:00",
            "2021-03-19",
            "2021-03-15",
            id="athens-fri-1600",
        ),
        pytest.param(
            "2021-03-22T00:00",
            "2021-03-21T18:00",
            "2021-03-22",
            "2021-03-22",
            id="athens-sun-1800",
        ),
        pytest.param(
            "2021-03-22T23:00",
            "2021-03-22T17:00",
            "2021-03-23",
            "2021-03-22",
            id="athens-mon-1700",
        ),
    ],
)
def test_session_boundaries_accept_et_opens(
    raw: str, et: str, session_day: str, week_start: str
) -> None:
    candles = _candles(raw)
    assert raw_to_et(candles.ts[0]) == datetime.fromisoformat(et)

    result = build_d1_w1(candles)
    assert [bar.period_start for bar in result.d1] == [date.fromisoformat(session_day)]
    assert [bar.period_start for bar in result.w1] == [date.fromisoformat(week_start)]


def test_builder_rejects_overlapping_h1_opens_loaded_from_csv(tmp_path: Path) -> None:
    path = tmp_path / "overlapping.csv"
    path.write_text(
        "Date;Open;High;Low;Close;Volume\n"
        "2020.10.23 23:30;1;1;1;1;1\n"
        "2020.10.23 23:45;2;2;2;2;2\n",
        encoding="utf-8",
    )
    candles = read_candles_csv(path, volume_kind="tick", timezone=None)
    assert list(candles.ts) == [
        np.datetime64("2020-10-23T23:30", "m"),
        np.datetime64("2020-10-23T23:45", "m"),
    ]

    with pytest.raises(ValueError, match="H1 open 2020-10-23 16:30:00 ET.*whole hour"):
        build_d1_w1(candles)


def test_builder_rejects_single_off_hour_h1_open() -> None:
    with pytest.raises(ValueError, match="H1 open 2021-03-19 16:30:00 ET.*whole hour"):
        build_d1_w1(_candles("2021-03-19T22:30"))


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
            "2020-10-19T01:00",  # Sunday 18:00 ET belongs to Monday.
            "2020-10-19T02:00",
            "2020-10-19T23:00",  # Monday 16:00 ET closes at 17:00.
            "2020-10-20T00:00",  # Monday 17:00 ET belongs to Tuesday.
            "2020-10-23T23:00",  # Friday 16:00 ET closes the week.
            "2020-10-26T00:00",
        )
    )

    assert result.d1[0] == PeriodBar(date(2020, 10, 19), 101, 106, 99, 105, 6, 0, 2, 3)
    assert result.w1[0] == PeriodBar(date(2020, 10, 19), 101, 108, 99, 107, 15, 0, 4, 5)
    assert [bar.period_start for bar in result.d1] == [
        date(2020, 10, 19),
        date(2020, 10, 20),
        date(2020, 10, 23),
        date(2020, 10, 26),
    ]
    assert [bar.period_start for bar in result.w1] == [
        date(2020, 10, 19),
        date(2020, 10, 26),
    ]
    assert result.last_closed_d1 == (-1, -1, 0, 0, 2, 2)
    assert result.last_closed_w1 == (-1, -1, -1, -1, 0, 0)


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


def test_monday_h4_blocks_aggregate_observed_ohlcv() -> None:
    raw_sunday_open = datetime(2020, 10, 19, 1)
    candles = _candles(
        *((raw_sunday_open + timedelta(hours=hour)).isoformat() for hour in range(23))
    )

    result = build_h4(candles)

    monday = date(2020, 10, 19)
    assert result.h4 == (
        H4Bar(monday, 101, 106, 99, 105, 6, 0, 2, 3, 0, datetime(2020, 10, 18, 21)),
        H4Bar(monday, 104, 110, 102, 109, 22, 3, 6, 4, 1, datetime(2020, 10, 19, 1)),
        H4Bar(monday, 108, 114, 106, 113, 38, 7, 10, 4, 2, datetime(2020, 10, 19, 5)),
        H4Bar(monday, 112, 118, 110, 117, 54, 11, 14, 4, 3, datetime(2020, 10, 19, 9)),
        H4Bar(monday, 116, 122, 114, 121, 70, 15, 18, 4, 4, datetime(2020, 10, 19, 13)),
        H4Bar(monday, 120, 126, 118, 125, 86, 19, 22, 4, 5, datetime(2020, 10, 19, 17)),
    )


def test_monday_1700_open_joins_tuesday_block_zero() -> None:
    result = build_h4(
        _candles("2020-10-19T23:00", "2020-10-20T00:00", "2020-10-20T01:00")
    )

    assert [(bar.period_start, bar.block_index, bar.n_h1) for bar in result.h4] == [
        (date(2020, 10, 19), 5, 1),
        (date(2020, 10, 20), 0, 2),
    ]
    assert result.h4[1].first_h1_index == 1
    assert result.h4[1].scheduled_close == datetime(2020, 10, 19, 21)


def test_h4_becomes_visible_at_its_scheduled_close() -> None:
    result = build_h4(
        _candles(
            "2020-10-19T02:00",  # 19:00 ET
            "2020-10-19T03:00",  # 20:00 ET
            "2020-10-19T04:00",  # 21:00 ET
        )
    )

    assert result.last_closed_h4 == (-1, 0, 0)


def test_early_close_friday_h4_is_visible_on_sunday() -> None:
    result = build_h4(
        _candles(
            "2020-10-16T19:00",  # Friday 12:00 ET closes block 4.
            "2020-10-16T22:00",  # Friday 15:00 ET is the only row in block 5.
            "2020-10-19T01:00",  # Sunday 18:00 ET can see Friday block 5.
        )
    )

    friday = result.h4[1]
    assert friday.period_start == date(2020, 10, 16)
    assert friday.block_index == 5
    assert friday.n_h1 == 1
    assert friday.scheduled_close == datetime(2020, 10, 16, 17)
    assert result.last_closed_h4 == (0, 0, 1)


def test_h4_outage_omits_empty_blocks_and_keeps_latest_scheduled_close() -> None:
    result = build_h4(
        _candles(
            "2020-10-19T02:00",  # Sunday 19:00 ET ends before block 0 closes.
            "2020-10-19T12:00",  # Monday 05:00 ET sees block 0 after the outage.
            "2020-10-19T13:00",  # Monday 06:00 ET still sees block 0.
        )
    )

    assert [(bar.block_index, bar.n_h1) for bar in result.h4] == [(0, 1), (3, 2)]
    assert result.last_closed_h4 == (-1, 0, 0)


@pytest.mark.parametrize(
    ("sunday", "friday_raw", "sunday_raw"),
    [
        pytest.param(
            "2021-03-14", "2021-03-12T23:00", "2021-03-15T00:00", id="us-spring"
        ),
        pytest.param(
            "2021-11-07", "2021-11-05T22:00", "2021-11-08T01:00", id="us-fall"
        ),
        pytest.param(
            "2021-10-31", "2021-10-29T23:00", "2021-11-01T00:00", id="discordant"
        ),
    ],
)
def test_h4_schedule_keeps_et_hours_across_dst_weeks(
    sunday: str, friday_raw: str, sunday_raw: str
) -> None:
    raw_start = datetime.fromisoformat(sunday_raw)
    candles = _candles(
        friday_raw,
        *((raw_start + timedelta(hours=hour)).isoformat() for hour in range(23)),
    )
    sunday_start = datetime.fromisoformat(sunday)
    monday_start = sunday_start + timedelta(days=1)
    expected_opens = [
        sunday_start.replace(hour=17),
        sunday_start.replace(hour=21),
        monday_start.replace(hour=1),
        monday_start.replace(hour=5),
        monday_start.replace(hour=9),
        monday_start.replace(hour=13),
    ]

    result = build_h4(candles)

    friday, *monday_bars = result.h4
    assert friday.scheduled_close == (sunday_start - timedelta(days=2)).replace(hour=17)
    assert [bar.n_h1 for bar in monday_bars] == [3, 4, 4, 4, 4, 4]
    duration = timedelta(hours=4)
    assert [bar.scheduled_close for bar in monday_bars] == [
        opening + duration for opening in expected_opens
    ]
    ny = ZoneInfo("America/New_York")
    for opening, bar in zip(expected_opens, monday_bars, strict=True):
        start_utc = opening.replace(tzinfo=ny).astimezone(UTC)
        close_utc = bar.scheduled_close.replace(tzinfo=ny).astimezone(UTC)
        assert close_utc - start_utc == duration


def test_h1_session_dates_match_d1_and_map_entry_fill_indices() -> None:
    candles = _candles(
        "2020-10-19T01:00", "2020-10-19T23:00", "2020-10-20T00:00", "2020-10-20T01:00"
    )
    dates = build_h4(candles).session_dates
    expected = [
        day.period_start for day in build_d1_w1(candles).d1 for _ in range(day.n_h1)
    ]

    assert dates.dtype == np.dtype("datetime64[D]")
    assert dates.tolist() == expected
    assert dates[0] == np.datetime64("2020-10-19")
    np.testing.assert_array_equal(
        session_dates_at(dates, np.array([[3, 0, 3]], dtype=np.uint32)),
        np.array([["2020-10-20", "2020-10-19", "2020-10-20"]], dtype="datetime64[D]"),
    )
    assert session_dates_at(dates, np.array([], dtype=np.int64)).size == 0


@pytest.mark.parametrize(
    ("indices", "reason"),
    [
        pytest.param(np.array([-1]), "H1 index -1 outside", id="negative"),
        pytest.param(np.array([1]), "H1 index 1 outside", id="out-of-range"),
        pytest.param(np.array([0.0]), "expected integer H1 indices", id="float"),
        pytest.param(np.array([True]), "expected integer H1 indices", id="bool"),
    ],
)
def test_session_dates_at_rejects_invalid_indices(
    indices: NDArray[np.generic], reason: str
) -> None:
    dates = build_h4(_candles("2020-10-19T01:00")).session_dates
    with pytest.raises(ValueError, match=reason):
        session_dates_at(dates, indices)


@pytest.mark.parametrize(
    ("labels", "reason"),
    [
        pytest.param(("2021-03-19T22:30",), "must be on a whole hour", id="off-hour"),
        pytest.param(
            ("2020-10-19T02:00", "2020-10-19T01:00"), "must be after", id="decreasing"
        ),
    ],
)
def test_h4_rejects_invalid_et_opens_like_d1_w1(
    labels: tuple[str, ...], reason: str
) -> None:
    candles = _candles(*labels)
    with pytest.raises(ValueError, match=reason) as existing:
        build_d1_w1(candles)
    with pytest.raises(ValueError) as h4:
        build_h4(candles)
    assert str(h4.value) == str(existing.value)
