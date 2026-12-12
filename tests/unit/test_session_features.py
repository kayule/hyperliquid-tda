"""Tests for features.session."""

from __future__ import annotations

import polars as pl

from tda_reversals.features.session import compute_session_features

US_PER_HOUR = 3_600_000_000
US_PER_DAY = 86_400_000_000


def test_session_hour_extraction() -> None:
    """1970-01-01 00:00:00 UTC corresponds to timestamp 0, hour 0."""
    df = pl.DataFrame(
        {"timestamp": [0, 6 * US_PER_HOUR, 14 * US_PER_HOUR, 22 * US_PER_HOUR]}
    )
    out = compute_session_features(df)
    assert out["hour_of_day_utc"].to_list() == [0, 6, 14, 22]


def test_session_categorization() -> None:
    """Asia [0,8), eu [8,14), us [14,21), off [21,24)."""
    timestamps = [
        0 * US_PER_HOUR,  # 00 -> asia
        7 * US_PER_HOUR,  # 07 -> asia
        8 * US_PER_HOUR,  # 08 -> eu
        13 * US_PER_HOUR,  # 13 -> eu
        14 * US_PER_HOUR,  # 14 -> us
        20 * US_PER_HOUR,  # 20 -> us
        21 * US_PER_HOUR,  # 21 -> off
        23 * US_PER_HOUR,  # 23 -> off
    ]
    df = pl.DataFrame({"timestamp": timestamps})
    out = compute_session_features(df)
    assert out["session"].to_list() == [
        "asia",
        "asia",
        "eu",
        "eu",
        "us",
        "us",
        "off",
        "off",
    ]


def test_weekend_detection() -> None:
    """Saturday and Sunday are weekend days; the Unix epoch was a Thursday.

    Thursday Jan 1 1970 = day 0
    Saturday Jan 3 1970 = day 2 -> weekend
    Sunday Jan 4 1970 = day 3 -> weekend
    Monday Jan 5 1970 = day 4 -> weekday
    """
    timestamps = [
        0 * US_PER_DAY,  # Thu
        1 * US_PER_DAY,  # Fri
        2 * US_PER_DAY,  # Sat
        3 * US_PER_DAY,  # Sun
        4 * US_PER_DAY,  # Mon
    ]
    df = pl.DataFrame({"timestamp": timestamps})
    out = compute_session_features(df)
    assert out["is_weekend"].to_list() == [False, False, True, True, False]


def test_preserves_extra_columns() -> None:
    df = pl.DataFrame({"timestamp": [0], "order_id": [42], "side": ["buy"]})
    out = compute_session_features(df)
    assert out["order_id"].to_list() == [42]
    assert out["side"].to_list() == ["buy"]
    assert "hour_of_day_utc" in out.columns
