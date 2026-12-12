"""Time-of-day features.

Session boundaries, in UTC hours:

- asia: [0, 8)
- eu: [8, 14)
- us: [14, 21)
- off: [21, 24)
"""

from __future__ import annotations

import polars as pl

_US_PER_HOUR = 3_600_000_000


def compute_session_features(submission_times: pl.DataFrame) -> pl.DataFrame:
    """Add hour-of-day, session and weekend columns.

    Parameters
    ----------
    submission_times : pl.DataFrame
        Frame with at least an int64 ``timestamp`` column (microseconds, UTC).
        All other columns are preserved.

    Returns
    -------
    pl.DataFrame
        The input plus ``hour_of_day_utc`` (int in [0, 23]), ``session`` (one of
        "asia", "eu", "us", "off") and ``is_weekend`` (Saturday or Sunday, UTC).
    """
    if "timestamp" not in submission_times.columns:
        raise ValueError("submission_times must have a `timestamp` column")

    out = submission_times.with_columns(
        ((pl.col("timestamp") // _US_PER_HOUR) % 24)
        .cast(pl.Int32)
        .alias("hour_of_day_utc"),
    )

    out = out.with_columns(
        pl.when(pl.col("hour_of_day_utc") < 8)
        .then(pl.lit("asia"))
        .when(pl.col("hour_of_day_utc") < 14)
        .then(pl.lit("eu"))
        .when(pl.col("hour_of_day_utc") < 21)
        .then(pl.lit("us"))
        .otherwise(pl.lit("off"))
        .alias("session"),
    )

    # weekday: UNIX epoch (1970-01-01) was Thursday (weekday 3 in Python's
    # Monday=0 convention). Compute weekday via day-of-epoch arithmetic.
    days_since_epoch = pl.col("timestamp") // (86_400_000_000)
    weekday = ((days_since_epoch + 3) % 7).cast(pl.Int32)  # Monday=0
    out = out.with_columns((weekday >= 5).alias("is_weekend"))

    return out
