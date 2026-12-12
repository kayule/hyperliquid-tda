"""Shared Paper 1 feature encoding and explicit median-imputation modes.

Historical scripts impute each frame independently. Use ``train_test_matrices``
with its default mode for new analyses: test data then cannot fit preprocessing.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

PD_FEATURES = [
    "book_h0_max",
    "book_h0_total",
    "book_h0_entropy",
    "book_h1_max",
    "flow_h0_max",
    "flow_h0_total",
    "flow_h0_entropy",
]

LEAK_COLS = {
    "timestamp",
    "side",
    "price",
    "ticker",
    "filled",
    "fill_time_us",
    "fill_is_sweep",
    "drift_bps",
    "event_ret_bps",
    "label",
    "label_eventtime",
    "hour_of_day_utc",
    "est_fill_prob",
    "day_tag",
}


def encode(df: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """Encode session and queue features, excluding outcomes from predictors."""
    df = df.with_columns(
        [
            (2 * np.pi * pl.col("hour_of_day_utc") / 24).sin().alias("hour_sin"),
            (2 * np.pi * pl.col("hour_of_day_utc") / 24).cos().alias("hour_cos"),
            pl.col("is_weekend").cast(pl.Float64),
            pl.col("time_since_last_sign_flip_us").cast(pl.Float64),
            pl.col("queue_at_submission").log1p().alias("log1p_queue_at_submission"),
            pl.col("opp_queue_at_submission")
            .log1p()
            .alias("log1p_opp_queue_at_submission"),
        ]
    ).to_dummies(columns=["session"])
    fc = [
        c
        for c in df.columns
        if c not in LEAK_COLS
        and c
        not in (
            "queue_at_submission",
            "opp_queue_at_submission",
            "is_weekend",
            "time_since_last_sign_flip_us",
        )
        and df.schema[c]
        in (pl.Float64, pl.Float32, pl.Int8, pl.Int32, pl.Int64, pl.UInt8, pl.Boolean)
    ]
    df = df.with_columns([pl.col(c).cast(pl.Float64) for c in fc])
    return df, sorted(fc)


def median_matrix(df: pl.DataFrame, cols: list[str], *, medians=None):
    """Return a numeric matrix with NaNs replaced by column medians.

    Without ``medians``, fit medians on this frame (the historical behavior).
    All-missing columns use zero. No missingness indicators are added.
    """
    X = df.select(cols).to_numpy().astype(np.float64, copy=True)
    if medians is None:
        medians = np.nanmedian(X, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
    ii = np.where(np.isnan(X))
    X[ii] = np.take(medians, ii[1])
    return X


def train_test_matrices(
    train: pl.DataFrame,
    test: pl.DataFrame,
    cols: list[str],
    *,
    mode: Literal["train", "historical"] = "train",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Impute train/test matrices using an explicit fitting policy.

    ``train`` freezes train medians for both frames; ``historical`` independently
    fits each frame's medians to reproduce the original Paper 1 scripts.
    """
    if mode not in ("train", "historical"):
        raise ValueError(f"Unknown imputation mode: {mode}")
    if mode == "historical":
        return median_matrix(train, cols), median_matrix(test, cols)
    medians = np.nanmedian(train.select(cols).to_numpy(), axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    return (
        median_matrix(train, cols, medians=medians),
        median_matrix(test, cols, medians=medians),
    )
