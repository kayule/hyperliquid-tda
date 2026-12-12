"""Tests for models.walk_forward."""

from __future__ import annotations

import polars as pl

from tda_reversals.models.walk_forward import WalkForwardSplitter

US_PER_DAY = 86_400_000_000


def _ts(day: int) -> int:
    return day * US_PER_DAY


def test_fold_count_90_days_default_config() -> None:
    """35 train + 7 val + 7 test = 49 day window; sliding by 7 days.

    On 90 days, first fold ends at day 49. Subsequent folds start at day 7, 14, ...
    Last fold fits if test_end <= 90.
        fold 0: train [0, 35) val [35, 42) test [42, 49)   ok
        fold 1: train [7, 42) val [42, 49) test [49, 56)   ok
        ...
        fold k: test_end = 49 + 7k.
    Fits while 49 + 7k <= 90 -> k <= 5.857 -> k in {0..5}, so 6 folds.
    """
    splitter = WalkForwardSplitter()
    folds = list(splitter.split(0, _ts(90)))
    assert len(folds) == 6


def test_fold_count_180_days_default_config() -> None:
    """On 180 days: 49 + 7k <= 180 -> k <= 18.71 -> 19 folds."""
    splitter = WalkForwardSplitter()
    folds = list(splitter.split(0, _ts(180)))
    assert len(folds) == 19


def test_folds_are_strictly_forward_walking() -> None:
    """Train, validation and test windows are ordered, and folds move forward."""
    splitter = WalkForwardSplitter()
    prev_test_start = None
    for fold in splitter.split(0, _ts(90)):
        assert fold.train_end_us == fold.val_start_us
        assert fold.val_end_us == fold.test_start_us
        assert fold.train_start_us < fold.train_end_us
        if prev_test_start is not None:
            assert fold.test_start_us > prev_test_start
        prev_test_start = fold.test_start_us


def test_no_leakage_train_val_test_disjoint() -> None:
    """Within a fold, train / val / test slices are disjoint and contiguous."""
    splitter = WalkForwardSplitter()
    for fold in splitter.split(0, _ts(60)):
        assert fold.train_end_us <= fold.val_start_us
        assert fold.val_end_us <= fold.test_start_us
        # contiguous (no gaps)
        assert fold.train_end_us == fold.val_start_us
        assert fold.val_end_us == fold.test_start_us


def test_covers_classifies_timestamps_correctly() -> None:
    splitter = WalkForwardSplitter()
    first_fold = next(splitter.split(0, _ts(90)))
    assert first_fold.covers(_ts(10)) == "train"
    assert first_fold.covers(_ts(35)) == "val"
    assert first_fold.covers(_ts(45)) == "test"
    assert first_fold.covers(_ts(50)) == "outside"


def test_slice_df_filters_correctly() -> None:
    splitter = WalkForwardSplitter()
    first_fold = next(splitter.split(0, _ts(90)))
    df = pl.DataFrame(
        {
            "timestamp": [_ts(d) for d in [5, 10, 35, 38, 43, 60]],
            "x": [1, 2, 3, 4, 5, 6],
        }
    )
    train_slice = splitter.slice_df(df, first_fold, "train")
    val_slice = splitter.slice_df(df, first_fold, "val")
    test_slice = splitter.slice_df(df, first_fold, "test")
    assert train_slice["x"].to_list() == [1, 2]
    assert val_slice["x"].to_list() == [3, 4]
    assert test_slice["x"].to_list() == [5]


def test_n_folds_matches_split_iterator() -> None:
    splitter = WalkForwardSplitter()
    folds = list(splitter.split(0, _ts(180)))
    assert splitter.n_folds(0, _ts(180)) == len(folds)


def test_custom_configuration() -> None:
    """Custom train, validation and test sizes work."""
    splitter = WalkForwardSplitter(train_days=14, val_days=3, test_days=3, step_days=3)
    folds = list(splitter.split(0, _ts(40)))
    # window = 20 days; sliding by 3.
    # fold k test_end = 20 + 3k. fits while <= 40 -> k <= 6.67 -> 7 folds.
    assert len(folds) == 7
    assert folds[0].train_end_us - folds[0].train_start_us == 14 * US_PER_DAY
