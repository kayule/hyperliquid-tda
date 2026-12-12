"""Walk-forward splitter with train, validation and test windows.

The defaults are 35 training days, 7 validation days and 7 test days, sliding by
7 days. The split only walks forward in time: there is no shuffling, and no data
from a later window reaches an earlier one.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import polars as pl

_US_PER_DAY = 86_400_000_000


@dataclass(frozen=True)
class Fold:
    """A single walk-forward split."""

    train_start_us: int
    train_end_us: int
    val_start_us: int
    val_end_us: int
    test_start_us: int
    test_end_us: int
    fold_id: int

    def covers(self, ts_us: int) -> str:
        """Return which slice ts_us belongs to: train / val / test / outside."""
        if self.train_start_us <= ts_us < self.train_end_us:
            return "train"
        if self.val_start_us <= ts_us < self.val_end_us:
            return "val"
        if self.test_start_us <= ts_us < self.test_end_us:
            return "test"
        return "outside"


@dataclass
class WalkForwardSplitter:
    """Generates walk-forward folds over a data time range."""

    train_days: int = 35
    val_days: int = 7
    test_days: int = 7
    step_days: int = 7

    def split(self, data_start_us: int, data_end_us: int) -> Iterator[Fold]:
        """Yield folds, sliding the whole window forward by `step_days` each time.

        Test windows do not overlap when `step_days >= test_days`. The last fold
        ends at or before `data_end_us`.
        """
        train_us = self.train_days * _US_PER_DAY
        val_us = self.val_days * _US_PER_DAY
        test_us = self.test_days * _US_PER_DAY
        step_us = self.step_days * _US_PER_DAY

        fold_id = 0
        train_start = data_start_us
        while True:
            train_end = train_start + train_us
            val_start = train_end
            val_end = val_start + val_us
            test_start = val_end
            test_end = test_start + test_us
            if test_end > data_end_us:
                break
            yield Fold(
                train_start_us=train_start,
                train_end_us=train_end,
                val_start_us=val_start,
                val_end_us=val_end,
                test_start_us=test_start,
                test_end_us=test_end,
                fold_id=fold_id,
            )
            fold_id += 1
            train_start += step_us

    def n_folds(self, data_start_us: int, data_end_us: int) -> int:
        """Return number of folds the splitter will yield for the given range."""
        return sum(1 for _ in self.split(data_start_us, data_end_us))

    def slice_df(self, df: pl.DataFrame, fold: Fold, slice_name: str) -> pl.DataFrame:
        """Return the rows of `df` that fall in one slice of `fold`.

        `slice_name` is "train", "val" or "test"; `df` needs an int64
        ``timestamp`` column in microseconds since the epoch.
        """
        if slice_name == "train":
            start, end = fold.train_start_us, fold.train_end_us
        elif slice_name == "val":
            start, end = fold.val_start_us, fold.val_end_us
        elif slice_name == "test":
            start, end = fold.test_start_us, fold.test_end_us
        else:
            raise ValueError(f"unknown slice: {slice_name}")
        return df.filter((pl.col("timestamp") >= start) & (pl.col("timestamp") < end))
