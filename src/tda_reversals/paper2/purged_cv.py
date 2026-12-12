"""Purged, embargoed walk-forward CV for Paper 2 (registered plan §6).

Paper 2 features use a trailing window and labels use a forward window
(embargo + prediction horizon), so a decision point's information spans time on
both sides. A naive train/test split leaks: a train sample whose forward label
window reaches into the test period shares labelled information with the test
fold. Purging (Lopez de Prado) drops those train samples; an embargo adds a
further gap so serially-correlated samples just before the test fold are also
removed.

This wraps Paper 1's `WalkForwardSplitter` for fold geometry and applies the
purge + embargo to the decision-time index. Forward-walking: train precedes
test, so the binding leak is a train label window reaching forward into (or
within embargo of) the test span.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from tda_reversals.models.walk_forward import Fold, WalkForwardSplitter


@dataclass(frozen=True)
class PurgedFold:
    """Decision-time index arrays for one purged fold."""

    fold_id: int
    train_idx: NDArray[np.int64]
    test_idx: NDArray[np.int64]
    base: Fold


@dataclass
class PurgedWalkForward:
    """Purged and embargoed walk-forward over decision timestamps.

    Parameters
    ----------
    splitter : WalkForwardSplitter
        Provides the base (train, val, test) day geometry.
    label_lookahead_us : int
        How far a label window reaches forward from a decision time. This is
        delta + W + H, not delta + W: onset detection at the far end of the
        prediction window reads H further. Derive it with
        `tail_label.label_lookahead_us`. A train point t is purged if
        t + lookahead lands within `embargo_us` of the test span.
    embargo_us : int, default 0
        Extra gap subtracted from the test start when purging.
    """

    splitter: WalkForwardSplitter
    label_lookahead_us: int
    embargo_us: int = 0

    def folds(
        self, decision_ts: NDArray[np.int64], data_start_us: int, data_end_us: int
    ) -> Iterator[PurgedFold]:
        """Yield purged folds over a sorted array of decision timestamps."""
        ts = np.asarray(decision_ts, dtype=np.int64)
        for base in self.splitter.split(data_start_us, data_end_us):
            test_mask = (ts >= base.test_start_us) & (ts < base.test_end_us)
            # train candidates: strictly before the test span
            cand = (ts >= base.train_start_us) & (ts < base.train_end_us)
            # purge: drop train points whose forward label window reaches into
            # (test_start - embargo, ...). i.e. keep only those that finish
            # their label window at or before the embargoed test start.
            horizon_end = ts + self.label_lookahead_us
            keep = horizon_end <= (base.test_start_us - self.embargo_us)
            train_mask = cand & keep
            yield PurgedFold(
                fold_id=base.fold_id,
                train_idx=np.flatnonzero(train_mask).astype(np.int64),
                test_idx=np.flatnonzero(test_mask).astype(np.int64),
                base=base,
            )


def assert_no_leakage(
    decision_ts: NDArray[np.int64],
    fold: PurgedFold,
    label_lookahead_us: int,
    embargo_us: int = 0,
) -> None:
    """Raise if a train label window ends within `embargo_us` of the test span.

    This re-checks the purge; pass the lookahead and embargo the splitter was
    built with.
    """
    if fold.train_idx.size == 0 or fold.test_idx.size == 0:
        return
    ts = np.asarray(decision_ts, dtype=np.int64)
    train_label_end = ts[fold.train_idx] + label_lookahead_us
    test_start = ts[fold.test_idx].min()
    if train_label_end.max() > test_start - embargo_us:
        raise AssertionError(
            f"leakage: a train label window ends at {train_label_end.max()} "
            f"which is past the embargoed test start {test_start - embargo_us}"
        )
