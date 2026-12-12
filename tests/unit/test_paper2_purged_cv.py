"""Tests for paper2.purged_cv — purged, embargoed walk-forward."""

from __future__ import annotations

import numpy as np
import pytest

from tda_reversals.models.walk_forward import WalkForwardSplitter
from tda_reversals.paper2.purged_cv import (
    PurgedWalkForward,
    assert_no_leakage,
)

DAY = 86_400_000_000


def test_test_idx_within_test_span() -> None:
    # 1 fold: 2d train, 1d val, 1d test, step 1d over 4 days
    sp = WalkForwardSplitter(train_days=2, val_days=1, test_days=1, step_days=1)
    pwf = PurgedWalkForward(sp, label_lookahead_us=0, embargo_us=0)
    ts = np.arange(0, 4 * DAY, DAY // 24, dtype=np.int64)  # hourly decision pts
    folds = list(pwf.folds(ts, 0, 4 * DAY))
    assert len(folds) == 1
    f = folds[0]
    tt = ts[f.test_idx]
    assert (tt >= f.base.test_start_us).all() and (tt < f.base.test_end_us).all()


def test_purge_drops_train_label_windows_reaching_test() -> None:
    sp = WalkForwardSplitter(train_days=2, val_days=0, test_days=1, step_days=1)
    # no val buffer; test starts right after train. lookahead = 12h.
    lookahead = DAY // 2
    pwf = PurgedWalkForward(sp, label_lookahead_us=lookahead, embargo_us=0)
    ts = np.arange(0, 3 * DAY, DAY // 24, dtype=np.int64)
    f = next(iter(pwf.folds(ts, 0, 3 * DAY)))
    # every kept train point must finish its label window at/before test_start
    train_label_end = ts[f.train_idx] + lookahead
    assert (train_label_end <= f.base.test_start_us).all()
    assert_no_leakage(ts, f, lookahead)  # must not raise


def test_embargo_removes_extra_points() -> None:
    sp = WalkForwardSplitter(train_days=2, val_days=0, test_days=1, step_days=1)
    ts = np.arange(0, 3 * DAY, DAY // 24, dtype=np.int64)
    no_emb = next(iter(PurgedWalkForward(sp, 0, 0).folds(ts, 0, 3 * DAY)))
    with_emb = next(iter(PurgedWalkForward(sp, 0, DAY // 4).folds(ts, 0, 3 * DAY)))
    assert with_emb.train_idx.size < no_emb.train_idx.size


def test_assert_no_leakage_catches_bad_split() -> None:
    sp = WalkForwardSplitter(train_days=2, val_days=0, test_days=1, step_days=1)
    ts = np.arange(0, 3 * DAY, DAY // 24, dtype=np.int64)
    # build a fold with NO purge (lookahead 0) but then check against a big
    # lookahead -> leakage must be detected
    f = next(iter(PurgedWalkForward(sp, 0, 0).folds(ts, 0, 3 * DAY)))
    with pytest.raises(AssertionError):
        assert_no_leakage(ts, f, label_lookahead_us=DAY)  # labels reach into test


def test_assert_no_leakage_respects_embargo() -> None:
    # Regression check: the self-check must honor the embargo margin, not just
    # raw test_start overlap.
    sp = WalkForwardSplitter(train_days=2, val_days=0, test_days=1, step_days=1)
    ts = np.arange(0, 3 * DAY, DAY // 24, dtype=np.int64)
    f = next(iter(PurgedWalkForward(sp, 0, 0).folds(ts, 0, 3 * DAY)))
    # lookahead small enough to clear test_start but NOT the embargo band
    test_start = f.base.test_start_us
    last_train_ts = ts[f.train_idx].max()
    lookahead = test_start - last_train_ts  # label ends exactly at test_start
    assert_no_leakage(ts, f, lookahead, embargo_us=0)  # ok at the boundary
    with __import__("pytest").raises(AssertionError):
        assert_no_leakage(ts, f, lookahead, embargo_us=DAY // 12)  # embargo violated


def test_multiple_folds_walk_forward() -> None:
    sp = WalkForwardSplitter(train_days=2, val_days=0, test_days=1, step_days=1)
    pwf = PurgedWalkForward(sp, label_lookahead_us=0, embargo_us=0)
    ts = np.arange(0, 6 * DAY, DAY // 24, dtype=np.int64)
    folds = list(pwf.folds(ts, 0, 6 * DAY))
    assert len(folds) >= 2
    # test spans march forward
    starts = [f.base.test_start_us for f in folds]
    assert starts == sorted(starts) and len(set(starts)) == len(starts)
