"""Tests for paper2.evaluation — incremental-PR-AUC harness."""

from __future__ import annotations

import numpy as np

from tda_reversals.models.walk_forward import WalkForwardSplitter
from tda_reversals.paper2.baselines import GBTBaseline
from tda_reversals.paper2.evaluation import evaluate_incremental
from tda_reversals.paper2.purged_cv import PurgedWalkForward

DAY = 86_400_000_000


def _light():
    return GBTBaseline(max_iter=60, min_samples_leaf=20)


def _make(n_days=4, per_day=288, extra_coef=2.0, seed=0):
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    ts = np.linspace(0, n_days * DAY, n, endpoint=False).astype(np.int64)
    base = rng.normal(size=n)
    extra = rng.normal(size=n)  # independent of base
    logit = 2.0 * base + extra_coef * extra - 1.5
    p = 1 / (1 + np.exp(-logit))
    y = (rng.uniform(size=n) < p).astype(float)
    return ts, y, base.reshape(-1, 1), extra.reshape(-1, 1)


def _pwf():
    sp = WalkForwardSplitter(train_days=2, val_days=0, test_days=1, step_days=1)
    return PurgedWalkForward(sp, label_lookahead_us=0, embargo_us=0)


def _pwf_purged(lookahead_us, embargo_us):
    sp = WalkForwardSplitter(train_days=2, val_days=0, test_days=1, step_days=1)
    return PurgedWalkForward(sp, label_lookahead_us=lookahead_us, embargo_us=embargo_us)


def test_informative_extra_lifts_pr_auc_and_shuffle_collapses() -> None:
    ts, y, Xb, Xe = _make(extra_coef=2.0, seed=1)
    res = evaluate_incremental(
        ts,
        y,
        Xb,
        Xe,
        _pwf(),
        0,
        4 * DAY,
        model_factory=_light,
        run_shuffle=True,
        shuffle_seed=3,
    )
    assert len(res.folds) >= 2
    assert res.mean_lift > 0.0  # real signal helps
    assert res.shuffle_mean_lift is not None
    assert res.shuffle_mean_lift < res.mean_lift  # breaking alignment kills it


def test_noise_extra_does_not_lift() -> None:
    rng = np.random.default_rng(7)
    ts, y, Xb, _ = _make(extra_coef=0.0, seed=2)
    Xe_noise = rng.normal(size=(len(y), 1))  # pure noise, unrelated to y
    res = evaluate_incremental(
        ts,
        y,
        Xb,
        Xe_noise,
        _pwf(),
        0,
        4 * DAY,
        model_factory=_light,
        run_shuffle=False,
    )
    assert len(res.folds) >= 2
    # noise must not produce a meaningful positive lift
    assert res.mean_lift < 0.05


def test_summary_string() -> None:
    ts, y, Xb, Xe = _make(seed=4)
    res = evaluate_incremental(
        ts, y, Xb, Xe, _pwf(), 0, 4 * DAY, model_factory=_light, run_shuffle=False
    )
    s = res.summary()
    assert "mean_lift" in s and "folds=" in s


def test_harness_runs_and_purges_under_realistic_lookahead() -> None:
    """The harness works, and purges, under a non-trivial look-ahead and embargo.

    The registered run uses a delta+W+H look-ahead with an H embargo, not the 0/0
    of the other tests here. This exercises the harness's own purge path
    (including its per-fold assert_no_leakage), not just the splitter.
    """
    ts, y, Xb, Xe = _make(extra_coef=2.0, seed=5)
    HOUR = DAY // 24
    # informative feature still lifts, and shuffle still collapses, under a real purge
    res = evaluate_incremental(
        ts,
        y,
        Xb,
        Xe,
        _pwf_purged(2 * HOUR, HOUR),
        0,
        4 * DAY,
        model_factory=_light,
        run_shuffle=True,
        shuffle_seed=3,
    )
    assert len(res.folds) >= 2
    assert res.mean_lift > 0.0
    assert res.shuffle_mean_lift is not None
    assert res.shuffle_mean_lift < res.mean_lift

    # the purge is actually active: at least one fold loses train points to the
    # look-ahead/embargo relative to the no-purge case (points near the test boundary).
    sp = WalkForwardSplitter(train_days=2, val_days=0, test_days=1, step_days=1)
    folds0 = list(
        PurgedWalkForward(sp, label_lookahead_us=0, embargo_us=0).folds(ts, 0, 4 * DAY)
    )
    foldsL = list(
        PurgedWalkForward(sp, label_lookahead_us=2 * HOUR, embargo_us=HOUR).folds(
            ts, 0, 4 * DAY
        )
    )
    assert len(folds0) == len(foldsL) >= 2
    assert any(fL.train_idx.size < f0.train_idx.size for f0, fL in zip(folds0, foldsL))
