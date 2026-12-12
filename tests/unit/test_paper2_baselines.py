"""Tests for paper2.baselines — GBT wrapper + PR-AUC scoring."""

from __future__ import annotations

import numpy as np

from tda_reversals.paper2.baselines import (
    GBTBaseline,
    score,
)


def test_score_perfect_separation() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    r = score(y, p)
    assert r.pr_auc == 1.0
    assert r.roc_auc == 1.0
    assert r.base_rate == 0.5
    assert r.n_pos == 2


def test_score_degenerate_all_negative() -> None:
    y = np.array([0, 0, 0])
    p = np.array([0.1, 0.2, 0.3])
    r = score(y, p)
    assert np.isnan(r.pr_auc)  # AP undefined with no positives
    assert r.n_pos == 0
    assert np.isfinite(r.brier)


def test_score_constant_predictor_equals_base_rate() -> None:
    y = np.array([0, 1, 0, 1, 0, 1])
    r = score(y, np.full(6, 0.5))  # a constant score has AP equal to the base rate
    assert np.isclose(r.pr_auc, r.base_rate)


def test_gbt_learns_separable_signal() -> None:
    rng = np.random.default_rng(0)
    n = 600
    X = rng.normal(size=(n, 4))
    # label depends on a nonlinear combo of features
    y = ((X[:, 0] * X[:, 1] + X[:, 2] ** 2) > 1.0).astype(int)
    Xtr, ytr = X[:400], y[:400]
    Xte, yte = X[400:], y[400:]
    model = GBTBaseline(max_iter=100).fit(Xtr, ytr)
    p = model.predict_proba(Xte)
    r = score(yte, p)
    assert r.roc_auc > 0.7  # clearly beats chance on a learnable signal
    assert p.shape == (len(yte),)


def test_gbt_handles_nan() -> None:
    rng = np.random.default_rng(1)
    n = 400
    X = rng.normal(size=(n, 3))
    X[::7, 0] = np.nan  # sprinkle NaNs — HGB handles natively
    y = (X[:, 1] > 0).astype(int)
    model = GBTBaseline(max_iter=60).fit(X[:300], y[:300])
    p = model.predict_proba(X[300:])
    assert np.isfinite(p).all()
