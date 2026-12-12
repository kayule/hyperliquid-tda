"""L1LogReg wrapper sanity tests."""

from __future__ import annotations

import numpy as np
import pytest

from tda_reversals.models.logreg import L1LogReg


def test_fit_predict_separable() -> None:
    rng = np.random.default_rng(7)
    n = 400
    # y depends on feature 0 only; features 1-4 are noise
    X = rng.normal(size=(n, 5))
    y = (X[:, 0] + 0.3 * rng.normal(size=n) > 0).astype(np.int64)

    model = L1LogReg(C=0.5).fit(X, y)
    proba = model.predict_proba(X)

    assert proba.shape == (n,)
    assert np.all((proba >= 0) & (proba <= 1))
    # the informative feature must be active; accuracy clearly above chance
    assert 0 in model.active_features
    acc = float(np.mean((proba > 0.5) == y))
    assert acc > 0.8


def test_l1_shrinks_noise_features() -> None:
    rng = np.random.default_rng(11)
    n = 600
    X = rng.normal(size=(n, 20))
    y = (X[:, 0] > 0).astype(np.int64)
    model = L1LogReg(C=0.05).fit(X, y)
    # strong regularization keeps the model sparse
    assert 1 <= len(model.active_features) <= 6


def test_nan_rejected() -> None:
    X = np.array([[1.0, np.nan], [0.0, 1.0]])
    y = np.array([0, 1])
    with pytest.raises(ValueError, match="NaN"):
        L1LogReg().fit(X, y)


def test_fixed_seed_is_independent_of_global_rng():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(300, 5))
    y = (X[:, 0] + rng.normal(size=300) > 0).astype(int)
    first = L1LogReg(C=0.1, random_state=17).fit(X, y).predict_proba(X)
    np.random.seed(123)  # noqa: NPY002
    second = L1LogReg(C=0.1, random_state=17).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(first, second)
