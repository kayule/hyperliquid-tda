"""Tests for analysis.statistical_tests.

Each test uses inputs with known answers (closed-form or pre-computed)
so failures are diagnosable.
"""

from __future__ import annotations

from math import erfc, sqrt
from statistics import mean, variance

import numpy as np
import pytest

from tda_reversals.analysis.statistical_tests import (
    bh_fdr_correction,
    delong_test,
    permutation_test,
)

# ---------- DeLong ----------


def test_delong_perfect_vs_random() -> None:
    """Perfect predictor (AUC=1) vs random (AUC≈0.5) -> very significant."""
    rng = np.random.default_rng(0)
    n = 400
    y = np.concatenate([np.ones(n // 2, dtype=int), np.zeros(n // 2, dtype=int)])
    perfect = y.astype(float) + rng.normal(0, 0.01, n)  # near-perfect ordering
    random_scores = rng.normal(0, 1, n)
    auc_a, auc_b, diff, p = delong_test(y, perfect, random_scores)
    assert auc_a > 0.99
    assert 0.4 < auc_b < 0.6
    assert diff > 0.4
    assert p < 1e-10


def test_delong_identical_scores_diff_zero_p_one() -> None:
    """Identical score arrays -> AUC diff = 0, p-value not significant."""
    rng = np.random.default_rng(1)
    n = 200
    y = (rng.random(n) > 0.5).astype(int)
    s = rng.normal(0, 1, n)
    auc_a, auc_b, diff, p = delong_test(y, s, s)
    assert auc_a == pytest.approx(auc_b)
    assert diff == 0.0
    assert p == pytest.approx(1.0)


def test_delong_auc_matches_sklearn() -> None:
    """DeLong's AUC computation must match sklearn.roc_auc_score."""
    pytest.importorskip("sklearn")
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(7)
    n = 500
    y = (rng.random(n) > 0.5).astype(int)
    s = rng.normal(0, 1, n)
    auc_a, _, _, _ = delong_test(y, s, s)
    sk_auc = float(roc_auc_score(y, s))
    assert auc_a == pytest.approx(sk_auc, abs=1e-9)


# ---------- permutation test ----------


def test_permutation_test_no_effect_high_p() -> None:
    """Two iid samples from same distribution -> not significant."""
    rng = np.random.default_rng(2)
    a = rng.normal(0, 1, 100)
    b = rng.normal(0, 1, 100)
    _, p = permutation_test(a, b, n_perms=2000, seed=2)
    assert p > 0.1


def test_permutation_test_strong_effect_low_p() -> None:
    """Big mean shift -> very low p-value."""
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, 100)
    b = rng.normal(2, 1, 100)
    obs, p = permutation_test(a, b, n_perms=2000, seed=3)
    assert obs < 0  # a.mean() - b.mean() should be very negative
    assert p < 0.01


def test_permutation_test_median_diff() -> None:
    """Median-diff statistic supported."""
    rng = np.random.default_rng(4)
    a = rng.normal(0, 1, 100)
    b = rng.normal(2, 1, 100)
    obs, p = permutation_test(a, b, n_perms=1000, seed=4, statistic="median_diff")
    assert obs < 0
    assert p < 0.05


# ---------- BH-FDR ----------


def test_bh_fdr_known_examples() -> None:
    """Hand-computed BH-FDR example.

    p-values: [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 1.000]
    q=0.05, n=10.
    Thresholds: 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050.
    sorted_p <= threshold:
      0.001<=0.005 T
      0.008<=0.010 T
      0.039<=0.015 F
      0.041<=0.020 F
      0.042<=0.025 F
      0.06 <=0.030 F
      ...
    largest True index = 1 -> reject first 2 sorted (p=0.001, 0.008).
    """
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 1.0])
    reject = bh_fdr_correction(p, q=0.05)
    expected = np.array(
        [True, True, False, False, False, False, False, False, False, False]
    )
    np.testing.assert_array_equal(reject, expected)


def test_bh_fdr_preserves_order_under_permutation() -> None:
    """Result should be invariant to input ordering (positions just shift)."""
    p = np.array([0.04, 0.001, 0.008, 1.0, 0.5])
    reject_orig = bh_fdr_correction(p, q=0.05)
    permuted = p[::-1]
    reject_perm = bh_fdr_correction(permuted, q=0.05)
    np.testing.assert_array_equal(reject_perm, reject_orig[::-1])


def test_bh_fdr_all_significant() -> None:
    p = np.array([0.001, 0.002, 0.003])
    reject = bh_fdr_correction(p, q=0.05)
    assert reject.all()


def test_bh_fdr_none_significant() -> None:
    p = np.array([0.5, 0.6, 0.7])
    reject = bh_fdr_correction(p, q=0.05)
    assert not reject.any()


@pytest.mark.parametrize("order", [list(range(8)), [4, 0, 6, 2, 7, 3, 5, 1]])
def test_delong_matches_pairwise_placement_reference_with_ties(order):
    """Check moderate p-values using pair comparisons, not the rank algorithm."""
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])[order]
    a = np.array([1, 2, 2, 4, 0, 1, 2, 3], dtype=float)[order]
    b = np.array([1, 2, 3, 3, 0, 2, 2, 4], dtype=float)[order]
    placements = []
    aucs = []
    for scores in (a, b):
        positive = scores[y == 1]
        negative = scores[y == 0]
        comparisons = [
            [1.0 if p > n else 0.5 if p == n else 0.0 for n in negative]
            for p in positive
        ]
        rows = [mean(row) for row in comparisons]
        columns = [mean(column) for column in zip(*comparisons)]
        placements.append((rows, columns))
        aucs.append(mean(rows))
    # Var(A - B) includes the paired covariance without using the production
    # formula or its midrank components: take variance of placement differences.
    positive_diffs = [x - y for x, y in zip(placements[0][0], placements[1][0])]
    negative_diffs = [x - y for x, y in zip(placements[0][1], placements[1][1])]
    var_diff = variance(positive_diffs) / 4 + variance(negative_diffs) / 4
    diff = aucs[0] - aucs[1]
    p = erfc(abs(diff) / sqrt(2 * var_diff))
    assert aucs == [21 / 32, 18 / 32]
    assert 0.4 < p < 0.5
    assert delong_test(y, a, b) == pytest.approx((*aucs, diff, p), abs=1e-14)
    assert delong_test(y, b, a) == pytest.approx(
        (aucs[1], aucs[0], -diff, p), abs=1e-14
    )


@pytest.mark.parametrize("statistic", ["mean_diff", "median_diff"])
def test_permutation_correction_uses_same_draws(statistic):
    a = np.array([0.0, 1.0, 2.0])
    b = np.array([2.0, 3.0, 5.0])
    kwargs = {"n_perms": 19, "seed": 7, "statistic": statistic}
    default = permutation_test(a, b, **kwargs)
    legacy = permutation_test(a, b, correction="legacy", **kwargs)
    corrected = permutation_test(a, b, correction="plus_one", **kwargs)
    assert default == legacy
    assert corrected[0] == legacy[0]
    assert corrected[1] == pytest.approx((legacy[1] * 19 + 1) / 20)
    if statistic == "mean_diff":
        # Frozen historical seed: 5 of 19 random arrangements exceed |7/3|.
        assert legacy == pytest.approx((-7 / 3, 5 / 19))
        assert corrected[1] == 0.3


def test_permutation_plus_one_prevents_zero_and_keeps_one():
    a, b = np.zeros(20), np.ones(20)
    assert permutation_test(a, b, n_perms=9)[1] == 0.0
    assert permutation_test(a, b, n_perms=9, correction="plus_one")[1] == 0.1
    assert permutation_test(a, a, n_perms=9, correction="plus_one")[1] == 1.0


@pytest.mark.parametrize("n_perms", [0, -1])
def test_permutation_rejects_nonpositive_draw_count(n_perms):
    with pytest.raises(ValueError, match="n_perms"):
        permutation_test(np.zeros(2), np.ones(2), n_perms=n_perms)


def test_permutation_rejects_unknown_correction():
    with pytest.raises(ValueError, match="correction"):
        permutation_test(np.zeros(2), np.ones(2), correction="unknown")
