"""Statistical tests used by both papers.

- `delong_test`: paired DeLong test on the difference of two AUCs
- `permutation_test`: two-sample permutation test
- `bh_fdr_correction`: Benjamini-Hochberg false-discovery-rate control
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import stats

# ---------- Mann-Whitney style helpers for DeLong ----------


def _midrank(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute midranks of x. Used inside DeLong."""
    sorted_idx = np.argsort(x, kind="mergesort")
    sorted_x = x[sorted_idx]
    n = len(x)
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        # midrank of tied block
        midrank = (i + j - 1) / 2.0 + 1.0  # 1-based ranks
        ranks[sorted_idx[i:j]] = midrank
        i = j
    return ranks


def _fast_delong_components(
    y_true: NDArray[np.int_], scores: NDArray[np.float64]
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Return AUC, V_10 (per positive) and V_01 (per negative) for one score.

    AUC via Mann-Whitney U::

        AUC = (R_pos.sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

    where R_pos are midranks of positives among all samples.

    Structural components per Sun & Xu (2014) fast DeLong::

        tx = ranks of positives in pos+neg
        ty = ranks of negatives in pos+neg
        tz = ranks of positives among positives only
        tw = ranks of negatives among negatives only
        V_10[i] = (tx[i] - tz[i]) / n_neg     (placement value of i-th positive)
        V_01[j] = 1 - (ty[j] - tw[j]) / n_pos (placement value of j-th negative)
    """
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("DeLong requires both positive and negative samples")

    s_pos = scores[pos_mask]
    s_neg = scores[neg_mask]
    all_scores = np.concatenate([s_pos, s_neg])

    tx = _midrank(all_scores)[:n_pos]  # ranks of positives among all
    ty = _midrank(all_scores)[n_pos:]  # ranks of negatives among all
    tz = _midrank(s_pos)  # ranks of positives among positives only
    tw = _midrank(s_neg)  # ranks of negatives among negatives only

    auc = (tx.sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    v10 = (tx - tz) / n_neg
    v01 = 1.0 - (ty - tw) / n_pos
    return auc, v10, v01


def delong_test(
    y_true: NDArray[np.int_],
    y_score_a: NDArray[np.float64],
    y_score_b: NDArray[np.float64],
) -> tuple[float, float, float, float]:
    """Paired DeLong test on the AUC difference of two scores on the same labels.

    Parameters
    ----------
    y_true : ndarray of int
        Binary labels (0/1).
    y_score_a, y_score_b : ndarray of float
        The two score vectors, aligned with `y_true`.

    Returns
    -------
    auc_a, auc_b, auc_diff, p_value : float
        Both AUCs, their difference (a - b) and the two-sided p-value.
    """
    if len(y_true) != len(y_score_a) or len(y_true) != len(y_score_b):
        raise ValueError("y_true, y_score_a, y_score_b must have same length")
    auc_a, v10_a, v01_a = _fast_delong_components(y_true, y_score_a)
    auc_b, v10_b, v01_b = _fast_delong_components(y_true, y_score_b)
    n_pos = len(v10_a)
    n_neg = len(v01_a)

    s_aa = np.var(v10_a, ddof=1) / n_pos + np.var(v01_a, ddof=1) / n_neg
    s_bb = np.var(v10_b, ddof=1) / n_pos + np.var(v01_b, ddof=1) / n_neg
    cov_v10 = np.cov(v10_a, v10_b, ddof=1)[0, 1]
    cov_v01 = np.cov(v01_a, v01_b, ddof=1)[0, 1]
    s_ab = cov_v10 / n_pos + cov_v01 / n_neg

    var_diff = s_aa + s_bb - 2.0 * s_ab
    if var_diff <= 0:
        return float(auc_a), float(auc_b), float(auc_a - auc_b), 1.0

    z = (auc_a - auc_b) / np.sqrt(var_diff)
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    return float(auc_a), float(auc_b), float(auc_a - auc_b), float(p)


# ---------- permutation test ----------


def permutation_test(
    sample_a: NDArray[np.float64],
    sample_b: NDArray[np.float64],
    n_perms: int = 10_000,
    statistic: str = "mean_diff",
    seed: int = 42,
    *,
    correction: Literal["legacy", "plus_one"] = "legacy",
) -> tuple[float, float]:
    """Two-sample permutation test.

    Parameters
    ----------
    sample_a, sample_b : ndarray of float
        1-D arrays of observations.
    n_perms : int
        Number of label permutations.
    statistic : {"mean_diff", "median_diff"}
        Test statistic, computed as a - b.
    seed : int
        Seed of the permutation generator.
    correction : {"legacy", "plus_one"}, default="legacy"
        "legacy" returns exceedances / n_perms, preserving the historical
        estimator and its possible zero p-values. "plus_one" returns
        (exceedances + 1) / (n_perms + 1), including the observed arrangement
        for a nonzero Monte Carlo p-value. Both modes use identical draws.

    Returns
    -------
    observed : float
        The statistic on the observed samples.
    p_value : float
        Two-sided permutation p-value.
    """
    if correction not in ("legacy", "plus_one"):
        raise ValueError("correction must be 'legacy' or 'plus_one'")
    if n_perms < 1:
        raise ValueError("n_perms must be positive")
    rng = np.random.default_rng(seed)
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    combined = np.concatenate([a, b])
    n_a = len(a)

    def stat(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
        if statistic == "mean_diff":
            return float(x.mean() - y.mean())
        if statistic == "median_diff":
            return float(np.median(x) - np.median(y))
        raise ValueError(f"unknown statistic: {statistic}")

    observed = stat(a, b)
    null = np.empty(n_perms)
    for r in range(n_perms):
        rng.shuffle(combined)
        null[r] = stat(combined[:n_a], combined[n_a:])
    # two-sided p-value
    exceedances = np.abs(null) >= abs(observed)
    if correction == "plus_one":
        p = float((np.count_nonzero(exceedances) + 1) / (n_perms + 1))
    else:
        p = float(exceedances.mean())
    return float(observed), p


# ---------- BH-FDR correction ----------


def bh_fdr_correction(
    p_values: NDArray[np.float64], q: float = 0.05
) -> NDArray[np.bool_]:
    """Benjamini-Hochberg FDR control at level q.

    Parameters
    ----------
    p_values : ndarray of float
        The p-values of the family of tests.
    q : float
        Target false-discovery rate.

    Returns
    -------
    ndarray of bool
        Same shape as `p_values`, True where the null is rejected.
    """
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=bool)
    sorted_idx = np.argsort(p, kind="mergesort")
    sorted_p = p[sorted_idx]
    thresholds = q * np.arange(1, n + 1) / n
    below = sorted_p <= thresholds
    if not below.any():
        return np.zeros(n, dtype=bool)
    # largest index where p_k <= q*k/n; reject all up to and including k
    k = int(np.where(below)[0].max())
    reject_sorted = np.zeros(n, dtype=bool)
    reject_sorted[: k + 1] = True
    result = np.zeros(n, dtype=bool)
    result[sorted_idx] = reject_sorted
    return result
