"""Incremental-PR-AUC evaluation harness for Paper 2 (registered plan §8).

The registered primary analysis: does adding topological features (static PD or
zigzag) to the microstructure baseline lift held-out PR-AUC, evaluated with
purged, embargoed walk-forward CV? This harness is feature-agnostic — it takes a
baseline feature matrix and an "extra" feature matrix, fits a GBT on the baseline
and on baseline+extra per fold, and reports the per-fold and aggregate PR-AUC
lift, plus a shuffle negative control (extra features row-permuted -> lift must
collapse).

Leakage is enforced by `PurgedWalkForward` (purge reach = δ+W+H via
`tail_label.label_lookahead_us`) and re-checked per fold with `assert_no_leakage`.
Rows with non-finite labels (undeterminable decision points) are dropped from
both train and test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from tda_reversals.paper2.baselines import GBTBaseline, ScoreReport, score
from tda_reversals.paper2.purged_cv import PurgedWalkForward, assert_no_leakage


@dataclass(frozen=True)
class FoldScore:
    """Baseline and augmented scores on one fold."""

    fold_id: int
    baseline: ScoreReport
    augmented: ScoreReport
    lift: float  # augmented PR-AUC - baseline PR-AUC


@dataclass
class EvalResult:
    """Per-fold scores and the aggregate lift test."""

    folds: list[FoldScore]
    mean_lift: float
    se_lift: float
    t_stat: float
    p_two_sided: float
    shuffle_mean_lift: float | None

    def summary(self) -> str:
        """Return a one-line summary of the lift test."""
        n = len(self.folds)
        s = (
            f"folds={n}  mean_lift={self.mean_lift:+.4f}  se={self.se_lift:.4f}  "
            f"t={self.t_stat:+.2f}  p={self.p_two_sided:.3g}"
        )
        if self.shuffle_mean_lift is not None:
            s += f"  shuffle_mean_lift={self.shuffle_mean_lift:+.4f}"
        return s


def _fit_score(
    Xb_tr, Xa_tr, y_tr, Xb_te, Xa_te, y_te, factory
) -> tuple[ScoreReport, ScoreReport]:
    p_base = factory().fit(Xb_tr, y_tr).predict_proba(Xb_te)
    p_aug = factory().fit(Xa_tr, y_tr).predict_proba(Xa_te)
    return score(y_te, p_base), score(y_te, p_aug)


def _agg(lifts: list[float]) -> tuple[float, float, float, float]:
    """mean, se, one-sample t-stat, two-sided p of per-fold lifts."""
    a = np.asarray([x for x in lifts if np.isfinite(x)], dtype=np.float64)
    n = a.size
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    mean = float(a.mean())
    if n == 1:
        return mean, float("nan"), float("nan"), float("nan")
    se = float(a.std(ddof=1) / np.sqrt(n))
    if se == 0:
        return mean, 0.0, float("inf") if mean != 0 else 0.0, 0.0 if mean != 0 else 1.0
    from scipy.stats import t as _t

    tstat = mean / se
    p = float(2 * _t.sf(abs(tstat), df=n - 1))
    return mean, se, float(tstat), p


def evaluate_incremental(
    decision_ts: NDArray[np.int64],
    y: NDArray[np.float64],
    X_base: NDArray[np.float64],
    X_extra: NDArray[np.float64],
    pwf: PurgedWalkForward,
    data_start_us: int,
    data_end_us: int,
    model_factory=GBTBaseline,
    run_shuffle: bool = True,
    shuffle_seed: int = 0,
    min_test_pos: int = 5,
    min_train: int = 200,
) -> EvalResult:
    """Run the registered incremental-PR-AUC evaluation over purged folds.

    X_base and X_extra are row-aligned to decision_ts / y. The augmented model
    uses hstack(X_base, X_extra). A fold is skipped if its purged train is too
    small or its test fold has too few positives.
    """
    ts = np.asarray(decision_ts, dtype=np.int64)
    y = np.asarray(y, dtype=np.float64)
    lifts: list[float] = []
    fold_scores: list[FoldScore] = []

    for pf in pwf.folds(ts, data_start_us, data_end_us):
        assert_no_leakage(ts, pf, pwf.label_lookahead_us, pwf.embargo_us)
        tr = pf.train_idx[np.isfinite(y[pf.train_idx])]
        te = pf.test_idx[np.isfinite(y[pf.test_idx])]
        if tr.size < min_train or te.size == 0:
            continue
        y_tr = y[tr].astype(int)
        y_te = y[te].astype(int)
        if y_te.sum() < min_test_pos or y_tr.sum() == 0:
            continue
        Xb_tr, Xb_te = X_base[tr], X_base[te]
        Xa_tr = np.hstack([X_base[tr], X_extra[tr]])
        Xa_te = np.hstack([X_base[te], X_extra[te]])
        sb, sa = _fit_score(Xb_tr, Xa_tr, y_tr, Xb_te, Xa_te, y_te, model_factory)
        lift = sa.pr_auc - sb.pr_auc
        fold_scores.append(FoldScore(pf.fold_id, sb, sa, lift))
        lifts.append(lift)

    mean, se, tstat, p = _agg(lifts)

    shuffle_mean = None
    if run_shuffle and fold_scores:
        rng = np.random.default_rng(shuffle_seed)
        Xe_shuf = X_extra[rng.permutation(X_extra.shape[0])]
        shuf_lifts: list[float] = []
        for pf in pwf.folds(ts, data_start_us, data_end_us):
            tr = pf.train_idx[np.isfinite(y[pf.train_idx])]
            te = pf.test_idx[np.isfinite(y[pf.test_idx])]
            if tr.size < min_train or te.size == 0:
                continue
            y_tr = y[tr].astype(int)
            y_te = y[te].astype(int)
            if y_te.sum() < min_test_pos or y_tr.sum() == 0:
                continue
            Xb_tr, Xb_te = X_base[tr], X_base[te]
            Xa_tr = np.hstack([X_base[tr], Xe_shuf[tr]])
            Xa_te = np.hstack([X_base[te], Xe_shuf[te]])
            sb, sa = _fit_score(Xb_tr, Xa_tr, y_tr, Xb_te, Xa_te, y_te, model_factory)
            shuf_lifts.append(sa.pr_auc - sb.pr_auc)
        if shuf_lifts:
            shuffle_mean = float(np.mean(shuf_lifts))

    return EvalResult(fold_scores, mean, se, tstat, p, shuffle_mean)
