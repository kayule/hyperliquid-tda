"""Baseline classifier and scoring for Paper 2 (registered plan §8).

The registered primary analysis asks whether topological features lift held-out
PR-AUC over a plain microstructure baseline. The classifier is scikit-learn's
`HistGradientBoostingClassifier` (LightGBM-style histogram boosting with native
NaN handling). The same wrapper trains the baseline (microstructure only) and the
augmented model (microstructure plus persistence features), so the incremental
test is a like-for-like comparison.

Events are rare and clustered, so the headline metric is average precision
(PR-AUC); ROC-AUC and the Brier score are reported alongside.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


@dataclass
class GBTBaseline:
    """HistGradientBoosting wrapper with a fixed, registered configuration."""

    max_leaf_nodes: int = 31
    min_samples_leaf: int = 100
    learning_rate: float = 0.05
    max_iter: int = 300
    l2_regularization: float = 1.0
    # Early stopping is off: scikit-learn's internal holdout is a shuffled,
    # stratified split, which leaks serial correlation for clustered events.
    # A fixed max_iter is used instead.
    early_stopping: bool = False
    random_state: int = 42
    _model: HistGradientBoostingClassifier | None = None

    def fit(self, X: NDArray[np.float64], y: NDArray[np.int_]) -> GBTBaseline:
        """Fit a fresh classifier on (X, y) and return self."""
        self._model = HistGradientBoostingClassifier(
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            l2_regularization=self.l2_regularization,
            early_stopping=self.early_stopping,
            random_state=self.random_state,
        )
        self._model.fit(X, y)
        return self

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the predicted probability of the positive class per row."""
        if self._model is None:
            raise RuntimeError("fit before predict_proba")
        return self._model.predict_proba(X)[:, 1]


@dataclass(frozen=True)
class ScoreReport:
    """Held-out scores for one model on one fold."""

    pr_auc: float  # average precision — primary
    roc_auc: float
    brier: float
    base_rate: float  # positive-class prevalence on the test fold
    n: int
    n_pos: int


def score(y_true: NDArray[np.int_], p: NDArray[np.float64]) -> ScoreReport:
    """Compute the registered metrics on one test fold.

    PR-AUC is the primary metric; a random model's PR-AUC equals the base rate,
    which is the natural reference. On a fold with a single class both AUCs are
    NaN.
    """
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=np.float64)
    n = int(y_true.size)
    n_pos = int(y_true.sum())
    base_rate = n_pos / n if n else float("nan")
    if n_pos == 0 or n_pos == n:
        # degenerate fold: AUC/AP undefined
        return ScoreReport(
            float("nan"),
            float("nan"),
            float(brier_score_loss(y_true, p)) if n else float("nan"),
            base_rate,
            n,
            n_pos,
        )
    return ScoreReport(
        pr_auc=float(average_precision_score(y_true, p)),
        roc_auc=float(roc_auc_score(y_true, p)),
        brier=float(brier_score_loss(y_true, p)),
        base_rate=base_rate,
        n=n,
        n_pos=n_pos,
    )
