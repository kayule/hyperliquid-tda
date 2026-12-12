"""L1-penalized logistic regression on z-scored features.

The L1 penalty also selects features, which replaces VIF pruning.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass
class L1LogReg:
    """L1-penalized logistic regression with a built-in z-scorer.

    Features are z-scored with statistics fitted on the training data and
    frozen afterwards. Callers must impute NaNs before `fit` and
    `predict_proba`. This wrapper does not add missingness indicators.
    ``random_state=None`` preserves the historical solver behavior; set an
    integer for reproducible fits within the same numerical environment.
    """

    C: float = 1.0  # inverse of regularization strength
    max_iter: int = 5000
    random_state: int | None = None
    _scaler_mean: NDArray[np.float64] | None = field(
        default=None, init=False, repr=False
    )
    _scaler_std: NDArray[np.float64] | None = field(
        default=None, init=False, repr=False
    )
    _model: object | None = field(default=None, init=False, repr=False)

    def fit(self, X: NDArray[np.float64], y: NDArray[np.int_]) -> L1LogReg:
        """Fit the scaler and the model on training data and return self."""
        from sklearn.linear_model import LogisticRegression

        if np.isnan(X).any():
            raise ValueError("X contains NaN; impute before fit")
        self._scaler_mean = X.mean(axis=0)
        std = X.std(axis=0)
        self._scaler_std = np.where(std > 0, std, 1.0)
        Xz = (X - self._scaler_mean) / self._scaler_std
        # l1_ratio=1.0 is a pure L1 penalty (scikit-learn >= 1.8)
        self._model = LogisticRegression(
            solver="liblinear",
            l1_ratio=1.0,
            C=self.C,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self._model.fit(Xz, y)
        return self

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return P(y=1) per row."""
        if self._model is None:
            raise RuntimeError("fit() first")
        if np.isnan(X).any():
            raise ValueError("X contains NaN; impute before predict")
        Xz = (X - self._scaler_mean) / self._scaler_std
        return self._model.predict_proba(Xz)[:, 1]

    @property
    def active_features(self) -> NDArray[np.int_]:
        """Indices of features with non-zero coefficient."""
        if self._model is None:
            raise RuntimeError("fit() first")
        return np.flatnonzero(self._model.coef_[0] != 0.0)
