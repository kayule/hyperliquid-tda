"""Label-free tail mid-move onset target for Paper 2 (registered plan §4).

The aegis archive has no liquidation flags or open interest, so Paper 2 does not
label "cascades". It labels a fully computable tail mid-move onset:

- Sample the mid on a uniform grid (as of the last book snapshot at or before
  each grid time).
- H-horizon log return r_H(s) = log m(s+H) - log m(s).
- Tail threshold theta_H = q-th percentile of |r_H| on the training fold only,
  frozen and then applied unchanged to validation and test.
- Tail event at s: |r_H(s)| >= theta_H, in either direction.
- Onset at s: a tail event at s where the preceding non-overlapping H-window was
  not a tail event (|r_H(s-H)| < theta_H). This labels the start of a burst, not
  its continuation.
- Decision-time label y(t) = 1 iff an onset occurs in (t+delta, t+delta+W], where
  delta is the embargo (default H) and W the prediction window (default H).
  y(t) = NaN if the prediction window runs past the data.

All thresholds are computed on training data and frozen; the embargo guarantees
that the features at t cannot see the move that defines the label (§6).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tda_reversals.data.aegis_loader import BookSnapshots


@dataclass(frozen=True)
class TailLabelConfig:
    """Frozen tail-onset label parameters (registered plan §4)."""

    grid_step_us: int = 1_000_000  # uniform grid step (default 1s)
    horizon_us: int = 30_000_000  # H (default 30s)
    quantile: float = 0.99  # tail threshold quantile on |r_H|
    embargo_us: int | None = None  # delta; None -> = horizon_us
    pred_window_us: int | None = None  # W; None -> = horizon_us

    @property
    def delta_us(self) -> int:
        """Embargo delta in microseconds (the horizon unless set)."""
        return self.horizon_us if self.embargo_us is None else self.embargo_us

    @property
    def window_us(self) -> int:
        """Prediction window W in microseconds (the horizon unless set)."""
        return self.horizon_us if self.pred_window_us is None else self.pred_window_us


def label_lookahead_us(cfg: TailLabelConfig) -> int:
    """Return the furthest-forward reach of a decision label: delta + W + H.

    A label y(t) depends on onsets in (t+delta, t+delta+W], and the onset at the
    far end s = t+delta+W needs r_H[s] = log m(s+H) - log m(s), i.e. mid data H
    further still. The total forward reach is therefore delta + W + H, not
    delta + W. Use it for `PurgedWalkForward.label_lookahead_us`, so that the
    purge covers onset detection's own H-step reach (§6).
    """
    return cfg.delta_us + cfg.window_us + cfg.horizon_us


def _validate_grid_multiples(cfg: TailLabelConfig) -> None:
    """Check the invariants that guard against leakage.

    The embargo delta must be at least the horizon H, and every horizon must be a
    whole multiple of the grid step, so that truncation to grid steps can never
    shave the no-leakage gap.
    """
    step = cfg.grid_step_us
    if cfg.delta_us < cfg.horizon_us:
        raise ValueError(
            f"embargo delta ({cfg.delta_us}) must be >= horizon H ({cfg.horizon_us}) "
            "to keep the feature window from seeing the labelling move (plan §6)"
        )
    for name, v in (
        ("horizon_us", cfg.horizon_us),
        ("delta_us", cfg.delta_us),
        ("window_us", cfg.window_us),
    ):
        if v % step != 0:
            raise ValueError(
                f"{name}={v} must be a whole multiple of grid_step_us={step}"
            )


def build_uniform_mid_grid(
    book: BookSnapshots, start_us: int, end_us: int, step_us: int
) -> tuple[np.ndarray, np.ndarray]:
    """As-of mid on a uniform grid over [start_us, end_us).

    Each grid point takes the mid of the latest snapshot at or before it
    (no look-ahead). Returns (ts_grid, mid_grid); mid is NaN before the first
    snapshot.
    """
    ts_grid = np.arange(start_us, end_us, step_us, dtype=np.int64)
    # index of latest snapshot <= each grid point
    idx = np.searchsorted(book.ts, ts_grid, side="right") - 1
    mid = np.full(len(ts_grid), np.nan, dtype=np.float64)
    ok = idx >= 0
    mid_all = (book.bid_px[:, 0] + book.ask_px[:, 0]) / 2.0
    mid[ok] = mid_all[idx[ok]]
    return ts_grid, mid


def forward_log_return(mid_grid: np.ndarray, horizon_steps: int) -> np.ndarray:
    """Return r_H[i] = log(mid[i+h]) - log(mid[i]) on the grid.

    NaN where i+h is out of range or either mid is non-positive or NaN.
    """
    n = len(mid_grid)
    r = np.full(n, np.nan, dtype=np.float64)
    if horizon_steps <= 0 or horizon_steps >= n:
        return r
    m0 = mid_grid[: n - horizon_steps]
    m1 = mid_grid[horizon_steps:]
    good = np.isfinite(m0) & np.isfinite(m1) & (m0 > 0) & (m1 > 0)
    rr = np.full(len(m0), np.nan, dtype=np.float64)
    rr[good] = np.log(m1[good]) - np.log(m0[good])
    r[: n - horizon_steps] = rr
    return r


def tail_threshold(r_H: np.ndarray, train_mask: np.ndarray, quantile: float) -> float:
    """Return theta_H, the `quantile` of the finite |r_H| on training grid points.

    Raises if the training fold has no finite returns.
    """
    vals = np.abs(r_H[train_mask])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise ValueError("no finite |r_H| on the train mask to set a threshold")
    return float(np.quantile(vals, quantile))


def tail_events_and_onsets(
    r_H: np.ndarray, theta: float, horizon_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (event, onset) boolean arrays over the grid.

    event[s] = |r_H[s]| >= theta (NaN r_H -> False).
    onset[s] = event[s] and not event[s-horizon_steps] (the preceding
    non-overlapping H-window). The first `horizon_steps` points cannot be
    onsets (no preceding window) and are False.
    """
    event = np.isfinite(r_H) & (np.abs(r_H) >= theta)
    onset = np.zeros_like(event, dtype=bool)
    if horizon_steps < len(event):
        prev_event = event[: len(event) - horizon_steps]
        onset[horizon_steps:] = event[horizon_steps:] & ~prev_event
    return event, onset


def label_decision_points(
    ts_grid: np.ndarray, onset: np.ndarray, cfg: TailLabelConfig
) -> np.ndarray:
    """y(t) over the grid: 1 iff an onset falls in (t+delta, t+delta+W].

    NaN where the prediction window (t+delta, t+delta+W] extends past the last
    grid point (insufficient future to determine the label).
    """
    step = cfg.grid_step_us
    delta_steps = cfg.delta_us // step
    window_steps = cfg.window_us // step
    h = cfg.horizon_us // step
    n = len(ts_grid)
    y = np.full(n, np.nan, dtype=np.float64)
    onset_idx = np.flatnonzero(onset)
    for i in range(n):
        lo = i + delta_steps  # exclusive lower
        hi = i + delta_steps + window_steps  # inclusive upper
        # onset[s] is only reliable for s <= n-1-h (it needs r_H[s] = mid[s+h]);
        # for s past that, the labeler forces onset False, which would otherwise
        # masquerade as a genuine 0. So a decision label is determinable only if
        # its whole window reaches no further than the last reliable onset index.
        if hi > n - 1 - h:
            break  # prediction window outruns reliable onsets -> stays NaN
        # onset in (lo, hi]  ==  indices lo+1 .. hi
        left = np.searchsorted(onset_idx, lo, side="right")
        right = np.searchsorted(onset_idx, hi, side="right")
        y[i] = 1.0 if right > left else 0.0
    return y


@dataclass
class TailLabels:
    """Output of `make_tail_labels`."""

    ts_grid: np.ndarray  # (n,) us
    mid: np.ndarray  # (n,) as-of mid
    r_H: np.ndarray  # (n,) forward H-return
    theta: float  # frozen train threshold
    event: np.ndarray  # (n,) bool
    onset: np.ndarray  # (n,) bool
    y: np.ndarray  # (n,) float {0,1,NaN}


def make_tail_labels(
    book: BookSnapshots,
    start_us: int,
    end_us: int,
    cfg: TailLabelConfig,
    train_mask: np.ndarray | None = None,
    theta: float | None = None,
) -> TailLabels:
    """End-to-end tail-onset labeling on a uniform grid.

    Exactly one of `train_mask` or `theta` must be given: `theta` to apply a
    previously-frozen threshold (test/val folds), or `train_mask` to compute
    the threshold on the indicated train grid points.
    """
    if (train_mask is None) == (theta is None):
        raise ValueError("provide exactly one of train_mask or theta")
    _validate_grid_multiples(cfg)

    ts_grid, mid = build_uniform_mid_grid(book, start_us, end_us, cfg.grid_step_us)
    h = cfg.horizon_us // cfg.grid_step_us
    r_H = forward_log_return(mid, h)

    if theta is None:
        if len(train_mask) != len(ts_grid):
            raise ValueError("train_mask length must match the grid")
        theta = tail_threshold(r_H, train_mask, cfg.quantile)

    event, onset = tail_events_and_onsets(r_H, theta, h)
    y = label_decision_points(ts_grid, onset, cfg)
    return TailLabels(
        ts_grid=ts_grid, mid=mid, r_H=r_H, theta=theta, event=event, onset=onset, y=y
    )
