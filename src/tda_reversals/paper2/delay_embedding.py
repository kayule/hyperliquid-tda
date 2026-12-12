"""Takens delay embedding of the OFI signal and windowed persistence features.

Paper 2, registered plan §5 and §9. The base signal (OFI on a uniform grid) is
delay-embedded into R^d; over a trailing window the point cloud's Vietoris-Rips
persistence is computed (reusing Paper 1's `_vr_persistence`) and summarized into
scalar barcode statistics (reusing `scalar_summaries`). These per-window features
are:

- the go/no-go probe substrate: ordinary per-frame H0/H1 on the OFI embedding,
  compared between pre-tail-onset and control windows (§9);
- the static half of the dynamic-vs-static contrast against zigzag (§8).

The embedding parameters (dimension d, lag tau, window) are hyperparameters
frozen on the training fold. `select_lag_ami` implements the standard first
minimum of average mutual information for freezing tau; d is chosen by false
nearest neighbours or fixed in advance and recorded in the registration. The
z-score statistics of the embedding coordinates are likewise frozen on training
data and passed through.

The window ending at time t uses only OFI values at indices <= t, so the features
have no look-ahead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from tda_reversals.tda.constructions import _vr_persistence
from tda_reversals.tda.vectorization import scalar_summaries


def delay_embed(x: NDArray[np.float64], dim: int, lag: int) -> NDArray[np.float64]:
    """Takens delay embedding of a 1-D series.

    Point i is (x[i], x[i+lag], ..., x[i+(dim-1)*lag]). Returns an
    (m, dim) array with m = len(x) - (dim-1)*lag, or an empty (0, dim) array
    if the series is too short.
    """
    if dim < 1 or lag < 1:
        raise ValueError("dim>=1 and lag>=1 required")
    n = len(x)
    m = n - (dim - 1) * lag
    if m <= 0:
        return np.empty((0, dim), dtype=np.float64)
    out = np.empty((m, dim), dtype=np.float64)
    for k in range(dim):
        out[:, k] = x[k * lag : k * lag + m]
    return out


def average_mutual_information(
    x: NDArray[np.float64], lag: int, bins: int = 16
) -> float:
    """Average mutual information between x[t] and x[t+lag] (nats).

    Standard delay-coordinate diagnostic; the first local minimum over lag is
    the conventional embedding-lag choice (Fraser & Swinney).
    """
    n = len(x)
    if lag <= 0 or lag >= n:
        return 0.0
    a = x[: n - lag]
    b = x[lag:]
    good = np.isfinite(a) & np.isfinite(b)
    a, b = a[good], b[good]
    if a.size < bins:
        return 0.0
    c, _, _ = np.histogram2d(a, b, bins=bins)
    pab = c / c.sum()
    pa = pab.sum(axis=1, keepdims=True)
    pb = pab.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        logterm = np.log(pab / (pa * pb))
    mask = pab > 0
    return float(np.sum(pab[mask] * logterm[mask]))


def select_lag_ami(x: NDArray[np.float64], max_lag: int, bins: int = 16) -> int:
    """First local minimum of average mutual information over lag in [1, max_lag].

    Falls back to max_lag if AMI is monotone (no interior minimum). For freezing
    tau on the train fold.
    """
    ami = [average_mutual_information(x, lag, bins) for lag in range(1, max_lag + 1)]
    for i in range(1, len(ami) - 1):
        if ami[i] < ami[i - 1] and ami[i] <= ami[i + 1]:
            return i + 1  # lag = index+1 (1-based)
    return max_lag


@dataclass(frozen=True)
class WindowPDConfig:
    """Frozen windowed-persistence parameters (registered plan §5)."""

    embed_dim: int = 3
    embed_lag: int = 5
    window_steps: int = 60  # trailing window length in grid steps
    stride: int = 1  # decision-time subsampling (probe may use >1)
    homology_dims: tuple[int, ...] = (0, 1)
    min_finite_frac: float = 0.8  # skip windows with too many NaNs


_STAT_KEYS = (
    "max_persistence",
    "persistence_entropy",
    "total_persistence",
    "n_features",
)


def window_pd_features(
    values: NDArray[np.float64],
    ts_grid: NDArray[np.int64],
    cfg: WindowPDConfig,
    z_stats: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> pl.DataFrame:
    """Sliding trailing-window persistence features of an embedded signal.

    For each window-end index i (stepping by `cfg.stride`), the window
    values[i-W+1 : i+1] is delay-embedded and its VR persistence summarized.
    Returns one row per evaluated window-end with column `timestamp` = ts_grid[i]
    plus `h{dim}_{stat}` columns. Windows with insufficient length or too many
    NaNs are skipped.
    """
    n = len(values)
    W = cfg.window_steps
    cols: dict[str, list[float]] = {"timestamp": []}
    for d in cfg.homology_dims:
        for k in _STAT_KEYS:
            cols[f"h{d}_{k}"] = []

    for i in range(W - 1, n, cfg.stride):
        seg = values[i - W + 1 : i + 1]
        finite = np.isfinite(seg)
        if finite.mean() < cfg.min_finite_frac:
            continue
        seg = np.where(finite, seg, np.nan)
        # forward/back fill the few NaNs so the embedding is contiguous
        seg = _ffill_bfill(seg)
        pts = delay_embed(seg, cfg.embed_dim, cfg.embed_lag)
        pd = _vr_persistence(pts, cfg.homology_dims, z_stats)
        cols["timestamp"].append(int(ts_grid[i]))
        for d in cfg.homology_dims:
            s = scalar_summaries(pd, d)
            for k in _STAT_KEYS:
                cols[f"h{d}_{k}"].append(s[k])

    schema = {"timestamp": pl.Int64}
    for d in cfg.homology_dims:
        for k in _STAT_KEYS:
            schema[f"h{d}_{k}"] = pl.Float64
    return pl.DataFrame(cols, schema=schema)


def _ffill_bfill(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Forward-then-backward fill NaNs in a 1-D array (in a copy)."""
    x = x.copy()
    n = len(x)
    # forward
    last = np.nan
    for i in range(n):
        if np.isfinite(x[i]):
            last = x[i]
        elif np.isfinite(last):
            x[i] = last
    # backward for any leading NaNs
    nxt = np.nan
    for i in range(n - 1, -1, -1):
        if np.isfinite(x[i]):
            nxt = x[i]
        elif np.isfinite(nxt):
            x[i] = nxt
    return x
