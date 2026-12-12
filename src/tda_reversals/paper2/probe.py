"""Go/no-go probe primitives for Paper 2 (registered plan §9).

The probe asks the cheapest question before investing in zigzag persistence:
does the OFI delay embedding carry ordinary (per-window) persistence structure
that separates pre-tail-onset windows from control windows? If even static H1 on
the embedding shows nothing, zigzag is unlikely to rescue it.

The module holds the leakage-careful primitives:

- window end-index selection embargoed before each onset;
- control-window sampling that excludes the neighbourhoods of onsets;
- barcode statistics computed only at chosen end indices.

The comparison (`compare_distributions`) was run only on the training portion
and only after the plan was registered. The functions here are pure.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray

from tda_reversals.paper2.delay_embedding import (
    WindowPDConfig,
    _ffill_bfill,
    delay_embed,
)
from tda_reversals.tda.constructions import _vr_persistence
from tda_reversals.tda.vectorization import scalar_summaries

_STAT_KEYS = (
    "max_persistence",
    "persistence_entropy",
    "total_persistence",
    "n_features",
)


def onset_window_ends(
    onset: NDArray[np.bool_], embargo_steps: int
) -> NDArray[np.int64]:
    """End indices for feature windows placed `embargo_steps` before each onset.

    A window ending at (onset_index - embargo_steps) cannot see the onset move,
    so the barcode statistics are a genuine *precursor* read. Indices that fall
    below 0 are dropped.
    """
    idx = np.flatnonzero(onset) - embargo_steps
    return idx[idx >= 0].astype(np.int64)


def sample_control_ends(
    n_grid: int,
    onset: NDArray[np.bool_],
    window_steps: int,
    embargo_steps: int,
    exclusion_steps: int,
    n_samples: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Sample control window-end indices that are far from any onset.

    A candidate end index e is valid if it leaves room for a full trailing
    window (e >= window_steps - 1) and no onset occurs within `exclusion_steps`
    of the window's prediction region [e, e + embargo_steps + exclusion_steps].
    Sampling is without replacement up to availability.
    """
    onset_idx = np.flatnonzero(onset)
    valid: list[int] = []
    lo = window_steps - 1
    for e in range(lo, n_grid):
        # reject if any onset is near the window's forward region
        near = onset_idx[
            (onset_idx >= e) & (onset_idx <= e + embargo_steps + exclusion_steps)
        ]
        if near.size == 0:
            # also exclude if an onset sits just behind e (within exclusion)
            behind = onset_idx[(onset_idx >= e - exclusion_steps) & (onset_idx < e)]
            if behind.size == 0:
                valid.append(e)
    if not valid:
        return np.empty(0, dtype=np.int64)
    valid_arr = np.asarray(valid, dtype=np.int64)
    k = min(n_samples, valid_arr.size)
    return np.sort(rng.choice(valid_arr, size=k, replace=False))


def barcode_stats_at(
    values: NDArray[np.float64],
    ts_grid: NDArray[np.int64],
    end_indices: NDArray[np.int64],
    cfg: WindowPDConfig,
    z_stats: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> pl.DataFrame:
    """Barcode statistics for windows ending at the given indices only.

    Targeted version of `window_pd_features` for the probe (computes persistence
    at a handful of end indices instead of the whole grid). Skips windows with
    insufficient length or too many NaNs.
    """
    W = cfg.window_steps
    cols: dict[str, list[float]] = {"timestamp": [], "end_idx": []}
    for d in cfg.homology_dims:
        for k in _STAT_KEYS:
            cols[f"h{d}_{k}"] = []
    for e in end_indices:
        e = int(e)
        if e - W + 1 < 0:
            continue
        seg = values[e - W + 1 : e + 1]
        finite = np.isfinite(seg)
        if finite.mean() < cfg.min_finite_frac:
            continue
        seg = _ffill_bfill(np.where(finite, seg, np.nan))
        pts = delay_embed(seg, cfg.embed_dim, cfg.embed_lag)
        pd = _vr_persistence(pts, cfg.homology_dims, z_stats)
        cols["timestamp"].append(int(ts_grid[e]))
        cols["end_idx"].append(e)
        for d in cfg.homology_dims:
            s = scalar_summaries(pd, d)
            for k in _STAT_KEYS:
                cols[f"h{d}_{k}"].append(s[k])
    schema = {"timestamp": pl.Int64, "end_idx": pl.Int64}
    for d in cfg.homology_dims:
        for k in _STAT_KEYS:
            schema[f"h{d}_{k}"] = pl.Float64
    return pl.DataFrame(cols, schema=schema)


def compare_distributions(
    pre_tail: pl.DataFrame, control: pl.DataFrame, stat_col: str
) -> dict[str, float]:
    """Mann-Whitney U comparison of one barcode statistic, pre-tail vs control.

    Returns the two medians, the U p-value, and a rank-biserial effect size.
    Run only after registration, on the training portion (registered plan §9).
    """
    from scipy.stats import mannwhitneyu

    a = pre_tail[stat_col].drop_nulls().to_numpy()
    b = control[stat_col].drop_nulls().to_numpy()
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 3 or b.size < 3:
        return {
            "n_pre": float(a.size),
            "n_ctrl": float(b.size),
            "p": float("nan"),
            "median_pre": float("nan"),
            "median_ctrl": float("nan"),
            "rank_biserial": float("nan"),
        }
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    # rank-biserial correlation, conventional sign: positive means `pre_tail`
    # tends to exceed `control` (scipy returns U for the first sample `a`).
    rbc = 2.0 * u / (a.size * b.size) - 1.0
    return {
        "n_pre": float(a.size),
        "n_ctrl": float(b.size),
        "p": float(p),
        "median_pre": float(np.median(a)),
        "median_ctrl": float(np.median(b)),
        "rank_biserial": float(rbc),
    }
