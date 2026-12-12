"""Richer vectorizations of the Paper 2 window diagrams (exploratory).

Paper 2's registered result is conditional on the featurization: the static and
zigzag barcodes were compressed to a few scalars per dimension, and a richer
vectorization (persistence images, landscapes) could expose structure that the
scalars miss. This module provides that block for the paper's exploratory
robustness check, reusing the frozen window and embedding conventions:

- `window_pd_diagrams`: the diagram-level twin of the registered
  `window_pd_features` (same windows, same embedding, same VR call);
- `window_zigzag_barcodes`: the same twin for the zigzag arm (needs Dionysus);
- `build_rich_block`: persistence-image and sampled-landscape features per
  window, on grids calibrated on training data and then frozen.

The decision rule was set before the run: the check is exploratory only; a
positive dynamic-over-static contrast would have needed its own registration,
and a null is reported as a robustness check.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from tda_reversals.paper2.delay_embedding import (
    WindowPDConfig,
    _ffill_bfill,
    delay_embed,
)
from tda_reversals.tda.constructions import _vr_persistence
from tda_reversals.tda.vectorization import (
    LandscapeCalibration,
    PersistenceImageCalibration,
    calibrate_landscape,
    calibrate_persistence_image,
    landscape_samples,
    persistence_image,
)


def _windows(
    values: NDArray[np.float64], cfg: WindowPDConfig
) -> Iterator[tuple[int, NDArray[np.float64]]]:
    """Yield (end_index, embedded points) for each evaluated window.

    The window selection is identical to the registered `window_pd_features`.
    """
    n = len(values)
    W = cfg.window_steps
    for i in range(W - 1, n, cfg.stride):
        seg = values[i - W + 1 : i + 1]
        finite = np.isfinite(seg)
        if finite.mean() < cfg.min_finite_frac:
            continue
        seg = np.where(finite, seg, np.nan)
        seg = _ffill_bfill(seg)
        yield i, delay_embed(seg, cfg.embed_dim, cfg.embed_lag)


def window_pd_diagrams(
    values: NDArray[np.float64],
    ts_grid: NDArray[np.int64],
    cfg: WindowPDConfig,
    z_stats: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> tuple[NDArray[np.int64], list[NDArray[np.float64]]]:
    """Return (timestamps, diagrams): the static VR diagram of each window."""
    ts, pds = [], []
    for i, pts in _windows(values, cfg):
        pds.append(_vr_persistence(pts, cfg.homology_dims, z_stats))
        ts.append(int(ts_grid[i]))
    return np.asarray(ts, np.int64), pds


def window_zigzag_barcodes(
    values: NDArray[np.float64],
    ts_grid: NDArray[np.int64],
    cfg: WindowPDConfig,
    frame_len: int,
    epsilon: float,
) -> tuple[NDArray[np.int64], list[NDArray[np.float64]]]:
    """Return (timestamps, barcodes): the zigzag barcode of each window.

    Needs Dionysus. Barcodes (dim, birth, death) are in complex-index units; the
    rich vectorizers do not depend on that scale because their grids are
    calibrated on training data.
    """
    from tda_reversals.paper2.zigzag import zigzag_barcode

    ts, bars = [], []
    for i, pts in _windows(values, cfg):
        bars.append(
            zigzag_barcode(pts, frame_len, epsilon, maxdim=max(cfg.homology_dims))
        )
        ts.append(int(ts_grid[i]))
    return np.asarray(ts, np.int64), bars


@dataclass(frozen=True)
class RichBlockConfig:
    """Resolution of the persistence images and landscapes."""

    pi_resolution: int = 10
    k_landscapes: int = 3
    m_points: int = 16
    dims: tuple[int, ...] = (0, 1)


@dataclass
class RichCalibration:
    """Frozen image and landscape grids per homology dimension."""

    pi: dict[int, PersistenceImageCalibration]
    ls: dict[int, LandscapeCalibration]


def calibrate_rich(
    train_pds: list[NDArray[np.float64]], rcfg: RichBlockConfig
) -> RichCalibration:
    """Freeze the image and landscape grids on training diagrams only."""
    return RichCalibration(
        pi={
            d: calibrate_persistence_image(train_pds, d, rcfg.pi_resolution)
            for d in rcfg.dims
        },
        ls={
            d: calibrate_landscape(train_pds, d, rcfg.k_landscapes, rcfg.m_points)
            for d in rcfg.dims
        },
    )


def build_rich_block(
    pds: list[NDArray[np.float64]],
    cal: RichCalibration,
    rcfg: RichBlockConfig,
) -> NDArray[np.float64]:
    """Build the (n_windows, n_rich) feature matrix under a frozen calibration.

    For each dimension in `rcfg.dims` the columns are the flattened persistence
    image followed by the sampled landscapes.
    """
    n_pi = rcfg.pi_resolution**2
    n_ls = rcfg.k_landscapes * rcfg.m_points
    width = len(rcfg.dims) * (n_pi + n_ls)
    X = np.empty((len(pds), width))
    for r, pd in enumerate(pds):
        col = 0
        for d in rcfg.dims:
            X[r, col : col + n_pi] = persistence_image(pd, d, cal.pi[d])
            col += n_pi
            X[r, col : col + n_ls] = landscape_samples(pd, d, cal.ls[d])
            col += n_ls
    return X
