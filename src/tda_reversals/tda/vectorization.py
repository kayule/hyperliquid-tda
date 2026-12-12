"""Vectorizations of persistence diagrams.

Three families:

- `scalar_summaries`: maximum persistence, persistence entropy, total
  persistence (the integrated Betti curve) and the feature count;
- landscapes: `persistence_landscape_norms` gives the L1, L2 and L5 norms of the
  first landscape, and `landscape_samples` samples the first k landscapes;
- `persistence_image`: a resolution x resolution image.

The image bandwidth and ramp, and the landscape grid, are calibrated once on the
training fold (`calibrate_persistence_image`, `calibrate_landscape`) and frozen
across folds; they are never refitted on validation or test data.

All inputs are diagrams in the (n, 3) = (dim, birth, death) format of
`constructions`, with finite births and deaths (the infinite H0 bar is dropped
when the diagram is built).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from tda_reversals.tda.constructions import PersistenceDiagram


def _lifetimes(
    pd: PersistenceDiagram, dim: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (births, lifetimes) for the given homology dimension."""
    if pd.shape[0] == 0:
        return np.empty(0), np.empty(0)
    m = pd[:, 0] == dim
    births = pd[m, 1]
    deaths = pd[m, 2]
    life = deaths - births
    keep = np.isfinite(life) & (life > 0)
    return births[keep], life[keep]


def scalar_summaries(pd: PersistenceDiagram, dim: int) -> dict[str, float]:
    """Return four scalar summaries for one homology dimension.

    - ``max_persistence``: longest lifetime (0 if there are no features);
    - ``persistence_entropy``: -sum p_i log p_i with p_i = life_i / total;
    - ``total_persistence``: sum of lifetimes (the integral of the Betti curve);
    - ``n_features``: number of finite bars.
    """
    _, life = _lifetimes(pd, dim)
    if life.size == 0:
        return {
            "max_persistence": 0.0,
            "persistence_entropy": 0.0,
            "total_persistence": 0.0,
            "n_features": 0.0,
        }
    total = float(life.sum())
    p = life / total
    entropy = float(-np.sum(p * np.log(p)))
    return {
        "max_persistence": float(life.max()),
        "persistence_entropy": entropy,
        "total_persistence": total,
        "n_features": float(life.size),
    }


def _first_landscape(
    births: NDArray[np.float64], life: NDArray[np.float64], resolution: int = 512
) -> tuple[NDArray[np.float64], float]:
    """First persistence landscape lambda_1 on a grid; returns (values, dx)."""
    deaths = births + life
    x_min = float(births.min())
    x_max = float(deaths.max())
    if x_max <= x_min:
        return np.zeros(resolution), 0.0
    grid = np.linspace(x_min, x_max, resolution)
    env = np.zeros(resolution)
    for b, d in zip(births, deaths):
        tri = np.maximum(0.0, np.minimum(grid - b, d - grid))
        np.maximum(env, tri, out=env)
    dx = (x_max - x_min) / resolution
    return env, dx


def persistence_landscape_norms(
    pd: PersistenceDiagram,
    dim: int,
    p_norms: tuple[float, ...] = (1.0, 2.0, 5.0),
) -> dict[str, float]:
    """Return the L^p norms of the first persistence landscape for one dimension.

    L^p = (integral |lambda_1|^p dx)^(1/p). Returns a dict keyed
    `landscape_L{p}`.
    """
    births, life = _lifetimes(pd, dim)
    if life.size == 0:
        return {f"landscape_L{int(p)}": 0.0 for p in p_norms}
    env, dx = _first_landscape(births, life)
    out: dict[str, float] = {}
    for p in p_norms:
        out[f"landscape_L{int(p)}"] = float((np.sum(env**p) * dx) ** (1.0 / p))
    return out


@dataclass(frozen=True)
class LandscapeCalibration:
    """Sampled-landscape grid, frozen on the training fold.

    The first `k_landscapes` landscapes are evaluated at `m_points` points over
    [t_min, t_max].
    """

    t_min: float
    t_max: float
    k_landscapes: int = 3
    m_points: int = 16


def calibrate_landscape(
    train_pds: list[PersistenceDiagram],
    dim: int,
    k_landscapes: int = 3,
    m_points: int = 16,
) -> LandscapeCalibration:
    """Fix the landscape sampling grid from training-fold diagrams.

    The grid runs from the minimum birth to the maximum death and is frozen
    across folds, like the persistence-image calibration.
    """
    lo, hi = [], []
    for pd in train_pds:
        b, life = _lifetimes(pd, dim)
        if b.size:
            lo.append(float(b.min()))
            hi.append(float((b + life).max()))
    if not lo:
        return LandscapeCalibration(0.0, 1.0, k_landscapes, m_points)
    return LandscapeCalibration(min(lo), max(hi), k_landscapes, m_points)


def landscape_samples(
    pd: PersistenceDiagram, dim: int, cal: LandscapeCalibration
) -> NDArray[np.float64]:
    """Sample the first k persistence landscapes on the calibrated grid.

    Returns a flat (k_landscapes * m_points,) vector, lambda_1 block first. It is
    zero for an empty diagram, and lambda_k is zero when there are fewer than k
    bars.
    """
    k, m = cal.k_landscapes, cal.m_points
    births, life = _lifetimes(pd, dim)
    if life.size == 0 or cal.t_max <= cal.t_min:
        return np.zeros(k * m)
    grid = np.linspace(cal.t_min, cal.t_max, m)
    deaths = births + life
    tri = np.maximum(
        0.0,
        np.minimum(grid[None, :] - births[:, None], deaths[:, None] - grid[None, :]),
    )  # (n_bars, m)
    top = -np.sort(-tri, axis=0)[: min(k, tri.shape[0])]
    out = np.zeros((k, m))
    out[: top.shape[0]] = top
    return out.ravel()


@dataclass(frozen=True)
class PersistenceImageCalibration:
    """Persistence-image settings, calibrated once on the training fold.

    ``bandwidth`` is the Gaussian sigma, a quarter of the median pairwise
    birth-death distance; the linear weight reaches 1 at ``ramp_end``, 1.5 times
    the maximum training persistence; the birth and persistence ranges fix the
    image extent, so that all folds share one grid.
    """

    bandwidth: float
    ramp_end: float
    birth_min: float
    birth_max: float
    pers_max: float
    resolution: int = 25


def calibrate_persistence_image(
    train_pds: list[PersistenceDiagram], dim: int, resolution: int = 25
) -> PersistenceImageCalibration:
    """Build the image calibration from a list of training-fold PDs."""
    births_all: list[float] = []
    pers_all: list[float] = []
    for pd in train_pds:
        b, life = _lifetimes(pd, dim)
        births_all.extend(b.tolist())
        pers_all.extend(life.tolist())
    if not pers_all:
        return PersistenceImageCalibration(1.0, 1.0, 0.0, 1.0, 1.0, resolution)
    births_arr = np.asarray(births_all)
    pers_arr = np.asarray(pers_all)
    # median pairwise birth-death distance, subsampled for cost
    pts = np.column_stack([births_arr, births_arr + pers_arr])
    rng = np.random.default_rng(0)
    if len(pts) > 2000:
        pts = pts[rng.choice(len(pts), 2000, replace=False)]
    if len(pts) > 1:
        d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        med = float(np.median(d[np.triu_indices_from(d, k=1)]))
    else:
        med = 1.0
    bandwidth = max(med / 4.0, 1e-9)
    pers_max = float(pers_arr.max())
    return PersistenceImageCalibration(
        bandwidth=bandwidth,
        ramp_end=1.5 * pers_max,
        birth_min=float(births_arr.min()),
        birth_max=float(births_arr.max()),
        pers_max=pers_max,
        resolution=resolution,
    )


def persistence_image(
    pd: PersistenceDiagram,
    dim: int,
    calibration: PersistenceImageCalibration,
) -> NDArray[np.float64]:
    """Return the flattened persistence image of one dimension.

    The image is in birth-persistence coordinates, with the calibrated bandwidth
    and a linear ramp weight in persistence. The result is a (resolution**2,)
    vector, all zeros for an empty diagram.
    """
    res = calibration.resolution
    births, life = _lifetimes(pd, dim)
    if life.size == 0:
        return np.zeros(res * res)

    b_lo, b_hi = calibration.birth_min, calibration.birth_max
    if b_hi <= b_lo:
        b_hi = b_lo + 1.0
    p_hi = calibration.pers_max if calibration.pers_max > 0 else 1.0
    bx = np.linspace(b_lo, b_hi, res)
    py = np.linspace(0.0, p_hi, res)
    bb, pp = np.meshgrid(bx, py)  # (res, res)

    sigma = calibration.bandwidth
    ramp_end = calibration.ramp_end if calibration.ramp_end > 0 else 1.0
    img = np.zeros((res, res))
    for b0, l0 in zip(births, life):
        w = float(np.clip(l0 / ramp_end, 0.0, 1.0))
        if w == 0.0:
            continue
        g = np.exp(-((bb - b0) ** 2 + (pp - l0) ** 2) / (2.0 * sigma**2))
        img += w * g
    return img.ravel()


def vectorize_pd(
    pd: PersistenceDiagram,
    *,
    construction_name: Literal["book", "path", "flow"],
    dims: tuple[int, ...] = (0, 1),
    pi_calibration: dict[int, PersistenceImageCalibration] | None = None,
    include_pi: bool = False,
) -> dict[str, float | NDArray[np.float64]]:
    """Vectorize a diagram into the registered Paper 1 feature schema.

    Returns seven scalars per homology dimension (the four `scalar_summaries` and
    three landscape norms), keyed ``{construction_name}_H{dim}_...``. A
    persistence image is added under ``..._pi`` only when ``include_pi=True`` and
    a calibration for that dimension is given.
    """
    out: dict[str, float | NDArray[np.float64]] = {}
    for dim in dims:
        pref = f"{construction_name}_H{dim}_"
        for k, v in scalar_summaries(pd, dim).items():
            out[pref + k] = v
        for k, v in persistence_landscape_norms(pd, dim).items():
            out[pref + k] = v
        if include_pi and pi_calibration is not None and dim in pi_calibration:
            out[pref + "pi"] = persistence_image(pd, dim, pi_calibration[dim])
    return out
