"""Zigzag persistence of the OFI delay embedding over time (registered plan §5).

Rather than computing a persistence diagram per frame and differencing across an
unsolved frame-matching problem, the module builds the union zigzag

    VR(F_0) -> VR(F_0 u F_1) <- VR(F_1) -> VR(F_1 u F_2) <- ...

at a fixed scale epsilon over contiguous time frames F_k of the delay-embedded
OFI signal, and reads genuine cross-time bars (Carlsson and de Silva zigzag
persistence, via Dionysus). A loop that persists coherently across frames is one
long bar; flickering loops are many short bars; a stable loop that breaks is a
long bar that dies before the window end.

Construction (well defined and leakage-free within a trailing window):

- delay-embed the window into m time-ordered points p_0..p_{m-1};
- split them into K contiguous, non-overlapping frames, frame(j) = j // frame_len;
- index the zigzag complexes L = 0..2(K-1): even L = 2k is VR(F_k) and odd
  L = 2k+1 is VR(F_k u F_{k+1}), at a VR scale epsilon frozen on training data;
- a Rips simplex whose vertices span frames [a, b] is dropped if b - a >= 2 (it
  is in no single union), is present in complexes {2a-1, 2a, 2a+1} (clamped) if
  a == b, and only in complex {2a+1} if b == a + 1. Presence in the contiguous
  complexes i..j is encoded as the Dionysus times [i, j+1].

Requires Dionysus, which builds on Linux (use WSL on Windows); the tests skip
without it. The barcode statistics mirror the static `window_pd_features`, so the
registered static-vs-dynamic contrast is like-for-like.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from tda_reversals.paper2.delay_embedding import _ffill_bfill, delay_embed

try:  # dionysus is optional (it builds on Linux); the module imports without it
    import dionysus as _d

    _HAS_DIONYSUS = True
except Exception:  # pragma: no cover - exercised by the import-skip in tests
    _HAS_DIONYSUS = False


def has_dionysus() -> bool:
    """Return whether the optional dionysus package is available."""
    return _HAS_DIONYSUS


@dataclass(frozen=True)
class ZigzagConfig:
    """Frozen zigzag-feature parameters (registered plan §5)."""

    embed_dim: int = 3
    embed_lag: int = 5
    window_steps: int = 60  # trailing window length in grid steps
    frame_len: int = 10  # embedding points per time-frame
    epsilon: float = 1.0  # VR scale, frozen on training data
    stride: int = 1  # decision-time subsampling
    homology_dims: tuple[int, ...] = (0, 1)
    min_finite_frac: float = 0.8


_BARCODE = np.empty((0, 3), dtype=np.float64)


def zigzag_barcode(
    points: NDArray[np.float64], frame_len: int, epsilon: float, maxdim: int = 1
) -> NDArray[np.float64]:
    """Zigzag barcode of the time-framed point cloud.

    Returns an (n, 3) array of (dim, birth, death) in complex-index units
    (0..2(K-1)). Empty for < 3 points or < 2 frames.
    """
    if not _HAS_DIONYSUS:
        raise RuntimeError("zigzag_barcode requires dionysus (Linux wheel)")
    m = points.shape[0]
    if m < 3:
        return _BARCODE
    fr = np.arange(m) // frame_len
    K = int(fr[-1]) + 1
    if K < 2:
        return _BARCODE
    last_L = 2 * (K - 1)

    pts = np.ascontiguousarray(points, dtype=np.float32)
    rips = _d.fill_rips(pts, maxdim + 1, float(epsilon))

    # collect kept simplices with their presence window [lo, hi] in complex index
    entries: list[tuple[int, int, list[int]]] = []  # (lo, hi, verts)
    for s in rips:
        verts = sorted(int(v) for v in s)
        a = int(fr[verts[0]])
        b = int(fr[verts[-1]])
        if b - a >= 2:
            continue
        if a == b:
            lo, hi = 2 * a - 1, 2 * a + 1
        else:  # b == a + 1
            lo, hi = 2 * a + 1, 2 * a + 1
        lo = max(lo, 0)
        hi = min(hi, last_L)
        if lo > hi:
            continue
        entries.append((lo, hi, verts))
    if not entries:
        return _BARCODE

    # sort by (add-time, dimension) so faces precede cofaces at each time
    entries.sort(key=lambda e: (e[0], len(e[2])))
    filt = _d.Filtration([verts for _, _, verts in entries])
    times = [[lo, hi + 1] for lo, hi, _ in entries]

    _, dgms, _ = _d.zigzag_homology_persistence(filt, times)
    rows: list[list[float]] = []
    for dim, dgm in enumerate(dgms):
        if dim > maxdim:
            break
        for p in dgm:
            birth = float(p.birth)
            death = float(p.death) if np.isfinite(p.death) else float(last_L)
            rows.append([float(dim), birth, death])
    if not rows:
        return _BARCODE
    return np.asarray(rows, dtype=np.float64)


def multi_eps_zigzag_barcodes(
    points: NDArray[np.float64],
    frame_len: int,
    eps_list: tuple[float, ...],
    maxdim: int = 1,
) -> dict[float, NDArray[np.float64]]:
    """Union-zigzag barcodes at several VR scales, sharing one Rips fill.

    `fill_rips` at max(eps_list) returns every simplex with diameter <= max eps,
    each carrying its diameter in `.data`; filtering to `.data <= eps` reproduces
    VR(eps) exactly, so this yields the same barcode `zigzag_barcode` would at each
    eps while paying the (often dominant) Rips fill only once. Returns {eps: (n,3)
    barcode}; the frame-span pre-filter (b-a<2) is eps-independent and done once.
    """
    out = {float(e): _BARCODE for e in eps_list}
    if not _HAS_DIONYSUS:
        raise RuntimeError("multi_eps_zigzag_barcodes requires dionysus (Linux wheel)")
    m = points.shape[0]
    if m < 3:
        return out
    fr = np.arange(m) // frame_len
    K = int(fr[-1]) + 1
    if K < 2:
        return out
    last_L = 2 * (K - 1)
    pts = np.ascontiguousarray(points, dtype=np.float32)
    rips = _d.fill_rips(pts, maxdim + 1, float(max(eps_list)))

    # one pass: keep frame-contiguous simplices with their diameter + presence window
    kept: list[tuple[float, int, int, list[int]]] = []  # (diam, lo, hi, verts)
    for s in rips:
        verts = sorted(int(v) for v in s)
        a = int(fr[verts[0]])
        b = int(fr[verts[-1]])
        if b - a >= 2:
            continue
        if a == b:
            lo, hi = 2 * a - 1, 2 * a + 1
        else:
            lo, hi = 2 * a + 1, 2 * a + 1
        lo = max(lo, 0)
        hi = min(hi, last_L)
        if lo > hi:
            continue
        kept.append((float(s.data), lo, hi, verts))

    for eps in eps_list:
        entries = [(lo, hi, verts) for diam, lo, hi, verts in kept if diam <= eps]
        if not entries:
            continue
        entries.sort(key=lambda e: (e[0], len(e[2])))
        filt = _d.Filtration([verts for _, _, verts in entries])
        times = [[lo, hi + 1] for lo, hi, _ in entries]
        _, dgms, _ = _d.zigzag_homology_persistence(filt, times)
        rows: list[list[float]] = []
        for dim, dgm in enumerate(dgms):
            if dim > maxdim:
                break
            for p in dgm:
                birth = float(p.birth)
                death = float(p.death) if np.isfinite(p.death) else float(last_L)
                rows.append([float(dim), birth, death])
        if rows:
            out[float(eps)] = np.asarray(rows, dtype=np.float64)
    return out


def multi_eps_zigzag_features(
    values: NDArray[np.float64],
    ts_grid: NDArray[np.int64],
    cfg: ZigzagConfig,
    eps_list: tuple[float, ...],
) -> pl.DataFrame:
    """Trailing-window zigzag statistics at several frozen VR scales.

    Columns are `zzm_e{j}_h{d}_{stat}` for the j-th scale in `eps_list`. This is
    the multi-scale dynamic arm: a simple multiparameter stack that removes the
    single-epsilon dependence of the registered zigzag block.
    """
    n = len(values)
    W = cfg.window_steps
    last_L = 2 * (
        max(1, (W - (cfg.embed_dim - 1) * cfg.embed_lag) // cfg.frame_len) - 1
    )
    cols: dict[str, list] = {"timestamp": []}
    for j in range(len(eps_list)):
        for d in cfg.homology_dims:
            for k in _stat_keys(d):
                cols[f"zzm_e{j}_h{d}_{k}"] = []
    for i in range(W - 1, n, cfg.stride):
        seg = values[i - W + 1 : i + 1]
        finite = np.isfinite(seg)
        if finite.mean() < cfg.min_finite_frac:
            continue
        seg = _ffill_bfill(np.where(finite, seg, np.nan))
        pts = delay_embed(seg, cfg.embed_dim, cfg.embed_lag)
        bcs = multi_eps_zigzag_barcodes(
            pts, cfg.frame_len, eps_list, max(cfg.homology_dims)
        )
        cols["timestamp"].append(int(ts_grid[i]))
        for j, eps in enumerate(eps_list):
            bc = bcs[float(eps)]
            for d in cfg.homology_dims:
                s = zigzag_stats(bc, d, last_L)
                for k in _stat_keys(d):
                    cols[f"zzm_e{j}_h{d}_{k}"].append(s[k])
    schema: dict[str, object] = {"timestamp": pl.Int64}
    for j in range(len(eps_list)):
        for d in cfg.homology_dims:
            for k in _stat_keys(d):
                schema[f"zzm_e{j}_h{d}_{k}"] = pl.Float64
    return pl.DataFrame(cols, schema=schema)


def zigzag_stats(
    barcode: NDArray[np.float64], dim: int, last_L: int
) -> dict[str, float]:
    """Scalar summaries of a zigzag barcode for one homology dimension."""
    if barcode.shape[0] == 0:
        base = {
            "n_bars": 0.0,
            "max_len": 0.0,
            "total_len": 0.0,
            "mean_len": 0.0,
            "entropy": 0.0,
        }
        if dim == 1:
            base.update({"longest_death_frac": 0.0, "short_frac": 0.0})
        return base
    m = barcode[:, 0] == dim
    births = barcode[m, 1]
    deaths = barcode[m, 2]
    life = deaths - births
    keep = life > 0
    life = life[keep]
    deaths = deaths[keep]
    if life.size == 0:
        base = {
            "n_bars": 0.0,
            "max_len": 0.0,
            "total_len": 0.0,
            "mean_len": 0.0,
            "entropy": 0.0,
        }
        if dim == 1:
            base.update({"longest_death_frac": 0.0, "short_frac": 0.0})
        return base
    total = float(life.sum())
    p = life / total
    out = {
        "n_bars": float(life.size),
        "max_len": float(life.max()),
        "total_len": total,
        "mean_len": float(life.mean()),
        "entropy": float(-np.sum(p * np.log(p))),
    }
    if dim == 1:
        longest = int(np.argmax(life))
        out["longest_death_frac"] = (
            float(deaths[longest] / last_L) if last_L > 0 else 0.0
        )
        out["short_frac"] = float(np.mean(life <= 1.0))
    return out


def _stat_keys(dim: int) -> tuple[str, ...]:
    base = ("n_bars", "max_len", "total_len", "mean_len", "entropy")
    return base + (("longest_death_frac", "short_frac") if dim == 1 else ())


def zigzag_features(
    values: NDArray[np.float64],
    ts_grid: NDArray[np.int64],
    cfg: ZigzagConfig,
) -> pl.DataFrame:
    """Sliding trailing-window zigzag barcode statistics of the OFI signal.

    For each window-end (stepping by cfg.stride), the window is delay-embedded,
    its union-zigzag barcode computed at scale cfg.epsilon, and summarized into
    `zz_h{dim}_{stat}` columns. Windows with insufficient length / too many NaNs
    are skipped. Leakage-free: window ending at t uses only OFI <= t.
    """
    n = len(values)
    W = cfg.window_steps
    # Fixed per-run normalizer for longest_death_frac: the nominal last complex index
    # implied by the config. A given window's realized last_L (from its actual frame
    # count in zigzag_barcode) can be smaller, so longest_death_frac may slightly exceed
    # 1.0. This is an immaterial constant monotonic per-feature scaling (the GBT is
    # invariant to it); we keep one fixed normalizer so the column is comparable across
    # windows rather than rescaled per window.
    last_L = 2 * (
        max(1, (W - (cfg.embed_dim - 1) * cfg.embed_lag) // cfg.frame_len) - 1
    )
    cols: dict[str, list] = {"timestamp": []}
    for d in cfg.homology_dims:
        for k in _stat_keys(d):
            cols[f"zz_h{d}_{k}"] = []

    for i in range(W - 1, n, cfg.stride):
        seg = values[i - W + 1 : i + 1]
        finite = np.isfinite(seg)
        if finite.mean() < cfg.min_finite_frac:
            continue
        seg = _ffill_bfill(np.where(finite, seg, np.nan))
        pts = delay_embed(seg, cfg.embed_dim, cfg.embed_lag)
        bc = zigzag_barcode(
            pts, cfg.frame_len, cfg.epsilon, maxdim=max(cfg.homology_dims)
        )
        cols["timestamp"].append(int(ts_grid[i]))
        for d in cfg.homology_dims:
            s = zigzag_stats(bc, d, last_L)
            for k in _stat_keys(d):
                cols[f"zz_h{d}_{k}"].append(s[k])

    schema: dict[str, object] = {"timestamp": pl.Int64}
    for d in cfg.homology_dims:
        for k in _stat_keys(d):
            schema[f"zz_h{d}_{k}"] = pl.Float64
    return pl.DataFrame(cols, schema=schema)


def estimate_epsilon(
    sample_windows: list[NDArray[np.float64]], cfg: ZigzagConfig, quantile: float = 0.3
) -> float:
    """Freeze the VR scale on training data.

    Returns the `quantile` of the pairwise distances within the delay embeddings
    of a sample of training windows, or 1.0 if no window has three points.
    """
    dists: list[float] = []
    for seg in sample_windows:
        pts = delay_embed(seg, cfg.embed_dim, cfg.embed_lag)
        if pts.shape[0] < 3:
            continue
        diff = pts[:, None, :] - pts[None, :, :]
        d = np.sqrt((diff**2).sum(-1))
        iu = np.triu_indices(d.shape[0], k=1)
        dists.append(d[iu])
    if not dists:
        return 1.0
    alld = np.concatenate(dists)
    return float(np.quantile(alld, quantile))
