"""Persistence-diagram constructions for order-book and trade-flow snapshots.

Each construction turns the market state at time t into a point cloud and
returns its Vietoris-Rips persistence diagram (PD): an array of shape (n, 3)
with columns (homology_dimension, birth, death) for dimensions 0 (connected
components) and 1 (loops). The single infinite H_0 bar that Vietoris-Rips
always produces is dropped, so every returned bar is finite and downstream
vectorization can assume finite births and deaths.

Coordinate scaling: all constructions z-score their point cloud with
statistics frozen on the training fold, passed as `z_stats = (mean, std)`,
each of shape (3,). When `z_stats is None` the raw coordinates are used (unit
tests, exploration); the registered pipeline always passes training-fold
statistics, so validation and test snapshots share one metric.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

PersistenceDiagram = NDArray[np.float64]  # shape (n, 3): (dim, birth, death)

_EMPTY_PD: PersistenceDiagram = np.empty((0, 3), dtype=np.float64)


def _vr_persistence(
    points: NDArray[np.float64],
    homology_dims: tuple[int, ...],
    z_stats: tuple[NDArray[np.float64], NDArray[np.float64]] | None,
) -> PersistenceDiagram:
    """Compute the Vietoris-Rips persistence of a point cloud with ripser.

    Returns an (n, 3) array of (dim, birth, death) with the infinite H_0 bar
    removed. A cloud with fewer than 3 finite points returns the empty PD.
    """
    if points.shape[0] < 3:
        return _EMPTY_PD
    pts = points.astype(np.float64)
    if z_stats is not None:
        mean, std = z_stats
        safe_std = np.where(std > 0, std, 1.0)
        pts = (pts - mean) / safe_std
    if not np.isfinite(pts).all():
        pts = pts[np.isfinite(pts).all(axis=1)]
        if pts.shape[0] < 3:
            return _EMPTY_PD

    import ripser

    maxdim = max(homology_dims)
    dgms = ripser.ripser(pts, maxdim=maxdim)["dgms"]
    rows: list[NDArray[np.float64]] = []
    for d in homology_dims:
        if d >= len(dgms):
            continue
        dg = dgms[d]
        if dg.size == 0:
            continue
        finite = dg[np.isfinite(dg[:, 1])]
        if finite.size == 0:
            continue
        col = np.full((finite.shape[0], 1), float(d))
        rows.append(np.hstack([col, finite]))
    if not rows:
        return _EMPTY_PD
    return np.vstack(rows)


@dataclass(frozen=True)
class PDBookConstruction:
    """Order-book cross-section topology.

    Point cloud: the top `depth_levels` levels per side (default 20, so 40
    points), with coordinates per level::

        x1 = (level_price - mid) / mid * 1e4               (signed bps)
        x2 = log10(level_size + 1)
        x3 = sign(x1) * log10(cum_depth_to_level_usd + 1)

    z-scored with the training-fold statistics passed as `z_stats`. The
    construction needs more than one level per side: on a top-of-book feed
    every snapshot is two points and the diagram is trivial.
    """

    depth_levels: int = 20
    homology_dims: tuple[int, ...] = (0, 1)
    z_stats: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None

    def cloud(self, state: pl.DataFrame, mid_at_t: float) -> NDArray[np.float64]:
        """Build the raw (n, 3) point cloud, before z-scoring.

        Exposed so that validation code can compute frozen z-statistics from
        raw clouds without re-deriving the coordinate formula.
        """
        if mid_at_t <= 0 or len(state) < 3:
            return np.empty((0, 3))
        cols = state.columns
        for c in ("side", "price", "size"):
            if c not in cols:
                raise ValueError(f"PDBook state missing column: {c}")

        side = state["side"].to_numpy()
        price = state["price"].to_numpy().astype(np.float64)
        size = state["size"].to_numpy().astype(np.float64)

        # cumulative notional from the touch, per side, ordered by distance
        if "cum_depth" in cols:
            cum_depth = state["cum_depth"].to_numpy().astype(np.float64)
        else:
            cum_depth = np.zeros(len(price))
            for s in ("buy", "sell", "bid", "ask"):
                m = side == s
                if not m.any():
                    continue
                idx = np.flatnonzero(m)
                # bids: descending price (closest to mid first); asks: ascending
                order = (
                    idx[np.argsort(-price[idx])]
                    if s in ("buy", "bid")
                    else idx[np.argsort(price[idx])]
                )
                cum_depth[order] = np.cumsum(price[order] * size[order])

        x1 = (price - mid_at_t) / mid_at_t * 1e4
        x2 = np.log10(size + 1.0)
        x3 = np.sign(x1) * np.log10(cum_depth + 1.0)
        return np.column_stack([x1, x2, x3])

    def compute(
        self, state: pl.DataFrame, t_us: int, mid_at_t: float
    ) -> PersistenceDiagram:
        """Return the persistence diagram of the book at time `t_us`.

        `state` has columns (side, price, size), one row per (side, level) at
        t. `cum_depth` (cumulative USD notional from the touch to and including
        the level, per side) is computed from price-ordered levels when it is
        not supplied.
        """
        return _vr_persistence(
            self.cloud(state, mid_at_t), self.homology_dims, self.z_stats
        )


@dataclass(frozen=True)
class PDFlowConstruction:
    """Recent-trade topology.

    Point cloud: the last `n_trades` trades at or before t, with coordinates
    per trade::

        x1 = sign(trade_side) * log10(trade_notional + 1)
        x2 = exp(-(t - t_trade) / tau)                     (recency in (0, 1])
        x3 = (trade_price - mid) / mid * 1e4               (signed bps)

    z-scored with the training-fold statistics passed as `z_stats`.
    """

    n_trades: int = 200
    tau_seconds: float = 2.0
    homology_dims: tuple[int, ...] = (0, 1)
    z_stats: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None

    def cloud(
        self, state: pl.DataFrame, t_us: int, mid_at_t: float
    ) -> NDArray[np.float64]:
        """Build the raw (n, 3) point cloud from the last trades before `t_us`.

        Uses the last `n_trades` trades with timestamp <= `t_us`, before
        z-scoring.
        """
        if mid_at_t <= 0 or len(state) == 0:
            return np.empty((0, 3))
        for c in ("timestamp", "side", "price", "amount"):
            if c not in state.columns:
                raise ValueError(f"PDFlow state missing column: {c}")

        t_tr = state["timestamp"].to_numpy()
        hi = int(np.searchsorted(t_tr, t_us, side="right"))
        lo = max(0, hi - self.n_trades)
        if hi - lo < 3:
            return np.empty((0, 3))

        sub = state.slice(lo, hi - lo)
        ts = sub["timestamp"].to_numpy().astype(np.float64)
        side = sub["side"].to_numpy()
        price = sub["price"].to_numpy().astype(np.float64)
        amount = sub["amount"].to_numpy().astype(np.float64)

        sgn = np.where(side == "buy", 1.0, -1.0)
        notional = price * amount
        tau_us = self.tau_seconds * 1_000_000.0
        x1 = sgn * np.log10(notional + 1.0)
        x2 = np.exp(-(float(t_us) - ts) / tau_us)
        x3 = (price - mid_at_t) / mid_at_t * 1e4
        return np.column_stack([x1, x2, x3])

    def compute(
        self, state: pl.DataFrame, t_us: int, mid_at_t: float
    ) -> PersistenceDiagram:
        """Return the persistence diagram of the recent trades at time `t_us`.

        `state` has columns (timestamp, side, price, amount); the last
        `n_trades` rows with timestamp <= `t_us` form the cloud.
        """
        return _vr_persistence(
            self.cloud(state, t_us, mid_at_t), self.homology_dims, self.z_stats
        )
