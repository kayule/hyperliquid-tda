"""Microstructure features on the decision grid for Paper 2 (registered plan §8).

These are the baseline the topological features must beat or augment: book
imbalance, depth imbalance, relative spread, order-count, trailing realized
volatility, trailing OFI, and trade intensity / signed flow. All are ex-ante
(as-of book state at or before t; trailing windows look only backward), so the
matrix is leakage-free at each decision time t.

Feature columns (per grid timestamp):
  imbalance_l0        (bid_sz0 - ask_sz0) / (bid_sz0 + ask_sz0)
  imbalance_depth     same over the top `depth_levels` levels
  rel_spread          (ask_px0 - bid_px0) / mid
  order_count         sum of level order counts (the aegis `n` proxy), top levels
  realized_vol        std of grid mid log-returns over the trailing window
  ofi_best_sum        trailing sum of touch-level OFI
  ofi_total_sum       trailing sum of all-level OFI
  trade_count         number of trades in the trailing window
  signed_notional     net signed trade notional in the trailing window
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from tda_reversals.data.aegis_loader import BookSnapshots
from tda_reversals.paper2.ofi import OFISeries

_FEATURES = (
    "imbalance_l0",
    "imbalance_depth",
    "rel_spread",
    "order_count",
    "realized_vol",
    "ofi_best_sum",
    "ofi_total_sum",
    "trade_count",
    "signed_notional",
)


@dataclass(frozen=True)
class MicroConfig:
    """Frozen microstructure-feature parameters."""

    window_us: int = 30_000_000  # trailing window for vol / OFI / trade stats
    depth_levels: int = 5  # levels for depth imbalance / order count


def compute_micro_features(
    book: BookSnapshots,
    ts_grid: NDArray[np.int64],
    mid_grid: NDArray[np.float64],
    ofi: OFISeries,
    trades: pl.DataFrame,
    cfg: MicroConfig,
) -> pl.DataFrame:
    """Compute the microstructure feature matrix on `ts_grid`.

    Parameters
    ----------
    book : BookSnapshots
        L2 snapshots, for the as-of book state.
    ts_grid, mid_grid : ndarray
        Uniform grid and its as-of mid (from `tail_label.build_uniform_mid_grid`).
    ofi : OFISeries
        Per-pair multi-level OFI (from `ofi.compute_multilevel_ofi`).
    trades : pl.DataFrame
        Trades with ``timestamp``, ``side``, ``price`` and ``amount``.
    cfg : MicroConfig
        Window and depth parameters.

    Returns
    -------
    pl.DataFrame
        A ``timestamp`` column plus one column per name in `feature_names()`.
    """
    n = len(ts_grid)
    L = cfg.depth_levels
    W = cfg.window_us
    step = int(ts_grid[1] - ts_grid[0]) if n > 1 else W
    w_steps = max(1, W // step)

    # --- as-of book state ---
    j = np.searchsorted(book.ts, ts_grid, side="right") - 1
    valid = j >= 0
    jj = np.clip(j, 0, len(book) - 1)
    bsz0 = book.bid_sz[jj, 0]
    asz0 = book.ask_sz[jj, 0]
    bpx0 = book.bid_px[jj, 0]
    apx0 = book.ask_px[jj, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        imb_l0 = (bsz0 - asz0) / (bsz0 + asz0)
        depth_b = np.nansum(book.bid_sz[jj, :L], axis=1)
        depth_a = np.nansum(book.ask_sz[jj, :L], axis=1)
        imb_depth = (depth_b - depth_a) / (depth_b + depth_a)
        rel_spread = (apx0 - bpx0) / mid_grid
    order_count = np.nansum(book.bid_n[jj, :L], axis=1) + np.nansum(
        book.ask_n[jj, :L], axis=1
    )
    for arr in (imb_l0, imb_depth, rel_spread, order_count):
        arr[~valid] = np.nan

    # --- trailing realized vol from grid mid log-returns ---
    logmid = np.where((mid_grid > 0) & np.isfinite(mid_grid), np.log(mid_grid), np.nan)
    dlog = np.diff(logmid, prepend=np.nan)
    realized_vol = _trailing_std(dlog, w_steps)

    # --- trailing OFI sums (per-pair OFI bucketed by grid window) ---
    ofi_best_sum = _trailing_event_sum(ofi.ts, ofi.best(), ts_grid, W)
    ofi_total_sum = _trailing_event_sum(ofi.ts, ofi.total(), ts_grid, W)

    # --- trailing trade stats ---
    t_ts = trades["timestamp"].to_numpy()
    t_sign = np.where(trades["side"].to_numpy() == "buy", 1.0, -1.0)
    t_notional = trades["price"].to_numpy().astype(np.float64) * trades[
        "amount"
    ].to_numpy().astype(np.float64)
    # trailing window (t-W, t], left edge exclusive to match the OFI window
    lo = np.searchsorted(t_ts, ts_grid - W, side="right")
    hi = np.searchsorted(t_ts, ts_grid, side="right")
    trade_count = (hi - lo).astype(np.float64)
    csum_signed = np.concatenate([[0.0], np.cumsum(t_sign * t_notional)])
    signed_notional = csum_signed[hi] - csum_signed[lo]

    out = {
        "timestamp": ts_grid.astype(np.int64),
        "imbalance_l0": imb_l0,
        "imbalance_depth": imb_depth,
        "rel_spread": rel_spread,
        "order_count": order_count.astype(np.float64),
        "realized_vol": realized_vol,
        "ofi_best_sum": ofi_best_sum,
        "ofi_total_sum": ofi_total_sum,
        "trade_count": trade_count,
        "signed_notional": signed_notional,
    }
    schema = {"timestamp": pl.Int64, **dict.fromkeys(_FEATURES, pl.Float64)}
    return pl.DataFrame(out, schema=schema)


def feature_names() -> list[str]:
    """Return the microstructure feature names in column order."""
    return list(_FEATURES)


def _trailing_std(dlog: NDArray[np.float64], w_steps: int) -> NDArray[np.float64]:
    """Std of the last `w_steps` finite log-returns ending at each index."""
    n = len(dlog)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        seg = dlog[max(0, i - w_steps + 1) : i + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 2:
            out[i] = float(seg.std())
    return out


def _trailing_event_sum(
    ev_ts: NDArray[np.int64],
    ev_val: NDArray[np.float64],
    ts_grid: NDArray[np.int64],
    window_us: int,
) -> NDArray[np.float64]:
    """Sum the event values with timestamp in (t - window_us, t] for each grid t.

    NaN event values count as 0.
    """
    if len(ev_ts) == 0:
        return np.zeros(len(ts_grid), dtype=np.float64)
    val = np.where(np.isfinite(ev_val), ev_val, 0.0)
    csum = np.concatenate([[0.0], np.cumsum(val)])
    lo = np.searchsorted(ev_ts, ts_grid - window_us, side="right")
    hi = np.searchsorted(ev_ts, ts_grid, side="right")
    return csum[hi] - csum[lo]
