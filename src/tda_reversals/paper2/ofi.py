"""Multi-level order-flow imbalance (OFI) for Paper 2 (registered plan §5).

OFI is the Cont--Kukanov--Stoikov flow variable: the signed change in
depth at the touch (and, in the multi-level extension, at each of the first
L price levels) between consecutive book snapshots. It is the clean,
fully-computable pressure-side proxy whose *dynamic topology* Paper 2
evaluates.

Definitions (per consecutive snapshot pair n-1 -> n, level m):

    dW^bid_m  =  I(P^b_m,n >= P^b_m,n-1) q^b_m,n  -  I(P^b_m,n <= P^b_m,n-1) q^b_m,n-1
    dW^ask_m  =  I(P^a_m,n <= P^a_m,n-1) q^a_m,n  -  I(P^a_m,n >= P^a_m,n-1) q^a_m,n-1
    OFI_m     =  dW^bid_m - dW^ask_m

Positive OFI = net buy pressure. OFI is a *flow*: it is additive over an
interval, so aggregating to a coarser grid is a sum (see `ofi_on_grid`). Level m
uses that level's price and size; NaN-padded levels (snapshots with fewer than L
levels on a side) yield NaN OFI for that level, left for the caller to fill or
mask.

The construction is ex-ante and leakage-free: OFI at snapshot n uses only
snapshots <= n.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from tda_reversals.data.aegis_loader import BookSnapshots


@dataclass
class OFISeries:
    """Per-snapshot-pair multi-level OFI.

    ts: (m,) int64 us — timestamp of the *later* snapshot in each pair
        (so OFI[i] is the flow over (ts_book[i], ts_book[i+1]]).
    ofi: (m, L) float64 per-level OFI; NaN where a level was padded.
    """

    ts: np.ndarray
    ofi: np.ndarray

    def __len__(self) -> int:
        return len(self.ts)

    def best(self) -> np.ndarray:
        """Touch-level (level-0) OFI, the classic CKS scalar."""
        return self.ofi[:, 0]

    def total(self) -> np.ndarray:
        """Sum of the per-level OFI across levels, ignoring NaN levels.

        A row that is entirely NaN (a fully padded snapshot) gives NaN, not 0, so
        genuine zero net flow stays distinguishable from missing data.
        """
        with np.errstate(invalid="ignore"):
            s = np.nansum(self.ofi, axis=1)
        all_nan = np.all(np.isnan(self.ofi), axis=1)
        return np.where(all_nan, np.nan, s)


def _level_ofi(
    p0: np.ndarray, p1: np.ndarray, s0: np.ndarray, s1: np.ndarray, is_bid: bool
) -> np.ndarray:
    """Per-element OFI contribution for one side at one level.

    NaN wherever any of the four inputs is NaN (a padded level on either snapshot).
    """
    # use a zero of the inputs' dtype so float32 books stay float32 (a python
    # 0.0 would promote the whole computation to float64 and double peak memory
    # on long spans).
    z = s1.dtype.type(0)
    if is_bid:
        dW = np.where(p1 >= p0, s1, z) - np.where(p1 <= p0, s0, z)
    else:
        dW = np.where(p1 <= p0, s1, z) - np.where(p1 >= p0, s0, z)
    if dW.dtype.kind != "f":
        dW = dW.astype(np.float64)
    bad = ~(np.isfinite(p0) & np.isfinite(p1) & np.isfinite(s0) & np.isfinite(s1))
    dW[bad] = np.nan
    return dW


def compute_multilevel_ofi(
    book: BookSnapshots, levels: int | None = None, dtype: type = np.float64
) -> OFISeries:
    """Multi-level OFI vector for each consecutive snapshot pair.

    Args:
        book: BookSnapshots (sorted ascending by ts).
        levels: number of price levels L to use (default: all available).
        dtype: output dtype for the OFI array (float32 halves memory on long
            spans; default float64).

    Returns
    -------
        OFISeries with ts of length n-1 and ofi of shape (n-1, L). Empty if
        the book has fewer than 2 snapshots.
    """
    n = len(book)
    L = book.bid_px.shape[1] if levels is None else min(levels, book.bid_px.shape[1])
    if n < 2:
        return OFISeries(np.empty(0, dtype=np.int64), np.empty((0, L), dtype=dtype))

    bp, bs = book.bid_px[:, :L], book.bid_sz[:, :L]
    ap, as_ = book.ask_px[:, :L], book.ask_sz[:, :L]

    bid = _level_ofi(bp[:-1], bp[1:], bs[:-1], bs[1:], is_bid=True)
    ask = _level_ofi(ap[:-1], ap[1:], as_[:-1], as_[1:], is_bid=False)
    ofi = (bid - ask).astype(dtype, copy=False)  # (n-1, L)

    return OFISeries(ts=book.ts[1:].copy(), ofi=ofi)


def ofi_on_grid(
    series: OFISeries, ts_grid: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sum per-pair OFI into the bins of an explicit decision grid.

    Bin i covers (ts_grid[i-1], ts_grid[i]] — i.e. each per-pair OFI is assigned
    to the first grid point at or after its timestamp — so the result is aligned
    to the same origin as `ts_grid`, whatever that origin is. Returns
    (best_grid, total_grid) of length len(ts_grid); a bin with no pairs is NaN.
    Pairs after the last grid point are dropped.
    """
    n = len(ts_grid)
    best = np.full(n, np.nan, dtype=np.float64)
    total = np.full(n, np.nan, dtype=np.float64)
    if len(series) == 0 or n == 0:
        return best, total
    # first grid index at or after each pair timestamp
    bin_idx = np.searchsorted(ts_grid, series.ts, side="left")
    in_range = bin_idx < n
    b = bin_idx[in_range]
    sb = series.best()[in_range]
    st = series.total()[in_range]
    cnt = np.zeros(n, dtype=np.int64)
    acc_b = np.zeros(n, dtype=np.float64)
    acc_t = np.zeros(n, dtype=np.float64)
    ok_b = np.isfinite(sb)
    ok_t = np.isfinite(st)
    np.add.at(acc_b, b[ok_b], sb[ok_b])
    np.add.at(acc_t, b[ok_t], st[ok_t])
    np.add.at(cnt, b, 1)
    hit = cnt > 0
    best[hit] = acc_b[hit]
    total[hit] = acc_t[hit]
    return best, total
