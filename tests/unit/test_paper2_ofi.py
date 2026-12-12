"""Tests for paper2.ofi — multi-level OFI (Cont-Kukanov-Stoikov)."""

from __future__ import annotations

import numpy as np

from tda_reversals.data.aegis_loader import BookSnapshots
from tda_reversals.paper2.ofi import (
    OFISeries,
    compute_multilevel_ofi,
    ofi_on_grid,
)

US = 1_000_000


def _book(bid_px, bid_sz, ask_px, ask_sz, ts) -> BookSnapshots:
    """Single-level BookSnapshots from per-snapshot scalars (L=1)."""
    n = len(ts)
    z = np.full((n, 1), np.nan)

    def col(v):
        return np.asarray(v, dtype=np.float64).reshape(n, 1)

    return BookSnapshots(
        ts=np.asarray(ts, dtype=np.int64),
        bid_px=col(bid_px),
        bid_sz=col(bid_sz),
        bid_n=z,
        ask_px=col(ask_px),
        ask_sz=col(ask_sz),
        ask_n=z,
    )


def test_ofi_bid_price_up_adds_full_new_size() -> None:
    # bid rises 100->101 (q 5->8), ask unchanged -> dW_bid = +8, dW_ask = 0
    b = _book([100, 101], [5, 8], [101, 101], [3, 3], [1 * US, 2 * US])
    s = compute_multilevel_ofi(b)
    assert s.best().tolist() == [8.0]


def test_ofi_bid_price_down_subtracts_old_size() -> None:
    # bid falls 100->99 (q 5->8) -> dW_bid = -q_prev = -5; ask flat -> OFI=-5
    b = _book([100, 99], [5, 8], [101, 101], [3, 3], [1 * US, 2 * US])
    s = compute_multilevel_ofi(b)
    assert s.best().tolist() == [-5.0]


def test_ofi_same_price_uses_size_delta() -> None:
    # bid price flat, q 5->8 -> dW_bid = 8-5 = 3; ask flat q 3->3 -> dW_ask = 0
    b = _book([100, 100], [5, 8], [101, 101], [3, 3], [1 * US, 2 * US])
    s = compute_multilevel_ofi(b)
    assert s.best().tolist() == [3.0]


def test_ofi_ask_pressure_sign() -> None:
    # ask falls 101->100 (more supply, q 3->4): dW_ask = +q_now = 4 -> OFI = -4
    b = _book([100, 100], [5, 5], [101, 100], [3, 4], [1 * US, 2 * US])
    s = compute_multilevel_ofi(b)
    assert s.best().tolist() == [-4.0]


def test_ofi_empty_when_single_snapshot() -> None:
    b = _book([100], [5], [101], [3], [1 * US])
    s = compute_multilevel_ofi(b)
    assert len(s) == 0


def test_ofi_ts_is_later_snapshot() -> None:
    b = _book(
        [100, 100, 100], [5, 6, 7], [101, 101, 101], [3, 3, 3], [1 * US, 2 * US, 3 * US]
    )
    s = compute_multilevel_ofi(b)
    assert s.ts.tolist() == [2 * US, 3 * US]


def test_ofi_on_grid_aligns_to_arbitrary_origin() -> None:
    # Regression check: grid with a non-step-multiple origin must still bucket
    # correctly (bin i covers (grid[i-1], grid[i]]).
    ts = np.array([1003, 1007, 1012, 1019], dtype=np.int64)  # arbitrary origin
    ofi = OFISeries(ts=ts, ofi=np.array([[1.0], [2.0], [3.0], [4.0]]))
    grid = np.array([1005, 1010, 1015, 1020], dtype=np.int64)  # step 5, origin 1005
    best, _ = ofi_on_grid(ofi, grid)
    # pair@1003 -> first grid>=1003 = 1005 (idx0); 1007->1010(idx1);
    # 1012->1015(idx2); 1019->1020(idx3)
    assert best.tolist() == [1.0, 2.0, 3.0, 4.0]
    # collision check: two pairs into one bin
    ofi2 = OFISeries(
        ts=np.array([1003, 1004], dtype=np.int64), ofi=np.array([[1.0], [2.0]])
    )
    best2, _ = ofi_on_grid(ofi2, grid)
    assert best2[0] == 3.0  # both land in bin 1005
    assert np.isnan(best2[1])  # empty bin -> NaN


def test_ofi_total_all_nan_row_is_nan() -> None:
    # Regression check: a fully-padded snapshot row totals to NaN, not 0
    ofi = OFISeries(ts=np.array([1], dtype=np.int64), ofi=np.array([[np.nan, np.nan]]))
    assert np.isnan(ofi.total()[0])
    ofi2 = OFISeries(ts=np.array([1], dtype=np.int64), ofi=np.array([[1.0, np.nan]]))
    assert ofi2.total()[0] == 1.0  # partial NaN still sums the finite part


def test_multilevel_shape() -> None:
    n = 4
    rng = np.random.default_rng(0)
    bp = np.sort(rng.uniform(90, 100, (n, 3)), axis=1)[:, ::-1]  # descending bids
    ap = np.sort(rng.uniform(100, 110, (n, 3)), axis=1)  # ascending asks
    bs = rng.uniform(1, 5, (n, 3))
    as_ = rng.uniform(1, 5, (n, 3))
    z = np.full((n, 3), np.nan)
    book = BookSnapshots(
        ts=np.arange(1, n + 1, dtype=np.int64) * US,
        bid_px=bp,
        bid_sz=bs,
        bid_n=z,
        ask_px=ap,
        ask_sz=as_,
        ask_n=z,
    )
    s = compute_multilevel_ofi(book)
    assert s.ofi.shape == (n - 1, 3)
    assert np.isfinite(s.total()).all()
