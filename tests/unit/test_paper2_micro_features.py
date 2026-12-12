"""Tests for paper2.micro_features."""

from __future__ import annotations

import numpy as np
import polars as pl

from tda_reversals.data.aegis_loader import BookSnapshots
from tda_reversals.paper2.micro_features import (
    MicroConfig,
    compute_micro_features,
    feature_names,
)
from tda_reversals.paper2.ofi import compute_multilevel_ofi

US = 1_000_000


def _book(mids, bsz, asz, ts) -> BookSnapshots:
    n = len(mids)
    mids = np.asarray(mids, float)
    return BookSnapshots(
        ts=np.asarray(ts, np.int64),
        bid_px=(mids - 0.5).reshape(n, 1),
        bid_sz=np.asarray(bsz, float).reshape(n, 1),
        bid_n=np.ones((n, 1)),
        ask_px=(mids + 0.5).reshape(n, 1),
        ask_sz=np.asarray(asz, float).reshape(n, 1),
        ask_n=np.ones((n, 1)),
    )


def _empty_trades() -> pl.DataFrame:
    return pl.DataFrame(
        {"timestamp": [], "side": [], "price": [], "amount": []},
        schema={
            "timestamp": pl.Int64,
            "side": pl.Utf8,
            "price": pl.Float64,
            "amount": pl.Float64,
        },
    )


def test_imbalance_sign() -> None:
    # bid size 8 vs ask size 2 -> positive imbalance
    book = _book([100, 100], [8, 8], [2, 2], [1 * US, 2 * US])
    ts_grid = np.array([2 * US], dtype=np.int64)
    mid = np.array([100.0])
    ofi = compute_multilevel_ofi(book)
    feats = compute_micro_features(
        book,
        ts_grid,
        mid,
        ofi,
        _empty_trades(),
        MicroConfig(window_us=5 * US, depth_levels=1),
    )
    assert feats["imbalance_l0"][0] > 0
    assert np.isclose(feats["imbalance_l0"][0], (8 - 2) / (8 + 2))


def test_rel_spread() -> None:
    book = _book([100], [5], [5], [1 * US])
    ts_grid = np.array([1 * US], dtype=np.int64)
    feats = compute_micro_features(
        book,
        ts_grid,
        np.array([100.0]),
        compute_multilevel_ofi(book),
        _empty_trades(),
        MicroConfig(),
    )
    # spread = (100.5 - 99.5)/100 = 0.01
    assert np.isclose(feats["rel_spread"][0], 0.01)


def test_trade_window_counts_and_signed() -> None:
    book = _book([100, 100, 100], [5, 5, 5], [5, 5, 5], [1 * US, 2 * US, 3 * US])
    trades = pl.DataFrame(
        {
            "timestamp": [1 * US, 2 * US, 3 * US],
            "side": ["buy", "buy", "sell"],
            "price": [100.0, 100.0, 100.0],
            "amount": [1.0, 2.0, 1.0],
        }
    )
    ts_grid = np.array([3 * US], dtype=np.int64)
    feats = compute_micro_features(
        book,
        ts_grid,
        np.array([100.0]),
        compute_multilevel_ofi(book),
        trades,
        MicroConfig(window_us=5 * US, depth_levels=1),
    )
    # window (3US-5US, 3US] includes all three trades
    assert feats["trade_count"][0] == 3.0
    # signed notional = +100 +200 -100 = +200
    assert np.isclose(feats["signed_notional"][0], 200.0)


def test_schema_has_all_features() -> None:
    book = _book([100, 100], [5, 5], [5, 5], [1 * US, 2 * US])
    ts_grid = np.array([1 * US, 2 * US], dtype=np.int64)
    feats = compute_micro_features(
        book,
        ts_grid,
        np.array([100.0, 100.0]),
        compute_multilevel_ofi(book),
        _empty_trades(),
        MicroConfig(),
    )
    for name in feature_names():
        assert name in feats.columns
    assert feats.height == 2
