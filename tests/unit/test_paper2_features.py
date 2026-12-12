"""Integration test for paper2.features.assemble_features."""

from __future__ import annotations

import numpy as np
import polars as pl

from tda_reversals.data.aegis_loader import BookSnapshots
from tda_reversals.paper2.delay_embedding import WindowPDConfig
from tda_reversals.paper2.features import assemble_features
from tda_reversals.paper2.micro_features import MicroConfig
from tda_reversals.paper2.tail_label import TailLabelConfig
from tda_reversals.paper2.zigzag import ZigzagConfig, has_dionysus

US = 1_000_000


def _synth_book(n=900, levels=5, seed=0) -> BookSnapshots:
    rng = np.random.default_rng(seed)
    ts = (np.arange(n) * (US // 2)).astype(np.int64)  # 0.5s cadence
    steps = rng.normal(0, 0.5, n)
    jump = rng.uniform(size=n) < 0.02
    steps[jump] += rng.normal(0, 8, int(jump.sum()))
    mid = 100.0 + np.cumsum(steps) * 0.01
    mid = np.maximum(mid, 1.0)
    bid_px = np.stack([mid - 0.05 * (k + 1) for k in range(levels)], axis=1)
    ask_px = np.stack([mid + 0.05 * (k + 1) for k in range(levels)], axis=1)
    sz = rng.uniform(1, 10, (n, levels))
    nn = rng.integers(1, 6, (n, levels)).astype(float)
    return BookSnapshots(
        ts=ts,
        bid_px=bid_px,
        bid_sz=sz.copy(),
        bid_n=nn.copy(),
        ask_px=ask_px,
        ask_sz=sz.copy(),
        ask_n=nn.copy(),
    )


def _synth_trades(book: BookSnapshots, seed=1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    k = len(book) // 2
    idx = np.sort(rng.choice(len(book), k, replace=False))
    return pl.DataFrame(
        {
            "timestamp": book.ts[idx].astype(np.int64),
            "ticker": ["hl:btc"] * k,
            "side": rng.choice(["buy", "sell"], k).tolist(),
            "price": ((book.bid_px[idx, 0] + book.ask_px[idx, 0]) / 2).tolist(),
            "amount": rng.uniform(0.1, 3, k).tolist(),
        }
    ).sort("timestamp")


def _cfgs():
    label = TailLabelConfig(
        grid_step_us=US,
        horizon_us=5 * US,
        quantile=0.9,
        embargo_us=5 * US,
        pred_window_us=5 * US,
    )
    micro = MicroConfig(window_us=5 * US, depth_levels=5)
    win = WindowPDConfig(
        embed_dim=2, embed_lag=3, window_steps=30, stride=1, homology_dims=(0, 1)
    )
    zz = ZigzagConfig(
        embed_dim=2,
        embed_lag=3,
        window_steps=30,
        frame_len=8,
        epsilon=50.0,
        stride=1,
        homology_dims=(0, 1),
    )
    return label, micro, win, zz


def test_assemble_aligns_all_matrices() -> None:
    book = _synth_book()
    trades = _synth_trades(book)
    label, micro, win, zz = _cfgs()
    # pass theta directly to avoid coupling the test to the internal grid length
    b = assemble_features(
        book,
        trades,
        label_cfg=label,
        micro_cfg=micro,
        win_cfg=win,
        zz_cfg=zz,
        theta=2e-3,
        with_zigzag=True,
    )

    nrows = b.decision_ts.shape[0]
    assert nrows > 0
    assert b.y.shape[0] == nrows
    assert b.micro.shape == (nrows, 9)
    assert b.static_pd.shape == (nrows, 8)  # 4 stats x 2 homology dims
    assert np.isfinite(b.y).all()  # finite labels only
    assert b.decision_ts.tolist() == sorted(b.decision_ts.tolist())

    if has_dionysus():
        assert b.zigzag is not None
        assert b.zigzag.shape[0] == nrows
        assert b.zigzag.shape[1] == len(b.zigzag_names) > 0
    else:
        assert b.zigzag is None


def test_assemble_without_zigzag() -> None:
    book = _synth_book(seed=3)
    trades = _synth_trades(book, seed=4)
    label, micro, win, _ = _cfgs()
    b = assemble_features(
        book,
        trades,
        label_cfg=label,
        micro_cfg=micro,
        win_cfg=win,
        zz_cfg=None,
        theta=2e-3,
        with_zigzag=False,
    )
    assert b.zigzag is None
    assert b.micro.shape[1] == 9 and b.static_pd.shape[1] == 8
