"""Prefix-invariance audit for Paper 2 feature causality.

For sampled decision times, compute the registered feature blocks twice:

1. from a longer stream containing observations after the decision time; and
2. from a prefix truncated exactly at the decision time.

Every feature row at that time must be identical. This is a stronger audit of
as-of construction than a label-shift placebo: future observations are removed
from the feature builder itself.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tda_reversals.data.aegis_loader import AegisLoader, BookSnapshots
from tda_reversals.paper2.delay_embedding import (
    WindowPDConfig,
    window_pd_features,
)
from tda_reversals.paper2.micro_features import (
    MicroConfig,
    compute_micro_features,
)
from tda_reversals.paper2.ofi import compute_multilevel_ofi, ofi_on_grid
from tda_reversals.paper2.tail_label import build_uniform_mid_grid
from tda_reversals.paper2.zigzag import (
    ZigzagConfig,
    has_dionysus,
    zigzag_features,
)

US = 1_000_000
FROZEN = {
    "BTC": {"lag": 14, "epsilon": 7.044},
    "ETH": {"lag": 12, "epsilon": 187.890},
    "SOL": {"lag": 11, "epsilon": 1146.608},
}


def _slice_book(book: BookSnapshots, start_us: int, end_us: int) -> BookSnapshots:
    keep = (book.ts >= start_us) & (book.ts <= end_us)
    return BookSnapshots(
        ts=book.ts[keep],
        bid_px=book.bid_px[keep],
        bid_sz=book.bid_sz[keep],
        bid_n=book.bid_n[keep],
        ask_px=book.ask_px[keep],
        ask_sz=book.ask_sz[keep],
        ask_n=book.ask_n[keep],
    )


def _slice_trades(trades: pl.DataFrame, start_us: int, end_us: int) -> pl.DataFrame:
    return trades.filter(
        (pl.col("timestamp") >= start_us) & (pl.col("timestamp") <= end_us)
    )


def _feature_frames(
    book: BookSnapshots,
    trades: pl.DataFrame,
    *,
    grid_start_us: int,
    grid_end_exclusive_us: int,
    lag: int,
    epsilon: float,
) -> dict[str, pl.DataFrame]:
    step = US
    ts_grid, mid = build_uniform_mid_grid(
        book, grid_start_us, grid_end_exclusive_us, step
    )
    ofi = compute_multilevel_ofi(book, dtype=np.float32)
    ofi_best, _ = ofi_on_grid(ofi, ts_grid)

    micro = compute_micro_features(
        book, ts_grid, mid, ofi, trades, MicroConfig(window_us=30 * US)
    )
    win_cfg = WindowPDConfig(
        embed_dim=3,
        embed_lag=lag,
        window_steps=60,
        stride=60,
        homology_dims=(0, 1),
    )
    static = window_pd_features(ofi_best, ts_grid, win_cfg)
    zz_cfg = ZigzagConfig(
        embed_dim=3,
        embed_lag=lag,
        window_steps=60,
        frame_len=10,
        epsilon=epsilon,
        stride=60,
        homology_dims=(0, 1),
    )
    zigzag = zigzag_features(ofi_best, ts_grid, zz_cfg)
    return {"micro": micro, "static": static, "zigzag": zigzag}


def _compare_row(
    full: pl.DataFrame, prefix: pl.DataFrame, timestamp: int, block: str
) -> float:
    columns = [c for c in full.columns if c != "timestamp"]
    a = full.filter(pl.col("timestamp") == timestamp).select(columns).to_numpy()
    b = prefix.filter(pl.col("timestamp") == timestamp).select(columns).to_numpy()
    if a.shape != (1, len(columns)) or b.shape != a.shape:
        raise AssertionError(
            f"{block}: missing or duplicated row at {timestamp}: "
            f"full={a.shape}, prefix={b.shape}"
        )
    np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-10, equal_nan=True)
    finite = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.0


def _iso(timestamp_us: int) -> str:
    return dt.datetime.fromtimestamp(timestamp_us / US, tz=dt.UTC).isoformat()


def audit_coin(root: Path, coin: str, date: str, minutes: int, n_cutoffs: int) -> None:
    if coin not in FROZEN:
        raise ValueError(f"no registered frozen parameters for {coin}")
    loader = AegisLoader(root=root)
    files = loader.day_files(date, date)
    if not files:
        raise FileNotFoundError(f"no archive file for {date} under {root}")

    raw_book = loader.load_book_snapshots(files, coin, dtype=np.float32)
    raw_trades = loader.load_trades(files, coin)
    start_us = int(raw_book.ts[0])
    requested_end = start_us + minutes * 60 * US
    end_us = min(requested_end, int(raw_book.ts[-1]))
    book = _slice_book(raw_book, start_us, end_us)
    trades = _slice_trades(raw_trades, start_us, end_us)
    cfg = FROZEN[coin]

    full = _feature_frames(
        book,
        trades,
        grid_start_us=start_us,
        grid_end_exclusive_us=end_us,
        lag=int(cfg["lag"]),
        epsilon=float(cfg["epsilon"]),
    )
    common = (
        full["static"]
        .select("timestamp")
        .join(full["zigzag"].select("timestamp"), on="timestamp", how="inner")[
            "timestamp"
        ]
        .to_numpy()
    )
    if common.size < n_cutoffs + 1:
        raise AssertionError(
            f"{coin}: only {common.size} common feature rows; increase --minutes"
        )
    positions = np.linspace(1, common.size - 1, n_cutoffs, dtype=int)
    cutoffs = np.unique(common[positions])
    print(
        f"[prefix-audit] {coin} date={date} minutes={minutes} "
        f"rows={common.size} cutoffs={len(cutoffs)}"
    )

    for cutoff in cutoffs:
        cutoff = int(cutoff)
        prefix_book = _slice_book(book, start_us, cutoff)
        prefix_trades = _slice_trades(trades, start_us, cutoff)
        prefix = _feature_frames(
            prefix_book,
            prefix_trades,
            grid_start_us=start_us,
            grid_end_exclusive_us=cutoff + US,
            lag=int(cfg["lag"]),
            epsilon=float(cfg["epsilon"]),
        )
        diffs = {
            block: _compare_row(full[block], prefix[block], cutoff, block)
            for block in ("micro", "static", "zigzag")
        }
        print(
            f"  PASS cutoff={_iso(cutoff)} "
            + " ".join(f"{k}_max_abs={v:.3g}" for k, v in diffs.items())
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(
            os.environ.get(
                "AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis"
            )
        ),
    )
    ap.add_argument("--coins", default="BTC,ETH,SOL")
    ap.add_argument("--date", default="20260601")
    ap.add_argument("--minutes", type=int, default=90)
    ap.add_argument("--cutoffs", type=int, default=4)
    args = ap.parse_args()
    if not has_dionysus():
        raise RuntimeError(
            "dionysus is required so the registered zigzag block is audited"
        )
    for coin in [x.strip().upper() for x in args.coins.split(",") if x.strip()]:
        audit_coin(args.root, coin, args.date, args.minutes, args.cutoffs)
    print("[prefix-audit] ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
