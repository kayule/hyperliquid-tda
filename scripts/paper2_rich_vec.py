"""Rich-vectorization battery for Paper 2, loading each coin once (exploratory).

Tests whether Paper 2's featurization-conditional null survives richer barcode
vectorizations (persistence images and sampled landscapes, calibrated on train
and frozen) in place of the registered 4-scalar summaries:

  (ref) micro -> +static_scalar      (the registered secondary, for context)
  (A)   micro -> +static_rich        does rich static beat the baseline?
  (B)   micro+static_scalar -> +static_rich
                                     does richness add over the scalars?
  (C)   micro+static_rich -> +zigzag_rich   [--with-zigzag; needs dionysus]
                                     the decision-rule contrast: does dynamic
                                     topology add over static when both are
                                     richly vectorized?

Decision rule (set before the run): a materially positive (C) would warrant its
own pre-registration; a null becomes a robustness note that strengthens Paper 2.
No confirmatory claim is made from this run either way.

    PYTHONPATH=src python3 scripts/paper2_rich_vec.py --coins BTC,ETH,SOL \
        --start 20260427 --end 20260612 --train-end 20260511 \
        --with-zigzag --i-am-exploratory
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from paper2_robust import _yyyymmdd_to_us, load_coin
from tda_reversals.models.walk_forward import WalkForwardSplitter
from tda_reversals.paper2.delay_embedding import (
    WindowPDConfig,
    select_lag_ami,
)
from tda_reversals.paper2.evaluation import evaluate_incremental
from tda_reversals.paper2.features import assemble_features
from tda_reversals.paper2.micro_features import MicroConfig
from tda_reversals.paper2.ofi import compute_multilevel_ofi, ofi_on_grid
from tda_reversals.paper2.purged_cv import PurgedWalkForward
from tda_reversals.paper2.rich_features import (
    RichBlockConfig,
    build_rich_block,
    calibrate_rich,
    window_pd_diagrams,
    window_zigzag_barcodes,
)
from tda_reversals.paper2.tail_label import (
    TailLabelConfig,
    build_uniform_mid_grid,
    forward_log_return,
    tail_threshold,
)
from tda_reversals.paper2.zigzag import (
    ZigzagConfig,
    estimate_epsilon,
    has_dionysus,
)

US = 1_000_000


def assemble_rich(coin, args):
    t0 = time.time()
    args.coin = coin
    print(f"\n######## {coin} loading once ########", flush=True)
    book, trades = load_coin(args)
    print(
        f"[{coin}] loaded {(time.time() - t0) / 60:.1f} min ({len(book):,} snaps)",
        flush=True,
    )
    step, H = args.grid_sec * US, args.horizon_sec * US
    ts_grid, mid = build_uniform_mid_grid(book, book.ts[0], book.ts[-1], step)
    ofi_best, _ = ofi_on_grid(compute_multilevel_ofi(book, dtype=np.float32), ts_grid)
    train_mask = ts_grid < _yyyymmdd_to_us(args.train_end)
    lag = int(select_lag_ami(np.nan_to_num(ofi_best[train_mask]), max_lag=20))
    r_H = forward_log_return(mid, H // step)
    theta = float(tail_threshold(r_H, train_mask, 0.99))
    label_cfg = TailLabelConfig(
        grid_step_us=step, horizon_us=H, quantile=0.99, embargo_us=H, pred_window_us=H
    )
    win_cfg = WindowPDConfig(
        embed_dim=args.embed_dim,
        embed_lag=lag,
        window_steps=args.window_steps,
        stride=args.stride,
        homology_dims=(0, 1),
    )
    b = assemble_features(
        book,
        trades,
        label_cfg=label_cfg,
        micro_cfg=MicroConfig(window_us=H),
        win_cfg=win_cfg,
        zz_cfg=None,
        theta=theta,
        with_zigzag=False,
        ofi_dtype=np.float32,
    )
    info = dict(H=H, step=step)
    return (
        b,
        np.asarray(ofi_best, float),
        np.asarray(ts_grid, np.int64),
        lag,
        win_cfg,
        info,
    )


def _ev(b, mask, info, args, Xb, Xe):
    sp = WalkForwardSplitter(
        train_days=args.train_days,
        val_days=0,
        test_days=args.test_days,
        step_days=args.step_days,
    )
    pwf = PurgedWalkForward(sp, label_lookahead_us=3 * info["H"], embargo_us=info["H"])
    ts = np.asarray(b.decision_ts, np.int64)[mask]
    yy = np.asarray(b.y, float)[mask]
    return evaluate_incremental(
        ts, yy, Xb, Xe, pwf, int(ts[0]), int(ts[-1]) + info["step"], run_shuffle=False
    )


def align_block(ts_pd, X, decision_ts):
    """Match the rows of X to ``decision_ts`` by exact timestamp.

    Returns ``(mask_over_decisions, X_aligned)``.
    """
    pos = np.searchsorted(ts_pd, decision_ts)
    pos_c = np.minimum(pos, len(ts_pd) - 1)
    ok = ts_pd[pos_c] == decision_ts
    return ok, X[pos_c[ok]]


def train_windows_sample(values, ts_grid, win_cfg, train_end_us, n=200, seed=0):
    rng = np.random.default_rng(seed)
    W = win_cfg.window_steps
    hi = int(np.searchsorted(ts_grid, train_end_us))
    ends = rng.integers(W, max(hi, W + 1), size=n)
    out = []
    for i in ends:
        seg = values[i - W + 1 : i + 1]
        if np.isfinite(seg).mean() >= win_cfg.min_finite_frac:
            out.append(np.nan_to_num(seg))
    return out


def run_coin(coin, args, rcfg):
    b, ofi_best, ts_grid, lag, win_cfg, info = assemble_rich(coin, args)
    dts = np.asarray(b.decision_ts, np.int64)
    train_end_us = _yyyymmdd_to_us(args.train_end)
    print(f"[{coin}] dp={dts.size:,} pos={np.mean(b.y):.3%} lag={lag}", flush=True)

    t0 = time.time()
    ts_pd, pds = window_pd_diagrams(ofi_best, ts_grid, win_cfg)
    train_pds = [p for t, p in zip(ts_pd, pds) if t < train_end_us]
    cal = calibrate_rich(train_pds, rcfg)
    Xr_all = build_rich_block(pds, cal, rcfg)
    mask, Xr = align_block(ts_pd, Xr_all, dts)
    print(
        f"[{coin}] static diagrams+rich block {(time.time() - t0) / 60:.1f} min "
        f"(aligned {mask.sum():,}/{dts.size:,}, width {Xr.shape[1]})",
        flush=True,
    )

    micro = np.asarray(b.micro, float)[mask]
    ssc = np.asarray(b.static_pd, float)[mask]

    r_ref = _ev(b, mask, info, args, micro, ssc)
    r_a = _ev(b, mask, info, args, micro, Xr)
    r_b = _ev(b, mask, info, args, np.hstack([micro, ssc]), Xr)
    print(
        f"[{coin}] (ref) micro -> +static_scalar:        "
        f"lift={r_ref.mean_lift:+.4f} p={r_ref.p_two_sided:.4g}",
        flush=True,
    )
    print(
        f"[{coin}] (A)   micro -> +static_rich:          "
        f"lift={r_a.mean_lift:+.4f} p={r_a.p_two_sided:.4g}",
        flush=True,
    )
    print(
        f"[{coin}] (B)   micro+st_scalar -> +static_rich: "
        f"lift={r_b.mean_lift:+.4f} p={r_b.p_two_sided:.4g}",
        flush=True,
    )

    if args.with_zigzag and has_dionysus():
        t0 = time.time()
        sample = train_windows_sample(ofi_best, ts_grid, win_cfg, train_end_us)
        eps = estimate_epsilon(
            sample,
            ZigzagConfig(embed_dim=args.embed_dim, embed_lag=lag),
            args.eps_quantile,
        )
        ts_zz, bars = window_zigzag_barcodes(
            ofi_best, ts_grid, win_cfg, frame_len=args.frame_len, epsilon=eps
        )
        train_bars = [p for t, p in zip(ts_zz, bars) if t < train_end_us]
        cal_zz = calibrate_rich(train_bars, rcfg)
        Xz_all = build_rich_block(bars, cal_zz, rcfg)
        mz, Xz = align_block(ts_zz, Xz_all, dts)
        both = mask & mz
        # re-align every block onto the common decision set
        okr = both[mask]  # rows of Xr that survive
        okz = both[mz]
        r_c = _ev(
            b,
            both,
            info,
            args,
            np.hstack([np.asarray(b.micro, float)[both], Xr[okr]]),
            Xz[okz],
        )
        print(
            f"[{coin}] zigzag rich block {(time.time() - t0) / 60:.1f} "
            f"min (eps={eps:.3g})",
            flush=True,
        )
        print(
            f"[{coin}] (C)   micro+static_rich -> +zigzag_rich: "
            f"lift={r_c.mean_lift:+.4f} "
            f"p={r_c.p_two_sided:.4g}   <-- decision-rule contrast",
            flush=True,
        )
    elif args.with_zigzag:
        print(f"[{coin}] (C) skipped: dionysus not available", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", default="BTC,ETH,SOL")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--train-end", required=True)
    ap.add_argument("--grid-sec", type=int, default=1)
    ap.add_argument("--horizon-sec", type=int, default=30)
    ap.add_argument("--window-steps", type=int, default=60)
    ap.add_argument("--embed-dim", type=int, default=3)
    ap.add_argument("--stride", type=int, default=60)
    ap.add_argument("--frame-len", type=int, default=10)
    ap.add_argument("--eps-quantile", type=float, default=0.3)
    ap.add_argument("--train-days", type=int, default=14)
    ap.add_argument("--test-days", type=int, default=5)
    ap.add_argument("--step-days", type=int, default=5)
    ap.add_argument("--pi-resolution", type=int, default=10)
    ap.add_argument("--with-zigzag", action="store_true")
    ap.add_argument("--i-am-exploratory", action="store_true")
    args = ap.parse_args()
    if not args.i_am_exploratory:
        print("REFUSING: pass --i-am-exploratory.")
        return 2
    rcfg = RichBlockConfig(pi_resolution=args.pi_resolution)
    for c in [x.strip() for x in args.coins.split(",")]:
        run_coin(c, args, rcfg)
    print("\n=== RICH_VEC DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
