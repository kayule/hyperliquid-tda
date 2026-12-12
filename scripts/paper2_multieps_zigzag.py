"""Multi-epsilon zigzag arm: a simple multiparameter stack (exploratory robustness).

The registered dynamic arm is union zigzag at a single frozen eps, which
discards the scale axis and leaves the null open to the objection that it
concerns one scale slice rather than temporal topology. This runs a fairer
dynamic arm: zigzag summaries at K pre-frozen eps quantiles (train
pairwise-distance quantiles {0.2,0.3,0.4,0.5}, 0.3 being the registered eps)
concatenated into one block, and re-runs the decisive contrast

    static  ->  + multi-eps zigzag      (does multi-scale dynamic beat static?)

alongside base -> +multi-eps-zigzag for context. Needs dionysus. Every eps is
frozen on the initial train portion; there is no test-fold tuning.

    PYTHONPATH=src python3 scripts/paper2_multieps_zigzag.py --coins BTC,ETH,SOL \
        --start 20260427 --end 20260612 --train-end 20260511 --i-am-exploratory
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
    multi_eps_zigzag_features,
)

US = 1_000_000


def assemble(coin, args):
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
    return b, np.asarray(ofi_best, float), np.asarray(ts_grid, np.int64), lag, info


def _ev(b, info, args, Xb, Xe, shuffle=False):
    sp = WalkForwardSplitter(
        train_days=args.train_days,
        val_days=0,
        test_days=args.test_days,
        step_days=args.step_days,
    )
    pwf = PurgedWalkForward(sp, label_lookahead_us=3 * info["H"], embargo_us=info["H"])
    ts = np.asarray(b.decision_ts, np.int64)
    return evaluate_incremental(
        ts,
        np.asarray(b.y, float),
        Xb,
        Xe,
        pwf,
        int(ts[0]),
        int(ts[-1]) + info["step"],
        run_shuffle=shuffle,
    )


def align(ts_feat, X, dts):
    pos = np.minimum(np.searchsorted(ts_feat, dts), len(ts_feat) - 1)
    ok = ts_feat[pos] == dts
    return ok, X[pos[ok]]


def train_sample(values, ts_grid, W, min_frac, train_end_us, n=200, seed=0):
    rng = np.random.default_rng(seed)
    hi = int(np.searchsorted(ts_grid, train_end_us))
    ends = rng.integers(W, max(hi, W + 1), size=n)
    out = []
    for i in ends:
        seg = values[i - W + 1 : i + 1]
        if np.isfinite(seg).mean() >= min_frac:
            out.append(np.nan_to_num(seg))
    return out


def run_coin(coin, args):
    if not has_dionysus():
        print(f"[{coin}] SKIP: dionysus unavailable")
        return
    b, ofi_best, ts_grid, lag, info = assemble(coin, args)
    dts = np.asarray(b.decision_ts, np.int64)
    train_end_us = _yyyymmdd_to_us(args.train_end)
    zz_cfg = ZigzagConfig(
        embed_dim=args.embed_dim,
        embed_lag=lag,
        window_steps=args.window_steps,
        frame_len=args.frame_len,
        stride=args.stride,
        homology_dims=(0, 1),
    )
    sample = train_sample(
        ofi_best, ts_grid, args.window_steps, zz_cfg.min_finite_frac, train_end_us
    )
    qs = tuple(float(x) for x in args.eps_quantiles.split(","))
    eps_list = tuple(
        estimate_epsilon(
            sample, ZigzagConfig(embed_dim=args.embed_dim, embed_lag=lag), q
        )
        for q in qs
    )
    print(
        f"[{coin}] frozen eps (q={qs}): {[round(e, 3) for e in eps_list]}", flush=True
    )

    t0 = time.time()
    zdf = multi_eps_zigzag_features(ofi_best, ts_grid, zz_cfg, eps_list)
    ts_z = zdf["timestamp"].to_numpy()
    Xz_all = zdf.drop("timestamp").to_numpy()
    ok, Xz = align(ts_z, Xz_all, dts)
    print(
        f"[{coin}] multi-eps zigzag block {(time.time() - t0) / 60:.1f} min "
        f"(aligned {ok.sum():,}/{dts.size:,}, width {Xz.shape[1]})",
        flush=True,
    )

    # restrict every arm to the aligned decision set
    class _B:
        decision_ts = dts[ok]
        y = np.asarray(b.y, float)[ok]

    micro = np.asarray(b.micro, float)[ok]
    ssc = np.asarray(b.static_pd, float)[ok]

    r_base = _ev(_B, info, args, micro, Xz)
    r_stat = _ev(_B, info, args, np.hstack([micro, ssc]), Xz, shuffle=True)
    print(
        f"[{coin}] base -> +multi-eps-zigzag:   "
        f"lift={r_base.mean_lift:+.4f} p={r_base.p_two_sided:.4g}",
        flush=True,
    )
    print(
        f"[{coin}] static -> +multi-eps-zigzag: "
        f"lift={r_stat.mean_lift:+.4f} p={r_stat.p_two_sided:.4g} "
        f"shuffle={r_stat.shuffle_mean_lift:+.4f}  "
        "<-- decisive multi-scale dynamic-over-static",
        flush=True,
    )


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
    ap.add_argument("--eps-quantiles", default="0.2,0.3,0.4,0.5")
    ap.add_argument("--train-days", type=int, default=14)
    ap.add_argument("--test-days", type=int, default=5)
    ap.add_argument("--step-days", type=int, default=5)
    ap.add_argument("--i-am-exploratory", action="store_true")
    args = ap.parse_args()
    if not args.i_am_exploratory:
        print("REFUSING: pass --i-am-exploratory.")
        return 2
    for c in [x.strip() for x in args.coins.split(",")]:
        run_coin(c, args)
    print("\n=== MULTIEPS ZIGZAG DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
