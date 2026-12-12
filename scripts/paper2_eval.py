"""Registered RQ evaluation for Paper 2 (registered plan §8); needs dionysus.

Freezes the hyperparameters on the training portion (embedding lag via AMI, VR
scale epsilon via a train distance quantile, tail threshold theta), assembles
the micro baseline, static-PD and zigzag features over the full span, then runs
the purged, embargoed incremental-PR-AUC harness for:

  (1) baseline            vs  baseline + static-PD     (does static topology add?)
  (2) baseline            vs  baseline + zigzag        (does dynamic topology add?)
  (3) baseline + static   vs  baseline + static + zz   (does dynamic beat static?)

with a shuffle negative control on each.

This run opens the sealed test fold. It is the run-once registered analysis
(OSF osf.io/6gbkd) and refuses to run without --run-registered-test, so the
test fold stays sealed until the registered test is run deliberately.

The exact registered invocation (stride 60 -> 65,215 decision points;
train-end 20260511 is the initial-train boundary that freezes all
hyperparameters and contains no test-fold data):
  PYTHONPATH=src python3 scripts/paper2_eval.py --coin BTC \
    --start 20260427 --end 20260612 --train-end 20260511 --stride 60 \
    --time-shift-steps 0,14821,31607,-14821,-31607 --run-registered-test
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tda_reversals.data.aegis_loader import AegisLoader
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
    label_lookahead_us,
    tail_threshold,
)
from tda_reversals.paper2.zigzag import (
    ZigzagConfig,
    estimate_epsilon,
    has_dionysus,
)

US = 1_000_000
AEGIS = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)
DAY_US = 86_400_000_000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coin", default="BTC")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument(
        "--train-end", required=True, help="YYYYMMDD; freeze on [start, train-end)"
    )
    ap.add_argument("--grid-sec", type=int, default=1)
    ap.add_argument("--horizon-sec", type=int, default=30)
    ap.add_argument("--window-steps", type=int, default=60)
    ap.add_argument("--frame-len", type=int, default=10)
    ap.add_argument("--embed-dim", type=int, default=3)
    ap.add_argument(
        "--stride",
        type=int,
        default=0,
        help="decision-point spacing in grid steps; 0 -> horizon "
        "(non-overlapping label windows)",
    )
    ap.add_argument("--train-days", type=int, default=14)
    ap.add_argument("--test-days", type=int, default=5)
    ap.add_argument("--step-days", type=int, default=5)
    ap.add_argument("--run-registered-test", action="store_true")
    ap.add_argument(
        "--time-shift-steps",
        default="0",
        help="comma-separated label-roll offsets in decision-point steps for the "
        "time-shift ALIGNMENT PLACEBO. 0 = registered alignment (reproduces the "
        "sealed result). Large non-zero offsets decouple features from labels "
        "while preserving each series' own autocorrelation. Collapse shows that "
        "the lift is alignment-dependent; it is not a stand-alone leakage test.",
    )
    args = ap.parse_args()

    if not args.run_registered_test:
        print(
            "REFUSING: this OPENS THE SEALED TEST FOLD (run-once registered "
            "analysis, OSF osf.io/6gbkd). Pass --run-registered-test to proceed."
        )
        return 2
    if not has_dionysus():
        print(
            "dionysus not importable — run this in WSL where the zigzag "
            "wheel is installed."
        )
        return 3

    step = args.grid_sec * US
    H = args.horizon_sec * US
    loader = AegisLoader(root=AEGIS)
    files = loader.day_files(args.start, args.end)
    print(f"[eval] {args.coin} {args.start}..{args.end} ({len(files)} files)")
    book = loader.load_book_snapshots(files, args.coin, dtype=np.float32)
    trades = loader.load_trades(files, args.coin)
    print(f"[eval] {len(book):,} snapshots, {trades.height:,} trades")

    ts_grid, mid = build_uniform_mid_grid(book, book.ts[0], book.ts[-1], step)
    ofi_series = compute_multilevel_ofi(book, dtype=np.float32)
    ofi_best, _ = ofi_on_grid(ofi_series, ts_grid)
    del ofi_series  # only the grid signal is needed past freezing; free the big array

    # freeze on the train portion
    train_end_us = _yyyymmdd_to_us(args.train_end)
    train_mask = ts_grid < train_end_us
    lag = select_lag_ami(np.nan_to_num(ofi_best[train_mask]), max_lag=20)
    label_cfg = TailLabelConfig(
        grid_step_us=step, horizon_us=H, quantile=0.99, embargo_us=H, pred_window_us=H
    )
    r_H = forward_log_return(mid, H // step)
    theta = tail_threshold(r_H, train_mask, label_cfg.quantile)
    stride = (
        args.stride if args.stride > 0 else (H // step)
    )  # non-overlapping by default
    win_cfg = WindowPDConfig(
        embed_dim=args.embed_dim,
        embed_lag=lag,
        window_steps=args.window_steps,
        stride=stride,
        homology_dims=(0, 1),
    )
    # sample train windows for epsilon
    W = args.window_steps
    tr_idx = np.flatnonzero(train_mask)
    tr_idx = tr_idx[tr_idx >= W]
    sample = [ofi_best[i - W : i] for i in tr_idx[:: max(1, len(tr_idx) // 300)][:300]]
    sample = [np.nan_to_num(s) for s in sample if np.isfinite(s).mean() > 0.8]
    zz_cfg = ZigzagConfig(
        embed_dim=args.embed_dim,
        embed_lag=lag,
        window_steps=args.window_steps,
        frame_len=args.frame_len,
        epsilon=estimate_epsilon(
            sample, ZigzagConfig(embed_dim=args.embed_dim, embed_lag=lag), 0.3
        ),
        stride=stride,
        homology_dims=(0, 1),
    )
    print(
        f"[eval] frozen: lag={lag} theta={theta:.2e} "
        f"epsilon={zz_cfg.epsilon:.3f} stride={stride}"
    )

    b = assemble_features(
        book,
        trades,
        label_cfg=label_cfg,
        micro_cfg=MicroConfig(window_us=H),
        win_cfg=win_cfg,
        zz_cfg=zz_cfg,
        theta=theta,
        with_zigzag=True,
        ofi_dtype=np.float32,
    )
    print(
        f"[eval] decision points={b.decision_ts.size:,}  pos_rate={np.nanmean(b.y):.3%}"
    )

    lookahead = label_lookahead_us(label_cfg)
    sp = WalkForwardSplitter(
        train_days=args.train_days,
        val_days=0,
        test_days=args.test_days,
        step_days=args.step_days,
    )
    pwf = PurgedWalkForward(sp, label_lookahead_us=lookahead, embargo_us=H)
    span0, span1 = int(b.decision_ts[0]), int(b.decision_ts[-1]) + step

    base = b.micro
    arms = [
        ("baseline + static-PD", base, b.static_pd),
        ("baseline + zigzag", base, b.zigzag),
        ("baseline+static + zigzag", np.hstack([base, b.static_pd]), b.zigzag),
    ]
    shifts = [int(s) for s in args.time_shift_steps.split(",") if s.strip() != ""]
    sec_per_step = stride * args.grid_sec
    for shift in shifts:
        if shift == 0:
            y_eval = b.y
            print(
                "\n########## ALIGNMENT shift=0  "
                "(REGISTERED reference — reproduces sealed result) ##########"
            )
        else:
            y_eval = np.roll(b.y, shift)
            days = shift * sec_per_step / 86400.0
            print(
                "\n########## TIME-SHIFT ALIGNMENT PLACEBO  "
                f"shift={shift:+d} steps (~{days:+.2f} d)  "
                f"pos_rate={np.nanmean(y_eval):.3%} ##########"
            )
        for name, X_base, X_extra in arms:
            res = evaluate_incremental(
                b.decision_ts, y_eval, X_base, X_extra, pwf, span0, span1
            )
            print(f"\n=== {name} ===\n  {res.summary()}")
            for f in res.folds:
                print(
                    f"    fold {f.fold_id}: base PR-AUC={f.baseline.pr_auc:.4f} "
                    f"aug={f.augmented.pr_auc:.4f} lift={f.lift:+.4f} "
                    f"(n={f.augmented.n}, pos={f.augmented.n_pos})"
                )
    print("\n[eval] registered test complete.")
    return 0


def _yyyymmdd_to_us(s: str) -> int:
    import datetime as dt

    d = dt.datetime(int(s[:4]), int(s[4:6]), int(s[6:8]), tzinfo=dt.UTC)
    return int(d.timestamp() * US)


if __name__ == "__main__":
    sys.exit(main())
