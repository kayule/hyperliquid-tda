"""Load-once exploratory battery driver for Paper 2.

Loads each coin's book and trades once and runs every analysis below from that
single load, instead of repeating the ~45-minute load for each analysis. All
analyses are exploratory.

Per coin:
  - COARSEN: 2 s and 5 s grids (three arms: static, zigzag, static->+zigzag)
    against the registered 1 s grid.
  - D2H: static-PD lift at embargo = 2H (robustness).
  - INFO-CEILING: static-PD lift at embargo = 1H, plus the information ceiling
    on the real out-of-fold scores.
  - ZIGZAG SWEEP (BTC only): zigzag frame x window grid (stride-subsampled for
    ranking) with a nested split (select on the early folds, check on the late
    folds).

    python scripts/paper2_battery_driver.py --coins BTC,ETH,SOL --start ... \
        --i-am-exploratory
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

from paper2_robust import (
    _sweep_eval,
    _yyyymmdd_to_us,
    eval_static,
    freeze_and_assemble,
    load_coin,
)
from tda_reversals.models.walk_forward import WalkForwardSplitter
from tda_reversals.paper2.evaluation import evaluate_incremental
from tda_reversals.paper2.purged_cv import PurgedWalkForward


def _pwf_span(args, b, info):
    H = info["H"]
    sp = WalkForwardSplitter(
        train_days=args.train_days,
        val_days=0,
        test_days=args.test_days,
        step_days=args.step_days,
    )
    pwf = PurgedWalkForward(
        sp, label_lookahead_us=info["embargo_us"] + H + H, embargo_us=H
    )
    return pwf, int(b.decision_ts[0]), int(b.decision_ts[-1]) + info["step"]


def three_arm(args, b, info):
    pwf, s0, s1 = _pwf_span(args, b, info)
    y = np.asarray(b.y, float)
    base = b.micro
    arms = [
        ("static-PD", base, b.static_pd),
        ("zigzag", base, b.zigzag),
        ("static->+zigzag", np.hstack([base, b.static_pd]), b.zigzag),
    ]
    for name, Xb, Xe in arms:
        r = evaluate_incremental(b.decision_ts, y, Xb, Xe, pwf, s0, s1)
        print(
            f"    {name:16} folds={len(r.folds)} lift={r.mean_lift:+.4f} "
            f"se={r.se_lift:.4f} t={r.t_stat:+.2f} p={r.p_two_sided:.4g} "
            f"shuf={r.shuffle_mean_lift:+.4f}"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", default="BTC,ETH,SOL")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--train-end", required=True)
    ap.add_argument("--horizon-sec", type=int, default=30)
    ap.add_argument("--window-steps", type=int, default=60)
    ap.add_argument("--frame-len", type=int, default=10)
    ap.add_argument("--embed-dim", type=int, default=3)
    ap.add_argument("--stride", type=int, default=60)
    ap.add_argument("--grid-sec", type=int, default=1)
    ap.add_argument("--embargo-mult", type=float, default=1.0)
    ap.add_argument("--train-days", type=int, default=14)
    ap.add_argument("--test-days", type=int, default=5)
    ap.add_argument("--step-days", type=int, default=5)
    ap.add_argument("--sweep-frame", default="5,10,20")
    ap.add_argument("--sweep-window", default="60,120")
    ap.add_argument("--sweep-stride", type=int, default=240)
    ap.add_argument("--holdout-start", default="20260531")
    ap.add_argument("--coarsen-grids", default="2,5")
    ap.add_argument("--i-am-exploratory", action="store_true")
    args = ap.parse_args()
    if not args.i_am_exploratory:
        print("REFUSING: pass --i-am-exploratory (these are NOT the registered test).")
        return 2

    import time

    coins = [c.strip() for c in args.coins.split(",")]
    grids = [int(g) for g in args.coarsen_grids.split(",")]
    for coin in coins:
        args.coin = coin
        t0 = time.time()
        print(f"\n########## {coin} — loading once ##########", flush=True)
        book, trades = load_coin(args)
        print(
            f"[{coin}] loaded in {(time.time() - t0) / 60:.1f} min "
            f"({len(book):,} snaps, {trades.height:,} trades)",
            flush=True,
        )

        # COARSENING (3-arm) at each grid
        for g in grids:
            print(f"\n== {coin} COARSEN grid={g}s ==", flush=True)
            b, info = freeze_and_assemble(
                args, with_zigzag=True, grid_sec=g, book=book, trades=trades
            )
            print(
                f"  dp={b.decision_ts.size:,} pos={np.nanmean(b.y):.3%} "
                f"lag={info['lag']} eps={info['eps']:.2f}",
                flush=True,
            )
            three_arm(args, b, info)

        # D2H robustness (static, embargo 2H)
        print(f"\n== {coin} D2H (embargo=2H, static) ==", flush=True)
        b, info = freeze_and_assemble(
            args, with_zigzag=False, embargo_mult=2.0, book=book, trades=trades
        )
        r = eval_static(b, info, args, dump_scores=False)
        print(
            f"  static-PD: folds={r['folds']} lift={r['mean_lift']:+.4f} "
            f"se={r['se']:.4f} t={r['t']:+.2f} p={r['p']:.4g}",
            flush=True,
        )

        # INFO-CEILING (static, embargo 1H, OOF scores)
        print(f"\n== {coin} INFO-CEILING (static, embargo=1H) ==", flush=True)
        b, info = freeze_and_assemble(
            args, with_zigzag=False, embargo_mult=1.0, book=book, trades=trades
        )
        r = eval_static(b, info, args, dump_scores=True)
        print(
            f"  static-PD: folds={r['folds']} "
            f"lift={r['mean_lift']:+.4f} p={r['p']:.4g}",
            flush=True,
        )
        if "info_ceiling" in r:
            ic = r["info_ceiling"]
            print(
                f"  [nats] H(Y)={ic['H_Y']:.4f}  I(micro)>={ic['I_base_lb']:.4f}  "
                f"I(micro+static)>={ic['I_aug_lb']:.4f}  dI_static~{ic['dI_incr']:.4f} "
                f"({ic['frac_of_HY']:.1%} of H(Y))  "
                f"Youden<= {ic['youden_ceiling_aug']:.3f}",
                flush=True,
            )

        # SWEEP (BTC only): zigzag frame x window, stride-subsampled, nested split
        if coin == "BTC":
            print(
                f"\n== {coin} ZIGZAG SWEEP (stride={args.sweep_stride}) ==", flush=True
            )
            holdout_us = _yyyymmdd_to_us(args.holdout_start)
            frames = [int(x) for x in args.sweep_frame.split(",")]
            windows = [int(x) for x in args.sweep_window.split(",")]
            saved_stride = args.stride
            args.stride = args.sweep_stride
            best = None
            for fl in frames:
                for ws in windows:
                    if ws // fl < 2:
                        continue  # need >=2 frames for a zigzag
                    b, info = freeze_and_assemble(
                        args,
                        with_zigzag=True,
                        frame_len=fl,
                        window_steps=ws,
                        grid_sec=1,
                        book=book,
                        trades=trades,
                    )
                    sr = _sweep_eval(b, info, args, holdout_us)
                    print(
                        f"  frame={fl} window={ws} eps={info['eps']:.2f}  "
                        f"reg(zz-over-static)={sr['reg_lift']:+.4f}"
                        f"(p={sr['reg_p']:.3g},f={sr['reg_folds']})  "
                        f"held-out={sr['hold_lift']:+.4f}"
                        f"(p={sr['hold_p']:.3g},f={sr['hold_folds']})",
                        flush=True,
                    )
                    if best is None or (
                        np.isfinite(sr["reg_lift"])
                        and sr["reg_lift"] > best["reg_lift"]
                    ):
                        best = dict(sr, frame=fl, window=ws)
            args.stride = saved_stride
            if best:
                verdict = (
                    "EXPLORATORY SIGNAL (motivates fresh pre-reg)"
                    if (
                        np.isfinite(best["hold_p"])
                        and best["hold_p"] < 0.05
                        and best["hold_lift"] > 0
                    )
                    else "dynamic null holds under tuning"
                )
                print(
                    f"  BEST frame={best['frame']} window={best['window']} "
                    f"reg={best['reg_lift']:+.4f} "
                    f"held-out={best['hold_lift']:+.4f} -> {verdict}",
                    flush=True,
                )
        print(f"\n[{coin}] DONE in {(time.time() - t0) / 60:.1f} min", flush=True)
    print("\n=== BATTERY2 DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
