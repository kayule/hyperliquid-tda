"""Two exploratory ablations for Paper 2 (post-registration).

(A) Epsilon sensitivity. The zigzag VR scale epsilon is frozen at the
    0.3-quantile of train-window pairwise distances. We re-freeze at several
    quantiles and re-run base->+zigzag and the registered primary contrast
    (base+static)->+zigzag, to show that the dynamic-over-static null is not an
    artefact of the epsilon choice. The sweep runs at a coarser decision stride
    (--eps-stride) for tractability; what matters is how flat the contrast is in
    epsilon, not its absolute level.

(B) Flickering-feature ablation. The zigzag block carries two early-warning
    scalars: zz_h1_short_frac ("flickering", the fraction of short H1 bars, a
    critical-transition signature) and zz_h1_longest_death_frac (the death of
    the structural bar). At the registered stride we (i) drop flickering and
    re-run, (ii) isolate flickering alone, and (iii) isolate the two
    early-warning scalars, to show that the zigzag result is neither masked by a
    noisy flickering feature nor carried entirely by it.

Each coin is loaded once and both ablations reuse that load. The registered
freeze (lag via AMI, epsilon via the train quantile, theta) and the registered
evaluate_incremental harness are reused, so the contrasts are like-for-like with
the headline numbers. Everything here is exploratory (post-registration).

    python scripts/paper2_ablations.py --coins BTC,ETH,SOL --start 20260427 \
        --end 20260612 --train-end 20260511 --i-am-exploratory
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

from paper2_robust import freeze_and_assemble, load_coin
from tda_reversals.models.walk_forward import WalkForwardSplitter
from tda_reversals.paper2.evaluation import evaluate_incremental
from tda_reversals.paper2.purged_cv import PurgedWalkForward
from tda_reversals.paper2.zigzag import has_dionysus

FLICK = "zz_h1_short_frac"  # the "flickering" early-warning scalar
DEATH = "zz_h1_longest_death_frac"  # the structural-bar-death early-warning scalar


def _pwf(args, b, info):
    """Return the registered purged walk-forward and the span of the decisions.

    lookahead = delta + W(=H) + H, embargo = H.
    """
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


def _ev(b, info, Xb, Xe, args, run_shuffle=True):
    pwf, s0, s1 = _pwf(args, b, info)
    return evaluate_incremental(
        b.decision_ts,
        np.asarray(b.y, float),
        Xb,
        Xe,
        pwf,
        s0,
        s1,
        run_shuffle=run_shuffle,
    )


def _line(name, r):
    shuf = r.shuffle_mean_lift if r.shuffle_mean_lift is not None else float("nan")
    print(
        f"    {name:34} folds={len(r.folds)} lift={r.mean_lift:+.4f} "
        f"se={r.se_lift:.4f} t={r.t_stat:+.2f} p={r.p_two_sided:.4g} shuf={shuf:+.4f}",
        flush=True,
    )


def flickering_ablation(args, book, trades, coin):
    print(
        f"\n== {coin} FLICKERING ABLATION (stride={args.stride}, registered grid) ==",
        flush=True,
    )
    b, info = freeze_and_assemble(
        args, with_zigzag=True, grid_sec=1, book=book, trades=trades
    )
    names = b.zigzag_names
    if FLICK not in names:
        print(f"    [skip] {FLICK} not in zigzag columns: {names}", flush=True)
        return
    fi = names.index(FLICK)
    di = names.index(DEATH) if DEATH in names else None
    zz = b.zigzag
    zz_noflick = zz[:, [j for j in range(zz.shape[1]) if j != fi]]
    flick_only = zz[:, [fi]]
    ew_only = zz[:, [c for c in (fi, di) if c is not None]]
    base = b.micro
    bs = np.hstack([base, b.static_pd])
    print(
        f"    dp={b.decision_ts.size:,} pos={np.nanmean(b.y):.3%} "
        f"eps={info['eps']:.2f} "
        f"zz_cols={len(names)}",
        flush=True,
    )
    _line("base -> +zigzag(full)", _ev(b, info, base, zz, args))
    _line("base -> +zigzag(NO flicker)", _ev(b, info, base, zz_noflick, args))
    _line("base -> +flicker_only", _ev(b, info, base, flick_only, args))
    _line("base -> +earlywarn_only(2)", _ev(b, info, base, ew_only, args))
    _line("base+static -> +zigzag(full)", _ev(b, info, bs, zz, args))
    _line("base+static -> +zigzag(NO flicker)", _ev(b, info, bs, zz_noflick, args))


def epsilon_sweep(args, book, trades, coin):
    qs = [float(q) for q in args.eps_quantiles.split(",")]
    saved = args.stride
    args.stride = args.eps_stride
    print(f"\n== {coin} EPSILON SWEEP (stride={args.stride}, q in {qs}) ==", flush=True)
    for q in qs:
        b, info = freeze_and_assemble(
            args, with_zigzag=True, grid_sec=1, eps_quantile=q, book=book, trades=trades
        )
        base = b.micro
        bs = np.hstack([base, b.static_pd])
        r_bz = _ev(b, info, base, b.zigzag, args, run_shuffle=False)
        r_sz = _ev(b, info, bs, b.zigzag, args, run_shuffle=False)
        print(
            f"  q={q:.2f} eps={info['eps']:.2f} dp={b.decision_ts.size:,}: "
            f"base->+zz={r_bz.mean_lift:+.4f}"
            f"(p={r_bz.p_two_sided:.3g},f={len(r_bz.folds)}); "
            f"base+static->+zz={r_sz.mean_lift:+.4f}"
            f"(p={r_sz.p_two_sided:.3g},f={len(r_sz.folds)})",
            flush=True,
        )
    args.stride = saved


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
    ap.add_argument("--eps-stride", type=int, default=240)
    ap.add_argument("--grid-sec", type=int, default=1)
    ap.add_argument("--embargo-mult", type=float, default=1.0)
    ap.add_argument("--train-days", type=int, default=14)
    ap.add_argument("--test-days", type=int, default=5)
    ap.add_argument("--step-days", type=int, default=5)
    ap.add_argument("--eps-quantiles", default="0.2,0.3,0.4,0.5")
    ap.add_argument("--i-am-exploratory", action="store_true")
    args = ap.parse_args()
    if not args.i_am_exploratory:
        print(
            "REFUSING: pass --i-am-exploratory (these analyses are NOT the OSF-"
            "registered test; results are exploratory)."
        )
        return 2
    if not has_dionysus():
        print("ablations need dionysus (Linux/WSL).")
        return 3

    coins = [c.strip() for c in args.coins.split(",")]
    for coin in coins:
        args.coin = coin
        t0 = time.time()
        print(f"\n########## {coin} — loading once (ablations) ##########", flush=True)
        book, trades = load_coin(args)
        print(
            f"[{coin}] loaded in {(time.time() - t0) / 60:.1f} min "
            f"({len(book):,} snaps, {trades.height:,} trades)",
            flush=True,
        )
        flickering_ablation(args, book, trades, coin)
        epsilon_sweep(args, book, trades, coin)
        print(
            f"[{coin}] ABLATIONS DONE in {(time.time() - t0) / 60:.1f} min", flush=True
        )
    print("\n=== ABLATIONS DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
