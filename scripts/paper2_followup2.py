"""Follow-up robustness analyses for Paper 2, loading each coin once (exploratory).

(A) GARCH(1,1) baseline, a test of the "volatility, not precursor" reading: fit
    a zero-mean GARCH(1,1) on the train-portion decision-grid returns, filter
    the conditional volatility causally over the full grid (frozen parameters)
    and add that forecast to the baseline. If the static-PD lift over
    base+GARCH is much smaller than over base alone, the static topology is
    largely a volatility proxy.

(B) Feature importance: permutation importance (drop in held-out PR-AUC) of
    each of the 8 static-PD scalars in the base+static model, to see which
    carry the lift.

(C) Directional asymmetry: split the |move| onsets into up-tail and down-tail
    (sign of the largest |r_H| in the prediction window) and re-run
    base->+static for each side.

Reuses the registered freeze (lag via AMI, theta on train) and
evaluate_incremental. (A) needs `arch` (pip install arch); (B) and (C) need
only the core stack.

    PYTHONPATH=src python3 scripts/paper2_followup2.py --coins BTC,ETH,SOL \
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
from tda_reversals.paper2.baselines import GBTBaseline, score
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
    step, H, W = args.grid_sec * US, args.horizon_sec * US, args.window_steps
    Hs = H // step
    ts_grid, mid = build_uniform_mid_grid(book, book.ts[0], book.ts[-1], step)
    ofi_best, _ = ofi_on_grid(compute_multilevel_ofi(book, dtype=np.float32), ts_grid)
    train_mask = ts_grid < _yyyymmdd_to_us(args.train_end)
    lag = int(select_lag_ami(np.nan_to_num(ofi_best[train_mask]), max_lag=20))
    label_cfg = TailLabelConfig(
        grid_step_us=step, horizon_us=H, quantile=0.99, embargo_us=H, pred_window_us=H
    )
    r_H = forward_log_return(mid, Hs)  # signed H-horizon grid return
    theta = float(tail_threshold(r_H, train_mask, 0.99))
    win_cfg = WindowPDConfig(
        embed_dim=args.embed_dim,
        embed_lag=lag,
        window_steps=W,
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
    info = dict(H=H, step=step, Hs=Hs, embargo_us=H)
    return (
        b,
        np.asarray(mid, float),
        np.asarray(ts_grid, np.int64),
        np.asarray(r_H, float),
        theta,
        info,
    )


def _pwf(b, info, args):
    sp = WalkForwardSplitter(
        train_days=args.train_days,
        val_days=0,
        test_days=args.test_days,
        step_days=args.step_days,
    )
    pwf = PurgedWalkForward(sp, label_lookahead_us=3 * info["H"], embargo_us=info["H"])
    return pwf, int(b.decision_ts[0]), int(b.decision_ts[-1]) + info["step"]


def _ev(b, info, Xb, Xe, args, y=None):
    pwf, s0, s1 = _pwf(b, info, args)
    yy = np.asarray(b.y if y is None else y, float)
    return evaluate_incremental(
        b.decision_ts, yy, Xb, Xe, pwf, s0, s1, run_shuffle=False
    )


def garch_baseline(coin, b, mid, ts_grid, args, info):
    print(f"\n== {coin} GARCH(1,1) BASELINE ==", flush=True)
    try:
        from arch import arch_model
    except Exception as e:
        print(f"   [skip] arch not installed: {e}", flush=True)
        return
    gi = np.clip(
        np.searchsorted(ts_grid, b.decision_ts, side="right") - 1, 0, len(mid) - 1
    )
    lm = np.log(np.where(mid[gi] > 0, mid[gi], np.nan))
    ret = np.diff(lm, prepend=np.nan)  # decision-grid log returns
    ret = np.nan_to_num(ret) * 1e4  # bps, numerical stability
    trm = b.decision_ts < _yyyymmdd_to_us(args.train_end)
    res = arch_model(ret[trm], mean="Zero", vol="Garch", p=1, q=1, rescale=False).fit(
        disp="off", show_warning=False
    )
    cv = (
        arch_model(ret, mean="Zero", vol="Garch", p=1, q=1, rescale=False)
        .fix(res.params)
        .conditional_volatility
    )  # ex-ante cond vol, frozen params
    g = np.nan_to_num(cv).reshape(-1, 1).astype(np.float64)
    base = b.micro
    bg = np.hstack([base, g])
    r1 = _ev(b, info, base, b.static_pd, args)  # base -> +static (registered)
    r2 = _ev(b, info, base, g, args)  # base -> +garch
    r3 = _ev(b, info, bg, b.static_pd, args)  # (base+garch) -> +static
    print(
        f"   base -> +static:          lift={r1.mean_lift:+.4f} p={r1.p_two_sided:.4g}",
        flush=True,
    )
    print(
        f"   base -> +GARCH-vol:       lift={r2.mean_lift:+.4f} p={r2.p_two_sided:.4g}",
        flush=True,
    )
    print(
        f"   (base+GARCH) -> +static:  lift={r3.mean_lift:+.4f} "
        f"p={r3.p_two_sided:.4g}  "
        f"[retained {100 * r3.mean_lift / max(r1.mean_lift, 1e-9):.0f}% of "
        "the static lift]",
        flush=True,
    )


def feature_importance(coin, b, args):
    print(
        f"\n== {coin} STATIC-PD PERMUTATION IMPORTANCE (held-out PR-AUC drop) ==",
        flush=True,
    )
    pwf, s0, s1 = _pwf(
        b, info=dict(H=args.horizon_sec * US, step=args.grid_sec * US), args=args
    )
    y = np.asarray(b.y, float)
    names = b.static_pd_names
    nmic = b.micro.shape[1]
    rng = np.random.default_rng(0)
    drops = np.zeros(len(names))
    nf = 0
    for pf in pwf.folds(np.asarray(b.decision_ts, np.int64), s0, s1):
        tr = pf.train_idx[np.isfinite(y[pf.train_idx])]
        te = pf.test_idx[np.isfinite(y[pf.test_idx])]
        if tr.size < 200 or te.size == 0 or y[te].sum() < 5 or y[tr].sum() == 0:
            continue
        Xtr = np.hstack([b.micro[tr], b.static_pd[tr]])
        Xte = np.hstack([b.micro[te], b.static_pd[te]])
        m = GBTBaseline().fit(Xtr, y[tr].astype(int))
        base = score(y[te].astype(int), m.predict_proba(Xte)).pr_auc
        for j in range(len(names)):
            Xp = Xte.copy()
            Xp[:, nmic + j] = rng.permutation(Xp[:, nmic + j])
            drops[j] += base - score(y[te].astype(int), m.predict_proba(Xp)).pr_auc
        nf += 1
    drops /= max(nf, 1)
    for j in np.argsort(-drops):
        print(f"   {names[j]:24} {drops[j]:+.4f}", flush=True)


def directional(coin, b, ts_grid, r_H, args, info):
    print(f"\n== {coin} DIRECTIONAL ASYMMETRY (up- vs down-tail onsets) ==", flush=True)
    Hs, delta = info["Hs"], info["embargo_us"] // info["step"]
    gi = np.clip(
        np.searchsorted(ts_grid, b.decision_ts, side="right") - 1, 0, len(r_H) - 1
    )
    sign = np.zeros(b.decision_ts.size)
    for k, i in enumerate(gi):
        seg = r_H[i + delta : i + delta + Hs]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            sign[k] = np.sign(seg[np.argmax(np.abs(seg))])
    y = np.asarray(b.y, int)
    y_up = ((y == 1) & (sign > 0)).astype(float)
    y_dn = ((y == 1) & (sign < 0)).astype(float)
    print(
        f"   positives: total={int(y.sum())} up={int(y_up.sum())} "
        f"down={int(y_dn.sum())}",
        flush=True,
    )
    for nm, yy in [("up-tail", y_up), ("down-tail", y_dn)]:
        r = _ev(b, info, b.micro, b.static_pd, args, y=yy)
        print(
            f"   {nm:9} base->+static: lift={r.mean_lift:+.4f} p={r.p_two_sided:.4g} "
            f"folds={len(r.folds)}",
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
    ap.add_argument("--train-days", type=int, default=14)
    ap.add_argument("--test-days", type=int, default=5)
    ap.add_argument("--step-days", type=int, default=5)
    ap.add_argument("--i-am-exploratory", action="store_true")
    args = ap.parse_args()
    if not args.i_am_exploratory:
        print("REFUSING: pass --i-am-exploratory.")
        return 2
    for c in [x.strip() for x in args.coins.split(",")]:
        b, mid, ts_grid, r_H, _, info = assemble(c, args)
        print(
            f"[{c}] dp={b.decision_ts.size:,} pos={np.mean(b.y):.3%} "
            f"static_cols={len(b.static_pd_names)}",
            flush=True,
        )
        garch_baseline(c, b, mid, ts_grid, args, info)
        feature_importance(c, b, args)
        directional(c, b, ts_grid, r_H, args, info)
    print("\n=== FOLLOWUP2 DONE ===", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
