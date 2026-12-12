"""Rich-baseline robustness check for Paper 2 (exploratory, post hoc).

The registered baseline is the 9 pre-specified microstructure features
(registered plan §8), which keep only two trailing OFI sums and so discard the
temporal structure of OFI. Static-PD topology, by construction, describes the
shape of the OFI trajectory. The question is therefore whether topology adds
because it is genuinely new information, or only because it brings in OFI
dynamics that a richer baseline would already capture. The time-shift control
does not answer this (it is a uniqueness question, not a leakage question).

This builds a rich baseline, micro(9) plus an OFI-dynamics block (~20 features,
all ex-ante and backward-only, built with the same discipline as the micro
block), and re-runs the incremental static-PD test against it:

  registered:  micro            vs micro + static-PD
  rich check:  micro + ofidyn   vs micro + ofidyn + static-PD

Outcome A (the lift survives over the rich baseline): topology captures shape
that ordinary OFI scalars do not, and the positive result strengthens.
Outcome B (the lift shrinks): topology is an efficient encoding of OFI
dynamics, and the positive result is reframed as a weaker one.

Static features only (no Dionysus); not registered.

    python scripts/paper2_rich_baseline.py --coins BTC,ETH,SOL --start ... \
        --i-am-exploratory
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from scipy.stats import t as _t

from tda_reversals.data.aegis_loader import AegisLoader
from tda_reversals.models.walk_forward import WalkForwardSplitter
from tda_reversals.paper2.baselines import GBTBaseline, score
from tda_reversals.paper2.delay_embedding import (
    WindowPDConfig,
    select_lag_ami,
)
from tda_reversals.paper2.features import assemble_features
from tda_reversals.paper2.micro_features import MicroConfig
from tda_reversals.paper2.ofi import compute_multilevel_ofi, ofi_on_grid
from tda_reversals.paper2.purged_cv import (
    PurgedWalkForward,
    assert_no_leakage,
)
from tda_reversals.paper2.tail_label import (
    TailLabelConfig,
    build_uniform_mid_grid,
    forward_log_return,
    tail_threshold,
)

US = 1_000_000
AEGIS = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)
LAGS = (1, 2, 4, 8, 16, 32)
HORIZONS = (5, 10, 20, 40, 80)
VOL_WINS = (20, 60)


def ofi_dynamics_features(ofi_best, ofi_total, dts_idx, W):
    """Backward-only OFI-dynamics block at each decision grid-index (trailing W steps).

    ofi_best/ofi_total: OFI on the uniform grid. dts_idx: grid indices of decision
    points. Returns (n_decisions, K) float32; uses only data at or before each index.
    """
    x = np.nan_to_num(np.asarray(ofi_best, np.float64))
    xt = np.nan_to_num(np.asarray(ofi_total, np.float64))
    csum = np.concatenate([[0.0], np.cumsum(x)])  # prefix sums for window sums
    names = []
    for k in LAGS:  # multi-lag OFI
        names.append(f"ofi_lag{k}")
    for h in HORIZONS:
        names.append(f"ofi_sum{h}")
    for w in VOL_WINS:
        names.append(f"ofi_rv{w}")
    names += [
        "ofi_ac1",
        "ofi_ac5",
        "ofi_ar1",
        "run_len",
        "run_vol",
        "ofitot_rv60",
        "ofitot_sum40",
        "sign_persist",
    ]

    out = np.zeros((dts_idx.size, len(names)), np.float64)
    for r, i in enumerate(dts_idx):
        lo = max(0, i - W + 1)
        win = x[lo : i + 1]
        c = []
        for k in LAGS:
            c.append(x[i - k] if i - k >= 0 else 0.0)
        for h in HORIZONS:
            j = max(0, i - h + 1)
            c.append(csum[i + 1] - csum[j])
        for w in VOL_WINS:
            seg = x[max(0, i - w + 1) : i + 1]
            c.append(seg.std() if seg.size > 1 else 0.0)
        # autocorrelations / AR(1) over the trailing window
        c.append(_autocorr(win, 1))
        c.append(_autocorr(win, 5))
        c.append(_ar1(win))
        # current same-sign run of OFI ending at i
        rl, rv = _run(x, i)
        c.append(rl)
        c.append(rv)
        # total-OFI dynamics
        segt = xt[max(0, i - 59) : i + 1]
        c.append(segt.std() if segt.size > 1 else 0.0)
        jt = max(0, i - 39)
        c.append(np.sum(xt[jt : i + 1]))
        # sign persistence = fraction of last-32 steps matching current sign
        s = np.sign(x[i]) if x[i] != 0 else 0.0
        seg32 = np.sign(x[max(0, i - 31) : i + 1])
        c.append(np.mean(seg32 == s) if s != 0 else 0.0)
        out[r] = c
    return out.astype(np.float32), names


def _autocorr(a, k):
    if a.size <= k + 1:
        return 0.0
    a0, a1 = a[:-k], a[k:]
    s0, s1 = a0.std(), a1.std()
    if s0 < 1e-12 or s1 < 1e-12:
        return 0.0
    return float(np.mean((a0 - a0.mean()) * (a1 - a1.mean())) / (s0 * s1))


def _ar1(a):
    if a.size < 3:
        return 0.0
    y, x = a[1:], a[:-1]
    v = x.var()
    if v < 1e-12:
        return 0.0
    return float(np.cov(x, y, bias=True)[0, 1] / v)


def _run(x, i):
    s = np.sign(x[i])
    if s == 0:
        return 0.0, 0.0
    rl, rv, j = 0, 0.0, i
    while j >= 0 and np.sign(x[j]) == s:
        rl += 1
        rv += abs(x[j])
        j -= 1
    return float(rl), float(rv)


def _yyyymmdd_to_us(s):
    import datetime as dt

    return int(
        dt.datetime(int(s[:4]), int(s[4:6]), int(s[6:8]), tzinfo=dt.UTC).timestamp()
        * US
    )


def _eval(ts, y, Xb, Xe, args, lookahead, H, step):
    sp = WalkForwardSplitter(
        train_days=args.train_days,
        val_days=0,
        test_days=args.test_days,
        step_days=args.step_days,
    )
    pwf = PurgedWalkForward(sp, label_lookahead_us=lookahead, embargo_us=H)
    span0, span1 = int(ts[0]), int(ts[-1]) + step
    lifts = []
    for pf in pwf.folds(ts, span0, span1):
        assert_no_leakage(ts, pf, pwf.label_lookahead_us, pwf.embargo_us)
        tr = pf.train_idx[np.isfinite(y[pf.train_idx])]
        te = pf.test_idx[np.isfinite(y[pf.test_idx])]
        if tr.size < 200 or te.size == 0:
            continue
        ytr, yte = y[tr].astype(int), y[te].astype(int)
        if yte.sum() < 5 or ytr.sum() == 0:
            continue
        pb = GBTBaseline().fit(Xb[tr], ytr).predict_proba(Xb[te])
        pa = (
            GBTBaseline()
            .fit(np.hstack([Xb[tr], Xe[tr]]), ytr)
            .predict_proba(np.hstack([Xb[te], Xe[te]]))
        )
        lifts.append(score(yte, pa).pr_auc - score(yte, pb).pr_auc)
    a = np.array(lifts)
    if a.size < 2:
        return dict(
            folds=a.size,
            mean=float(a.mean()) if a.size else float("nan"),
            se=float("nan"),
            p=float("nan"),
        )
    se = a.std(ddof=1) / np.sqrt(a.size)
    p = float(2 * _t.sf(abs(a.mean() / se), a.size - 1)) if se > 0 else float("nan")
    return dict(folds=a.size, mean=float(a.mean()), se=float(se), p=p)


def run_coin(coin, args):
    t0 = time.time()
    step = args.grid_sec * US
    H = args.horizon_sec * US
    loader = AegisLoader(root=AEGIS)
    files = loader.day_files(args.start, args.end)
    book = loader.load_book_snapshots(files, coin, dtype=np.float32)
    trades = loader.load_trades(files, coin)
    ts_grid, mid = build_uniform_mid_grid(book, book.ts[0], book.ts[-1], step)
    ofi_series = compute_multilevel_ofi(book, dtype=np.float32)
    ofi_best, ofi_total = ofi_on_grid(ofi_series, ts_grid)
    del ofi_series
    train_end_us = _yyyymmdd_to_us(args.train_end)
    train_mask = ts_grid < train_end_us
    lag = select_lag_ami(np.nan_to_num(ofi_best[train_mask]), max_lag=20)
    label_cfg = TailLabelConfig(
        grid_step_us=step, horizon_us=H, quantile=0.99, embargo_us=H, pred_window_us=H
    )
    r_H = forward_log_return(mid, H // step)
    theta = tail_threshold(r_H, train_mask, label_cfg.quantile)
    stride = args.stride if args.stride > 0 else (H // step)
    win_cfg = WindowPDConfig(
        embed_dim=args.embed_dim,
        embed_lag=lag,
        window_steps=args.window_steps,
        stride=stride,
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
    # map decision timestamps -> grid indices, compute the OFI-dynamics block there
    dts = np.asarray(b.decision_ts, np.int64)
    dts_idx = np.searchsorted(ts_grid, dts)
    dts_idx = np.clip(dts_idx, 0, ts_grid.size - 1)
    rich, _ = ofi_dynamics_features(ofi_best, ofi_total, dts_idx, args.window_steps)

    y = np.asarray(b.y, float)
    lookahead = H + H + H  # delta(=H) + W(=H) + H
    micro = b.micro
    rich_base = np.hstack([micro, rich])
    reg = _eval(dts, y, micro, b.static_pd, args, lookahead, H, step)
    richr = _eval(dts, y, rich_base, b.static_pd, args, lookahead, H, step)
    # shuffle control on the rich baseline: row-permute the static block
    # against the 30-feature baseline; a genuine lift must collapse, ruling out an
    # overfitting artifact at the higher feature count.
    rng = np.random.default_rng(0)
    perm = rng.permutation(b.static_pd.shape[0])
    rich_shuf = _eval(dts, y, rich_base, b.static_pd[perm], args, lookahead, H, step)
    print(
        f"\n== {coin} RICH-BASELINE ({time.time() - t0:.0f}s; micro={micro.shape[1]}f "
        f"+ ofidyn={rich.shape[1]}f = {rich_base.shape[1]}f) ==",
        flush=True,
    )
    print(
        "  registered (micro -> +static):       "
        f"lift={reg['mean']:+.4f} se={reg['se']:.4f} "
        f"p={reg['p']:.4g} folds={reg['folds']}",
        flush=True,
    )
    print(
        "  rich (micro+ofidyn -> +static):       "
        f"lift={richr['mean']:+.4f} se={richr['se']:.4f} "
        f"p={richr['p']:.4g} folds={richr['folds']}",
        flush=True,
    )
    print(
        f"  rich + SHUFFLE static (must collapse): lift={rich_shuf['mean']:+.4f} "
        f"p={rich_shuf['p']:.4g}",
        flush=True,
    )
    surv = (
        "SURVIVES (topology beyond OFI scalars)"
        if (np.isfinite(richr["p"]) and richr["p"] < 0.05 and richr["mean"] > 0)
        else "shrinks -> topology ~ OFI-dynamics encoding (reframe)"
    )
    print(
        f"  verdict: {surv}  [retained {richr['mean'] / reg['mean']:.0%} of "
        "registered lift]",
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
        print(
            "REFUSING: pass --i-am-exploratory (this is NOT the registered analysis)."
        )
        return 2
    for coin in [c.strip() for c in args.coins.split(",")]:
        run_coin(coin, args)
    print("\n=== RICH-BASELINE DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
