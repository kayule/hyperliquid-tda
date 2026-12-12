"""Exploratory robustness checks and hyperparameter sweep for Paper 2.

Self-contained: imports the registered pipeline modules but modifies none of
them, so it is safe to run alongside or after the registered runner. Everything
here is exploratory (not part of the OSF-registered analysis).

Modes:
  --mode robust : re-run the static-PD incremental test with a configurable
      embargo (--embargo-mult, e.g. 2 for delta=2H) and optionally dump the
      out-of-fold scores to compute the captured-information lower bound (the
      information ceiling on real scores). Static features only (no zigzag),
      so ~4x faster.

  --mode sweep  : zigzag hyperparameter sweep with selection and evaluation
      kept apart. For each (frame_len, window_steps, embed_dim) config, assemble
      zigzag over the full span, select the config that maximises the registered
      primary contrast (base+static -> +zigzag) on the registered window's folds
      only, then report that selected config once on the held-out tail
      (--holdout-start..end, i.e. days never in the registered window). This
      tests whether the dynamic null is an artefact of the registered
      parameterisation. A positive held-out result is hypothesis-generating
      only: it motivates a fresh pre-registration, never a confirmatory claim
      on this data.

Reuses the registered freeze (lag via AMI, eps via the train quantile, theta).

    python scripts/paper2_robust.py --mode robust --coin BTC --start ... \
        --i-am-exploratory
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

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
    forward_log_return,
    tail_threshold,
)
from tda_reversals.paper2.zigzag import (
    ZigzagConfig,
    estimate_epsilon,
    has_dionysus,
)

sys.path.insert(0, str(REPO / "scripts"))
from paper2_info_ceiling import captured_mi, youden_ceiling_from_mi

US = 1_000_000
AEGIS = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)


def _yyyymmdd_to_us(s: str) -> int:
    import datetime as dt

    d = dt.datetime(int(s[:4]), int(s[4:6]), int(s[6:8]), tzinfo=dt.UTC)
    return int(d.timestamp() * US)


def load_coin(args):
    """Load book and trades once (the expensive step; reused across analyses)."""
    loader = AegisLoader(root=AEGIS)
    files = loader.day_files(args.start, args.end)
    book = loader.load_book_snapshots(files, args.coin, dtype=np.float32)
    trades = loader.load_trades(files, args.coin)
    return book, trades


def freeze_and_assemble(
    args,
    with_zigzag: bool,
    *,
    frame_len=None,
    window_steps=None,
    embed_dim=None,
    grid_sec=None,
    embargo_mult=None,
    eps_quantile=0.3,
    book=None,
    trades=None,
):
    """Freeze the hyperparameters on train and assemble the features.

    Loads the data if ``book``/``trades`` are not supplied, so the driver can load
    a coin once and reuse it across grids, embargoes and configs. Returns
    ``(bundle, info)``.
    """
    gs = grid_sec if grid_sec is not None else args.grid_sec
    em = embargo_mult if embargo_mult is not None else args.embargo_mult
    step = gs * US
    H = args.horizon_sec * US
    fl = frame_len if frame_len is not None else args.frame_len
    ws = window_steps if window_steps is not None else args.window_steps
    ed = embed_dim if embed_dim is not None else args.embed_dim

    if book is None:
        book, trades = load_coin(args)
    ts_grid, mid = _grid(book, step)
    ofi_series = compute_multilevel_ofi(book, dtype=np.float32)
    ofi_best, _ = ofi_on_grid(ofi_series, ts_grid)
    del ofi_series

    train_end_us = _yyyymmdd_to_us(args.train_end)
    train_mask = ts_grid < train_end_us
    lag = select_lag_ami(np.nan_to_num(ofi_best[train_mask]), max_lag=20)
    emb = em * H
    label_cfg = TailLabelConfig(
        grid_step_us=step,
        horizon_us=H,
        quantile=0.99,
        embargo_us=int(emb),
        pred_window_us=H,
    )
    r_H = forward_log_return(mid, H // step)
    theta = tail_threshold(r_H, train_mask, label_cfg.quantile)
    stride = args.stride if args.stride > 0 else (H // step)
    win_cfg = WindowPDConfig(
        embed_dim=ed,
        embed_lag=lag,
        window_steps=ws,
        stride=stride,
        homology_dims=(0, 1),
    )
    zz_cfg = None
    if with_zigzag:
        W = ws
        tr_idx = np.flatnonzero(train_mask)
        tr_idx = tr_idx[tr_idx >= W]
        sample = [
            ofi_best[i - W : i] for i in tr_idx[:: max(1, len(tr_idx) // 300)][:300]
        ]
        sample = [np.nan_to_num(s) for s in sample if np.isfinite(s).mean() > 0.8]
        zz_cfg = ZigzagConfig(
            embed_dim=ed,
            embed_lag=lag,
            window_steps=ws,
            frame_len=fl,
            epsilon=estimate_epsilon(
                sample, ZigzagConfig(embed_dim=ed, embed_lag=lag), eps_quantile
            ),
            stride=stride,
            homology_dims=(0, 1),
        )
    b = assemble_features(
        book,
        trades,
        label_cfg=label_cfg,
        micro_cfg=MicroConfig(window_us=H),
        win_cfg=win_cfg,
        zz_cfg=zz_cfg,
        theta=theta,
        with_zigzag=with_zigzag,
        ofi_dtype=np.float32,
    )
    info = dict(
        lag=lag,
        theta=theta,
        stride=stride,
        embargo_us=int(emb),
        eps=(zz_cfg.epsilon if zz_cfg else None),
        eps_quantile=eps_quantile,
        frame_len=fl,
        window_steps=ws,
        embed_dim=ed,
        H=H,
        step=step,
    )
    return b, info


def _grid(book, step):
    from tda_reversals.paper2.tail_label import build_uniform_mid_grid

    return build_uniform_mid_grid(book, book.ts[0], book.ts[-1], step)


def eval_static(b, info, args, dump_scores: bool):
    """Run the walk-forward base vs base+static comparison.

    Captures the per-fold lift and, optionally, the pooled out-of-fold scores for
    the captured-information bound.
    """
    H, step = info["H"], info["step"]
    lookahead = info["embargo_us"] + H + H  # delta + W(=H) + H
    sp = WalkForwardSplitter(
        train_days=args.train_days,
        val_days=0,
        test_days=args.test_days,
        step_days=args.step_days,
    )
    pwf = PurgedWalkForward(sp, label_lookahead_us=lookahead, embargo_us=H)
    span0, span1 = int(b.decision_ts[0]), int(b.decision_ts[-1]) + step
    Xb, Xe, y, ts = (
        b.micro,
        b.static_pd,
        np.asarray(b.y, float),
        np.asarray(b.decision_ts, np.int64),
    )
    lifts, Y, PB, PA = [], [], [], []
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
        Y.append(yte)
        PB.append(pb)
        PA.append(pa)
    lifts = np.array(lifts)
    m = lifts.mean()
    se = lifts.std(ddof=1) / np.sqrt(lifts.size)
    from scipy.stats import t as _t

    p = float(2 * _t.sf(abs(m / se), lifts.size - 1))
    out = dict(
        folds=int(lifts.size),
        mean_lift=float(m),
        se=float(se),
        t=float(m / se),
        p=p,
        lifts=[float(x) for x in lifts],
    )
    if dump_scores:
        Y = np.concatenate(Y)
        PB = np.concatenate(PB)
        PA = np.concatenate(PA)
        c = captured_mi(Y, PB, PA)
        c["youden_ceiling_micro"] = youden_ceiling_from_mi(c["I_base_lb"], c["pi"])
        c["youden_ceiling_aug"] = youden_ceiling_from_mi(c["I_aug_lb"], c["pi"])
        out["info_ceiling"] = {k: float(v) for k, v in c.items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["robust", "sweep"], default="robust")
    ap.add_argument("--coin", default="BTC")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--train-end", required=True)
    ap.add_argument("--grid-sec", type=int, default=1)
    ap.add_argument("--horizon-sec", type=int, default=30)
    ap.add_argument("--window-steps", type=int, default=60)
    ap.add_argument("--frame-len", type=int, default=10)
    ap.add_argument("--embed-dim", type=int, default=3)
    ap.add_argument("--stride", type=int, default=60)
    ap.add_argument("--train-days", type=int, default=14)
    ap.add_argument("--test-days", type=int, default=5)
    ap.add_argument("--step-days", type=int, default=5)
    ap.add_argument("--embargo-mult", type=float, default=1.0)
    ap.add_argument("--dump-scores", action="store_true")
    ap.add_argument("--holdout-start", default="20260613")
    ap.add_argument("--sweep-frame", default="5,10,20")
    ap.add_argument("--sweep-window", default="30,60,120")
    ap.add_argument(
        "--i-am-exploratory",
        action="store_true",
        help="acknowledge this is EXPLORATORY, not the registered analysis",
    )
    args = ap.parse_args()
    if not args.i_am_exploratory:
        print(
            "REFUSING: pass --i-am-exploratory (these analyses are NOT the OSF-"
            "registered test; results are exploratory / hypothesis-generating)."
        )
        return 2
    if not has_dionysus() and args.mode == "sweep":
        print("sweep needs dionysus (WSL).")
        return 3

    if args.mode == "robust":
        b, info = freeze_and_assemble(args, with_zigzag=False)
        print(
            f"[robust] {args.coin} embargo_mult={args.embargo_mult} "
            f"lag={info['lag']} theta={info['theta']:.2e} dp={b.decision_ts.size:,} "
            f"pos_rate={np.nanmean(b.y):.3%}"
        )
        res = eval_static(b, info, args, dump_scores=args.dump_scores)
        print(
            f"[robust] base+static-PD: folds={res['folds']} "
            f"mean_lift={res['mean_lift']:+.4f} "
            f"se={res['se']:.4f} t={res['t']:+.2f} p={res['p']:.4g}"
        )
        if "info_ceiling" in res:
            ic = res["info_ceiling"]
            print(
                f"[info-ceiling] H(Y)={ic['H_Y']:.4f} nats  "
                f"I(micro)>={ic['I_base_lb']:.4f} "
                f"I(micro+static)>={ic['I_aug_lb']:.4f}  "
                f"dI(static)~{ic['dI_incr']:.4f} "
                f"({ic['frac_of_HY']:.1%} of H(Y))  "
                f"Youden_ceiling(aug)<={ic['youden_ceiling_aug']:.3f}"
            )
        print("RESULT_JSON " + json.dumps(res))
        return 0

    # sweep mode
    frames = [int(x) for x in args.sweep_frame.split(",")]
    windows = [int(x) for x in args.sweep_window.split(",")]
    holdout_us = _yyyymmdd_to_us(args.holdout_start)
    results = []
    for fl in frames:
        for ws in windows:
            b, info = freeze_and_assemble(
                args, with_zigzag=True, frame_len=fl, window_steps=ws
            )
            r = _sweep_eval(b, info, args, holdout_us)
            r.update(frame_len=fl, window_steps=ws, eps=info["eps"], lag=info["lag"])
            results.append(r)
            print(
                f"[sweep] frame={fl} window={ws} eps={info['eps']:.2f}  "
                f"REG-window zz-over-static lift={r['reg_lift']:+.4f} "
                f"(p={r['reg_p']:.3g})  "
                f"HELD-OUT lift={r['hold_lift']:+.4f} (p={r['hold_p']:.3g}, "
                f"folds={r['hold_folds']})"
            )
    best = max(results, key=lambda r: r["reg_lift"])
    print(
        f"\n[sweep] BEST on registered window: frame={best['frame_len']} "
        f"window={best['window_steps']} reg_lift={best['reg_lift']:+.4f}"
    )
    verdict = (
        "EXPLORATORY SIGNAL (motivates fresh pre-reg)"
        if best["hold_p"] < 0.05 and best["hold_lift"] > 0
        else "dynamic null holds under tuning"
    )
    print(
        f"[sweep] that config HELD-OUT: lift={best['hold_lift']:+.4f} "
        f"p={best['hold_p']:.3g} -> {verdict}"
    )
    print("SWEEP_JSON " + json.dumps(results))
    return 0


def _sweep_eval(b, info, args, holdout_us):
    """Score the registered primary contrast (base+static -> +zigzag).

    Folds are split into registered-window folds (selection) and held-out folds
    (the final test, on days never seen).
    """
    H, step = info["H"], info["step"]
    lookahead = info["embargo_us"] + H + H
    sp = WalkForwardSplitter(
        train_days=args.train_days,
        val_days=0,
        test_days=args.test_days,
        step_days=args.step_days,
    )
    pwf = PurgedWalkForward(sp, label_lookahead_us=lookahead, embargo_us=H)
    span0, span1 = int(b.decision_ts[0]), int(b.decision_ts[-1]) + step
    Xb = np.hstack([b.micro, b.static_pd])
    Xe = b.zigzag
    y, ts = np.asarray(b.y, float), np.asarray(b.decision_ts, np.int64)
    reg, hold = [], []
    for pf in pwf.folds(ts, span0, span1):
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
        lift = score(yte, pa).pr_auc - score(yte, pb).pr_auc
        (hold if ts[te].min() >= holdout_us else reg).append(lift)
    return dict(
        reg_lift=float(np.mean(reg)) if reg else float("nan"),
        reg_p=_p(reg),
        reg_folds=len(reg),
        hold_lift=float(np.mean(hold)) if hold else float("nan"),
        hold_p=_p(hold),
        hold_folds=len(hold),
    )


def _p(x):
    x = np.asarray(x, float)
    if x.size < 2:
        return float("nan")
    from scipy.stats import t as _t

    se = x.std(ddof=1) / np.sqrt(x.size)
    if se == 0:
        return float("nan")
    return float(2 * _t.sf(abs(x.mean() / se), x.size - 1))


if __name__ == "__main__":
    raise SystemExit(main())
