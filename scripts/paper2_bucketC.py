"""Supplementary Paper 2 analyses, loading each coin once (needs ~32 GB of RAM).

Per coin: assemble the registered micro and static-PD matrices and the trailing
raw-OFI window once, build the registered purged walk-forward folds, then run:

 (1) Economic significance: pooled out-of-fold scores for the base and
     base+static HGBT models. Reports the absolute baseline PR-AUC and, at the
     top-{1,5,10}% predicted-probability operating points, precision and recall
     (base vs augmented) and the implied lift in the hit rate of flagged events.
     The target is |move| onset (direction-agnostic), so this is a
     volatility-timing signal, not directional alpha; the economic reading is
     framed accordingly, with the 30 s / 60 s turnover noted.

 (2) Estimator sensitivity: the same base->+static incremental PR-AUC under HGBT
     (registered), L2 logistic regression (standardized) and LightGBM, to show
     whether the lift is estimator-specific.

 (3) Sequence model: walk-forward test PR-AUC of micro (HGBT), micro+static
     (HGBT), a flattened raw-OFI-window HGBT and an LSTM over the raw-OFI
     window, to ask whether a sequence model over raw OFI absorbs the
     static-topology lift.

    PYTHONPATH=src python3 scripts/paper2_bucketC.py --coins BTC,ETH,SOL \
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


def assemble(coin, args):
    t0 = time.time()
    print(f"\n######## {coin} loading once ########", flush=True)
    args.coin = coin
    book, trades = load_coin(args)
    print(
        f"[{coin}] loaded {(time.time() - t0) / 60:.1f} min ({len(book):,} snaps)",
        flush=True,
    )
    step, H, W = args.grid_sec * US, args.horizon_sec * US, args.window_steps
    ts_grid, mid = build_uniform_mid_grid(book, book.ts[0], book.ts[-1], step)
    ofi_best, _ = ofi_on_grid(compute_multilevel_ofi(book, dtype=np.float32), ts_grid)
    train_mask = ts_grid < _yyyymmdd_to_us(args.train_end)
    lag = int(select_lag_ami(np.nan_to_num(ofi_best[train_mask]), max_lag=20))
    label_cfg = TailLabelConfig(
        grid_step_us=step, horizon_us=H, quantile=0.99, embargo_us=H, pred_window_us=H
    )
    theta = float(tail_threshold(forward_log_return(mid, H // step), train_mask, 0.99))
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
    ofi_filled = np.nan_to_num(ofi_best).astype(np.float32)
    gi = np.searchsorted(ts_grid, b.decision_ts, side="right") - 1
    win = np.zeros((b.decision_ts.size, W), np.float32)
    for r, i in enumerate(gi):
        if i >= W - 1:
            win[r] = ofi_filled[i - W + 1 : i + 1]
    return b, win, dict(H=H, step=step)


def folds(b, info, args):
    sp = WalkForwardSplitter(
        train_days=args.train_days,
        val_days=0,
        test_days=args.test_days,
        step_days=args.step_days,
    )
    # registered purge reach delta + W + H = 3H (delta=H, W=H); CV embargo = H
    pwf = PurgedWalkForward(sp, label_lookahead_us=3 * info["H"], embargo_us=info["H"])
    y, ts = np.asarray(b.y, float), np.asarray(b.decision_ts, np.int64)
    s0, s1 = int(ts[0]), int(ts[-1]) + info["step"]
    out = []
    for pf in pwf.folds(ts, s0, s1):
        assert_no_leakage(ts, pf, pwf.label_lookahead_us, pwf.embargo_us)
        tr = pf.train_idx[np.isfinite(y[pf.train_idx])]
        te = pf.test_idx[np.isfinite(y[pf.test_idx])]
        if tr.size < 200 or te.size == 0:
            continue
        if y[te].sum() < 5 or y[tr].sum() == 0:
            continue
        out.append((tr, te))
    return out


def _oof(fl, Xb, Xe, y, factory):
    """Pooled out-of-fold (y, p_base, p_aug)."""
    Y, PB, PA = [], [], []
    for tr, te in fl:
        ytr, yte = y[tr].astype(int), y[te].astype(int)
        pb = factory().fit(Xb[tr], ytr).predict_proba(Xb[te])
        pa = (
            factory()
            .fit(np.hstack([Xb[tr], Xe[tr]]), ytr)
            .predict_proba(np.hstack([Xb[te], Xe[te]]))
        )
        Y.append(yte)
        PB.append(pb)
        PA.append(pa)
    return np.concatenate(Y), np.concatenate(PB), np.concatenate(PA)


def operating_points(y, p, fracs=(0.01, 0.05, 0.10)):
    n = len(y)
    pos = y.sum()
    order = np.argsort(-p)
    out = {}
    for f in fracs:
        k = max(1, int(n * f))
        flagged = order[:k]
        tp = y[flagged].sum()
        out[f] = (tp / k, tp / pos)  # precision, recall
    return out


def econ_significance(coin, fl, b):
    y = np.asarray(b.y, int)
    Y, PB, PA = _oof(fl, b.micro, b.static_pd, y, GBTBaseline)
    base_pr, aug_pr = score(Y, PB).pr_auc, score(Y, PA).pr_auc
    pi = Y.mean()
    print(
        f"\n== {coin} ECON-SIG ==  pooled OOF n={Y.size:,} pos={pi:.3%} "
        f"baseline PR-AUC={base_pr:.4f} (random={pi:.4f})  aug PR-AUC={aug_pr:.4f} "
        f"lift={aug_pr - base_pr:+.4f} "
        f"({100 * (aug_pr - base_pr) / base_pr:+.0f}% rel)",
        flush=True,
    )
    ob, oa = operating_points(Y, PB), operating_points(Y, PA)
    for f in (0.01, 0.05, 0.10):
        pb, rb = ob[f]
        pa, ra = oa[f]
        print(
            f"   top-{int(f * 100):2d}%: precision base={pb:.3f}->aug={pa:.3f} "
            f"({100 * (pa - pb) / max(pb, 1e-9):+.0f}%)  "
            f"recall base={rb:.3f}->aug={ra:.3f}  (lift ~{pi:.3f}=random precision)",
            flush=True,
        )


def estimator_sensitivity(coin, fl, b):
    y = np.asarray(b.y, int)
    print(
        f"\n== {coin} ESTIMATOR SENSITIVITY (base -> +static incremental PR-AUC) ==",
        flush=True,
    )
    # HGBT (registered)
    Y, PB, PA = _oof(fl, b.micro, b.static_pd, y, GBTBaseline)
    print(
        f"   HGBT (registered): lift={score(Y, PA).pr_auc - score(Y, PB).pr_auc:+.4f}",
        flush=True,
    )
    # logistic
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    class LogiF:
        def fit(self, X, yy):
            self.m = make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)
            ).fit(np.nan_to_num(X), yy)
            return self

        def predict_proba(self, X):
            return self.m.predict_proba(np.nan_to_num(X))[:, 1]

    Y, PB, PA = _oof(fl, b.micro, b.static_pd, y, LogiF)
    print(
        f"   logistic (std, L2): lift={score(Y, PA).pr_auc - score(Y, PB).pr_auc:+.4f}",
        flush=True,
    )
    # lightgbm
    try:
        import lightgbm as lgb

        class LgbF:
            def fit(self, X, yy):
                self.m = lgb.LGBMClassifier(
                    n_estimators=300,
                    num_leaves=31,
                    learning_rate=0.05,
                    min_child_samples=100,
                    reg_lambda=1.0,
                    verbose=-1,
                ).fit(X, yy)
                return self

            def predict_proba(self, X):
                return self.m.predict_proba(X)[:, 1]

        Y, PB, PA = _oof(fl, b.micro, b.static_pd, y, LgbF)
        print(
            f"   lightgbm: lift={score(Y, PA).pr_auc - score(Y, PB).pr_auc:+.4f}",
            flush=True,
        )
    except Exception as e:
        print(f"   lightgbm: skipped ({e})", flush=True)


def sequence_model(coin, fl, b, win):
    y = np.asarray(b.y, int)
    print(f"\n== {coin} SEQUENCE MODEL (walk-forward test PR-AUC) ==", flush=True)

    def wf_prauc(Xfn):
        ps, ys = [], []
        for tr, te in fl:
            p = Xfn(tr, te)
            ps.append(p)
            ys.append(y[te])
        Y = np.concatenate(ys)
        P = np.concatenate(ps)
        return score(Y, P).pr_auc

    pr_micro = wf_prauc(
        lambda tr, te: GBTBaseline().fit(b.micro[tr], y[tr]).predict_proba(b.micro[te])
    )
    pr_aug = wf_prauc(
        lambda tr, te: (
            GBTBaseline()
            .fit(np.hstack([b.micro[tr], b.static_pd[tr]]), y[tr])
            .predict_proba(np.hstack([b.micro[te], b.static_pd[te]]))
        )
    )
    pr_ofihgbt = wf_prauc(
        lambda tr, te: GBTBaseline().fit(win[tr], y[tr]).predict_proba(win[te])
    )
    print(
        f"   micro-HGBT={pr_micro:.4f}  micro+static-HGBT={pr_aug:.4f}  "
        f"rawOFI-window-HGBT={pr_ofihgbt:.4f}",
        flush=True,
    )
    try:
        import torch
        import torch.nn as nn

        torch.manual_seed(0)
        dev = "cuda" if torch.cuda.is_available() else "cpu"

        class LSTM(nn.Module):
            def __init__(s, h=24):
                super().__init__()
                s.l = nn.LSTM(1, h, batch_first=True)
                s.f = nn.Linear(h, 1)

            def forward(s, x):
                o, _ = s.l(x.unsqueeze(-1))
                return s.f(o[:, -1]).squeeze(-1)

        def lstm_fold(tr, te):
            Xtr = torch.tensor(win[tr], device=dev)
            ytr = torch.tensor(y[tr], dtype=torch.float32, device=dev)
            Xte = torch.tensor(win[te], device=dev)
            sd = Xtr.std() + 1e-6
            Xtr = Xtr / sd
            Xte = Xte / sd
            m = LSTM().to(dev)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3)
            w = (ytr.numel() - ytr.sum()) / (ytr.sum() + 1e-6)
            lossf = nn.BCEWithLogitsLoss(pos_weight=w)
            idx = np.arange(len(tr))
            for _ in range(8):
                # the reported run shuffled with the global NumPy RNG
                np.random.shuffle(idx)  # noqa: NPY002
                for s0 in range(0, len(idx), 4096):
                    bi = idx[s0 : s0 + 4096]
                    opt.zero_grad()
                    loss = lossf(m(Xtr[bi]), ytr[bi])
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                return torch.sigmoid(m(Xte)).cpu().numpy()

        pr_lstm = wf_prauc(lstm_fold)
        print(
            f"   rawOFI-window-LSTM={pr_lstm:.4f}   "
            f"(micro+static-HGBT={pr_aug:.4f} for comparison)",
            flush=True,
        )
    except Exception as e:
        print(f"   LSTM: skipped ({e})", flush=True)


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
        print("REFUSING: pass --i-am-exploratory (these are NOT the registered test).")
        return 2
    for c in [x.strip() for x in args.coins.split(",")]:
        b, win, info = assemble(c, args)
        info["embargo_us"] = info["H"]
        fl = folds(b, info, args)
        print(
            f"[{c}] folds={len(fl)} dp={b.decision_ts.size:,} pos={np.mean(b.y):.3%}",
            flush=True,
        )
        econ_significance(c, fl, b)
        estimator_sensitivity(c, fl, b)
        sequence_model(c, fl, b, win)
    print("\n=== BUCKETC DONE ===", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
