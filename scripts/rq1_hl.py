"""RQ1 on Hyperliquid: test whether PD topology discriminates event-time reversals.

The directional test that the |move|-magnitude probe could not settle. For
each simulated maker fill on real HL 20-level depth:

  label   = event-time reversal (first post-fill mid change favorable),
            phi=1; the registered primary label (deviation D4).
  baseline = albers_l1 (53 BBO-subset features) + order-flow + session
             + log1p queue + imbalance + opposite queue (all ex-ante).
  PD       = PD_book H0(max,total,entropy)+H1(max) and PD_flow H0
             (max,total,entropy), computed at submission time, z-stats
             frozen on a train-day pre-scan.

RQ1 readouts:
  (1) discriminative: AUC(baseline) vs AUC(baseline+PD), DeLong test on
      the held-out test days - does PD add classification power?
  (2) per-PD-feature: permutation test + Cohen's d (reversal vs
      non-reversal), BH-FDR across the PD features.

Verdict: if PD adds no significant AUC and no PD feature survives BH-FDR,
the strong TDA-reversals thesis is null on the directional registered
label as well. If PD adds something, that motivates a follow-up on
order-level (L3) data.

Historical cache: data/interim/rq1_hl/ (use --cache-only for June 1-6).
Raw runs recompute every day with the current window's frozen statistics. Usage:
    python scripts/rq1_hl.py --coin BTC --start 20260601 --end 20260606
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tda_reversals.analysis.statistical_tests import (
    bh_fdr_correction,
    delong_test,
    permutation_test,
)
from tda_reversals.backtest.maker_fill_l2 import (
    L2FillConfig,
    apply_albers_label_eventtime,
    simulate_maker_fills,
)
from tda_reversals.data.aegis_loader import AegisLoader, missing_archive_files
from tda_reversals.features.albers_l1 import compute_albers_l1_features
from tda_reversals.features.order_flow import compute_order_flow_features
from tda_reversals.features.preprocessing import (
    PD_FEATURES,
    encode,
    train_test_matrices,
)
from tda_reversals.features.session import compute_session_features
from tda_reversals.models.logreg import L1LogReg
from tda_reversals.tda.constructions import (
    PDBookConstruction,
    PDFlowConstruction,
    _vr_persistence,
)
from tda_reversals.tda.vectorization import scalar_summaries

AEGIS_ROOT = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)
CACHE = REPO / "data" / "interim" / "rq1_hl"
US = 1_000_000
DAY_US = 86_400 * US
TICK = {"BTC": 1.0, "ETH": 0.1, "SOL": 0.001, "ORDI": 0.0001, "TIA": 0.00001}


def derive_bbo(snaps) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": pl.Series(snaps.ts, dtype=pl.Int64),
            "bid_price": snaps.bid_px[:, 0],
            "bid_amount": snaps.bid_sz[:, 0],
            "ask_price": snaps.ask_px[:, 0],
            "ask_amount": snaps.ask_sz[:, 0],
        }
    ).sort("timestamp")


def pd_feats_for_fills(
    fills: pl.DataFrame,
    snaps,
    trades: pl.DataFrame,
    book_z,
    flow_z,
) -> pl.DataFrame:
    """Compute PD_book + PD_flow H0 features per submission row."""
    book = PDBookConstruction(depth_levels=20)
    flow = PDFlowConstruction(n_trades=200, tau_seconds=2.0)
    ts = fills["timestamp"].to_numpy()
    n = len(ts)
    out = {k: np.zeros(n) for k in PD_FEATURES}
    for r in range(n):
        t = int(ts[r])
        i = snaps.index_at(t)
        if i < 0:
            continue
        mid = float((snaps.bid_px[i, 0] + snaps.ask_px[i, 0]) / 2.0)
        bpd = _vr_persistence(book.cloud(snaps.book_levels_df(i), mid), (0, 1), book_z)
        b0 = scalar_summaries(bpd, 0)
        b1 = scalar_summaries(bpd, 1)
        out["book_h0_max"][r] = b0["max_persistence"]
        out["book_h0_total"][r] = b0["total_persistence"]
        out["book_h0_entropy"][r] = b0["persistence_entropy"]
        out["book_h1_max"][r] = b1["max_persistence"]
        fpd = _vr_persistence(flow.cloud(trades, t, mid), (0, 1), flow_z)
        f0 = scalar_summaries(fpd, 0)
        out["flow_h0_max"][r] = f0["max_persistence"]
        out["flow_h0_total"][r] = f0["total_persistence"]
        out["flow_h0_entropy"][r] = f0["persistence_entropy"]
    return fills.with_columns([pl.Series(k, v) for k, v in out.items()])


def compute_zstats(snaps, trades, fills, n_sample=400):
    """Frozen z-stats for PD coords from a sample of fills' clouds."""
    ts = fills["timestamp"].to_numpy()
    if len(ts) == 0:
        z = (np.zeros(3), np.ones(3))
        return z, z
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ts), min(n_sample, len(ts)), replace=False)
    book = PDBookConstruction(depth_levels=20)
    flow = PDFlowConstruction()
    bc, fc = [], []
    for r in idx:
        t = int(ts[r])
        i = snaps.index_at(t)
        if i < 0:
            continue
        mid = float((snaps.bid_px[i, 0] + snaps.ask_px[i, 0]) / 2.0)
        cb = book.cloud(snaps.book_levels_df(i), mid)
        cf = flow.cloud(trades, t, mid)
        if cb.shape[0] >= 3:
            bc.append(cb)
        if cf.shape[0] >= 3:
            fc.append(cf)

    def stats(clouds):
        if not clouds:
            return (np.zeros(3), np.ones(3))
        pts = np.vstack(clouds)
        m, s = pts.mean(0), pts.std(0)
        s[s == 0] = 1.0
        return (m, s)

    return stats(bc), stats(fc)


def process_day(loader, coin, day_start, cfg, book_z, flow_z):
    """Compute one raw-data day without reusing or modifying historical caches.

    Return features, snapshots, trades and raw fills. On the first day the
    caller freezes normalization and adds PD features using those statistics.
    """
    tag = datetime.fromtimestamp(day_start / US, tz=UTC).strftime("%Y%m%d")
    files = loader.day_files(tag, tag)
    snaps = loader.load_book_snapshots(files, coin)
    trades = loader.load_trades(files, coin)
    if len(snaps) < 100 or len(trades) < 100:
        return pl.DataFrame(), snaps, trades, None
    bbo = derive_bbo(snaps)

    t0, t1 = int(day_start), int(day_start + DAY_US)
    fills_raw = simulate_maker_fills(bbo, trades, cfg, grid_start_us=t0, grid_end_us=t1)
    fills = apply_albers_label_eventtime(fills_raw)
    feats = compute_albers_l1_features(bbo, trades, fills)
    feats = compute_order_flow_features(trades, feats)
    feats = compute_session_features(feats)

    if book_z is None:
        # first day, no frozen stats yet — caller will compute, then we'll redo PD
        return feats, snaps, trades, fills_raw

    feats = pd_feats_for_fills(feats, snaps, trades, book_z, flow_z)
    return feats, snaps, trades, fills_raw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coin", choices=tuple(TICK.keys()), default="BTC")
    ap.add_argument("--start", default="20260601")
    ap.add_argument("--end", default="20260606")
    ap.add_argument(
        "--clf",
        choices=("logreg", "gbt"),
        default="logreg",
        help="classifier for the incremental test; logreg is the "
        "registered choice, gbt is the nonlinear robustness row",
    )
    ap.add_argument(
        "--output", type=Path, help="CSV destination; defaults to results/rq1/"
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help="liblinear seed (historical default: unset)",
    )
    ap.add_argument(
        "--imputation", choices=("historical", "train"), default="historical"
    )
    ap.add_argument(
        "--cache-only",
        action="store_true",
        help="Require every day cache; do not read raw data",
    )
    args = ap.parse_args()
    start = datetime.strptime(args.start, "%Y%m%d").replace(tzinfo=UTC)
    end = datetime.strptime(args.end, "%Y%m%d").replace(tzinfo=UTC)
    if end <= start:
        ap.error("--end must be after --start (at least two days)")

    loader = AegisLoader(root=AEGIS_ROOT)
    cfg = L2FillConfig(submission_grid_us=30 * US, tick_size=TICK[args.coin])

    tags = [
        (start + timedelta(days=i)).strftime("%Y%m%d")
        for i in range((end - start).days + 1)
    ]
    if args.cache_only:
        if (args.start, args.end) != ("20260601", "20260606"):
            ap.error("Historical --cache-only mode requires June 1-6, 2026")
        present = {
            tag for tag in tags if (CACHE / f"{args.coin}_{tag}.parquet").is_file()
        }
    else:
        raw_files = loader.day_files(args.start, args.end)
        present = {Path(f).name[3:11] for f in raw_files}
    missing = sorted(set(tags) - present)
    if missing:
        ap.error("Missing required day inputs: " + ", ".join(missing))
    if not args.cache_only:
        missing_parts = missing_archive_files(raw_files, tags)
        if missing_parts:
            ap.error("Missing required archive components: " + ", ".join(missing_parts))
    day_us = [
        int(datetime.strptime(t, "%Y%m%d").replace(tzinfo=UTC).timestamp()) * US
        for t in tags
    ]
    n_train_days = max(1, round(len(day_us) * 0.6))
    print(
        f"days={tags}  train_days={tags[:n_train_days]}  "
        f"test_days={tags[n_train_days:]}",
        flush=True,
    )

    frames = []
    book_z, flow_z = None, None
    for d, tag in zip(day_us, tags):
        if args.cache_only:
            feats = pl.read_parquet(CACHE / f"{args.coin}_{tag}.parquet")
        else:
            feats, snaps, trades, _ = process_day(
                loader, args.coin, d, cfg, book_z, flow_z
            )
            if not len(feats):
                ap.error(
                    f"Day {tag} has insufficient data; refusing an incomplete fold"
                )
            if book_z is None:
                book_z, flow_z = compute_zstats(snaps, trades, feats)
                feats = pd_feats_for_fills(feats, snaps, trades, book_z, flow_z)
        if not len(feats):
            ap.error(f"Day {tag} is empty; refusing an incomplete fold")
        feats = feats.with_columns(pl.lit(tag).alias("day_tag"))
        frames.append(feats)
        print(f"  day {tag}: rows so far {sum(len(f) for f in frames):,}", flush=True)
    data = pl.concat(frames, how="vertical")

    data, feature_cols = encode(data)
    labeled = data.filter(pl.col("label_eventtime").is_not_null())
    unlabeled_days = sorted(set(tags) - set(labeled["day_tag"].unique().to_list()))
    if unlabeled_days:
        ap.error("No usable labels for required days: " + ", ".join(unlabeled_days))
    train = labeled.filter(pl.col("day_tag").is_in(tags[:n_train_days]))
    test = labeled.filter(pl.col("day_tag").is_in(tags[n_train_days:]))
    print(
        f"labeled n: train={len(train):,} test={len(test):,}  "
        f"reversal rate train={train['label_eventtime'].mean():.3f} "
        f"test={test['label_eventtime'].mean():.3f}",
        flush=True,
    )

    base_cols = [c for c in feature_cols if c not in PD_FEATURES]
    pd_cols = [c for c in feature_cols if c in PD_FEATURES]

    yT = train["label_eventtime"].to_numpy().astype(np.int64)
    yE = test["label_eventtime"].to_numpy().astype(np.int64)

    from sklearn.metrics import roc_auc_score

    def make_clf():
        if args.clf == "gbt":
            from sklearn.ensemble import HistGradientBoostingClassifier

            class _G:
                def __init__(self):
                    self.m = HistGradientBoostingClassifier(
                        max_leaf_nodes=31,
                        min_samples_leaf=100,
                        learning_rate=0.05,
                        max_iter=300,
                        l2_regularization=1.0,
                        early_stopping=False,
                        random_state=42,
                    )

                def fit(self, X, y):
                    self.m.fit(np.nan_to_num(X), y)
                    return self

                def predict_proba(self, X):
                    return self.m.predict_proba(np.nan_to_num(X))[:, 1]

            return _G()
        return L1LogReg(C=0.1, random_state=args.seed)

    # baseline vs baseline+PD
    Xtr_b, Xte_b = train_test_matrices(train, test, base_cols, mode=args.imputation)
    Xtr_c, Xte_c = train_test_matrices(
        train, test, base_cols + pd_cols, mode=args.imputation
    )
    print(f"classifier: {args.clf}", flush=True)
    m_b = make_clf().fit(Xtr_b, yT)
    m_c = make_clf().fit(Xtr_c, yT)
    p_b = m_b.predict_proba(Xte_b)
    p_c = m_c.predict_proba(Xte_c)
    auc_b = roc_auc_score(yE, p_b)
    auc_c = roc_auc_score(yE, p_c)
    _, _, _, p_delong = delong_test(yE, p_c, p_b)  # note order: c vs b
    print("\n=== RQ1 (1) discriminative ===", flush=True)
    print(f"AUC baseline       = {auc_b:.4f}", flush=True)
    print(f"AUC baseline + PD  = {auc_c:.4f}", flush=True)
    print(f"DeLong delta(PD) = {auc_c - auc_b:+.4f}  p={p_delong:.4f}", flush=True)

    # per-PD-feature discrimination on test (reversal vs non-reversal)
    print("\n=== RQ1 (2) per-PD-feature (test fold) ===", flush=True)
    pvals, ds, names = [], [], []
    for c in pd_cols:
        v = test[c].to_numpy()
        a = v[yE == 1]
        b = v[yE == 0]
        if len(a) < 5 or len(b) < 5:
            continue
        _, pp = permutation_test(a, b, n_perms=5000, seed=1)
        pooled_sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) or 1e-9
        d = float((a.mean() - b.mean()) / pooled_sd)
        pvals.append(pp)
        ds.append(d)
        names.append(c)
        print(f"  {c:16s} cohen_d={d:+.3f}  perm_p={pp:.4f}", flush=True)
    rej = bh_fdr_correction(np.array(pvals), q=0.05)
    n_sig = int(rej.sum())
    print(f"BH-FDR q=0.05: {n_sig}/{len(pvals)} PD features significant", flush=True)

    # Registered RQ1 verdict is the DeLong test on held-out test AUC: does
    # adding PD features to the baseline yield a positive, significant AUC
    # lift? Univariate per-feature significance is supporting evidence
    # (reported), not a verdict trigger - a feature can shift between
    # classes yet be redundant with the baseline, which is the discriminative
    # test's job to catch.
    if p_delong < 0.05 and (auc_c - auc_b) > 0:
        verdict = "PD_adds_signal"
    elif p_delong < 0.05 and (auc_c - auc_b) < 0:
        verdict = "PD_hurts_signal"  # baseline beats baseline+PD significantly
    else:
        verdict = "PD_null_on_directional_label"
    note = (
        f"; supporting: {n_sig}/{len(pvals)} per-PD-feature(s) "
        "significant under BH-FDR q=0.05"
        if n_sig > 0
        else ""
    )
    print(f"\nVERDICT: {verdict}{note}", flush=True)

    import csv

    suffix = "" if args.clf == "logreg" else f"_{args.clf}"
    output = (
        args.output
        or REPO / "results" / "rq1" / f"rq1_hl_{args.coin.lower()}{suffix}.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "coin",
                "n_train",
                "n_test",
                "rev_rate_test",
                "auc_baseline",
                "auc_baseline_pd",
                "delong_delta",
                "delong_p",
                "n_pd_sig_bhfdr",
                "verdict",
            ]
        )
        w.writerow(
            [
                args.coin,
                len(train),
                len(test),
                float(yE.mean()),
                auc_b,
                auc_c,
                auc_c - auc_b,
                p_delong,
                n_sig,
                verdict,
            ]
        )
    print("RQ1_HL COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
