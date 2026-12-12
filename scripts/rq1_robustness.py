"""Dependence-robust inference, fills-only sensitivity and TOST for RQ1.

Reads the registered day caches (data/interim/rq1_hl/{coin}_{day}.parquet),
which carry the 70-feature baseline, the 7 PD features, `filled` and the
event-time label, and runs two checks (labelled #2 and #3 in the output)
without recomputation:

  #3  Dependence-robust dAUC: DeLong SEs assume independent observations, but
      orders on a 30 s grid with 60 s lifetimes have serially correlated
      labels. We report a moving-block bootstrap of dAUC (block = 1 minute of
      decisions) and a TOST equivalence test against +/-0.01, the appropriate
      test for an "informative null" claim.

  #2  Fills-only sensitivity: the registered sample is Albers' O (all posted
      orders, unfilled = 0). We re-run the incremental test on fills only, to
      separate post-fill reversal prediction from fill-probability prediction,
      and report the filled rate and the favorable rate among fills.

    PYTHONPATH=src python3 scripts/rq1_robustness.py --coin BTC --start 20260601 \
        --end 20260606
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tda_reversals.features.preprocessing import median_matrix as _mat

sys.path.insert(0, str(REPO / "scripts"))

from sklearn.metrics import roc_auc_score

from tda_reversals.analysis.statistical_tests import delong_test
from tda_reversals.features.preprocessing import PD_FEATURES, encode
from tda_reversals.models.logreg import L1LogReg

CACHE = REPO / "data" / "interim" / "rq1_hl"


def auc_delta(y, pc, pb):
    return roc_auc_score(y, pc) - roc_auc_score(y, pb)


def block_bootstrap_dauc(y, pc, pb, ts, block_us, n_boot=4000, seed=0):
    """Bootstrap dAUC with moving blocks over time-ordered decisions.

    Blocks of ``block_us`` preserve the serial dependence. Returns
    ``(obs, lo, hi, p_tost)``.
    """
    order = np.argsort(ts)
    y, pc, pb, ts = y[order], pc[order], pb[order], ts[order]
    obs = auc_delta(y, pc, pb)
    # block id per decision
    blk = ((ts - ts[0]) // block_us).astype(int)
    ublk = np.unique(blk)
    idx_by_blk = [np.where(blk == b)[0] for b in ublk]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    nb = len(ublk)
    for i in range(n_boot):
        pick = rng.integers(0, nb, size=nb)
        sel = np.concatenate([idx_by_blk[p] for p in pick])
        yy = y[sel]
        if yy.min() == yy.max():
            boots[i] = 0.0
            continue
        boots[i] = auc_delta(yy, pc[sel], pb[sel])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    se = boots.std(ddof=1)
    # TOST vs +/-0.01: both one-sided; equivalence if 90% CI within (-0.01,+0.01)
    lo90, hi90 = np.percentile(boots, [5, 95])
    equiv = (lo90 > -0.01) and (hi90 < 0.01)
    return obs, float(lo), float(hi), float(se), bool(equiv), (float(lo90), float(hi90))


def load_coin(coin, tags):
    frames = [
        pl.read_parquet(CACHE / f"{coin}_{t}.parquet").with_columns(
            pl.lit(t).alias("day_tag")
        )
        for t in tags
        if (CACHE / f"{coin}_{t}.parquet").exists()
    ]
    return pl.concat(frames, how="vertical")


def run(coin, tags, n_train):
    data = load_coin(coin, tags)
    data, feature_cols = encode(data)
    lab = data.filter(pl.col("label_eventtime").is_not_null())
    train = lab.filter(pl.col("day_tag").is_in(tags[:n_train]))
    test = lab.filter(pl.col("day_tag").is_in(tags[n_train:]))
    base_cols = [c for c in feature_cols if c not in PD_FEATURES]
    pd_cols = [c for c in feature_cols if c in PD_FEATURES]
    yT = train["label_eventtime"].to_numpy().astype(int)
    yE = test["label_eventtime"].to_numpy().astype(int)
    tsE = test["timestamp"].to_numpy().astype(np.int64)

    mb = L1LogReg(C=0.1).fit(_mat(train, base_cols), yT)
    mc = L1LogReg(C=0.1).fit(_mat(train, base_cols + pd_cols), yT)
    pb = mb.predict_proba(_mat(test, base_cols))
    pc = mc.predict_proba(_mat(test, base_cols + pd_cols))
    _, _, _, p_delong = delong_test(yE, pc, pb)
    d = auc_delta(yE, pc, pb)
    print(
        f"\n== {coin}: n_test={len(yE):,}  reversal-rate(O)={yE.mean():.3%}", flush=True
    )
    filled = test["filled"].to_numpy().astype(bool)
    print(
        f"   filled rate={filled.mean():.1%}  "
        f"among-fills favorable rate={yE[filled].mean():.3%} "
        f"(vs Albers among-fills ~17%)",
        flush=True,
    )
    print(f"   [registered] dAUC={d:+.4f}  DeLong p={p_delong:.3f}", flush=True)

    obs, lo, hi, se, equiv, ci90 = block_bootstrap_dauc(
        yE.astype(float), pc, pb, tsE, block_us=60_000_000
    )
    print(
        f"   [#3 block-boot, 1-min blocks] dAUC={obs:+.4f}  "
        f"95% CI=[{lo:+.4f},{hi:+.4f}]  "
        f"SE={se:.4f}  (DeLong SE understates if narrower)",
        flush=True,
    )
    print(
        f"   [#3 TOST vs +/-0.01] 90% CI=[{ci90[0]:+.4f},{ci90[1]:+.4f}]  "
        f"equivalent to zero within +/-0.01: {equiv}",
        flush=True,
    )

    # #2 fills-only
    fE = test.filter(pl.col("filled"))
    yF = fE["label_eventtime"].to_numpy().astype(int)
    pbF = mb.predict_proba(_mat(fE, base_cols))
    pcF = mc.predict_proba(_mat(fE, base_cols + pd_cols))
    if yF.min() != yF.max():
        _, _, _, pF = delong_test(yF, pcF, pbF)
        print(
            f"   [#2 fills-only] n={len(yF):,} rate={yF.mean():.3%}  "
            f"base AUC={roc_auc_score(yF, pbF):.4f}  "
            f"aug AUC={roc_auc_score(yF, pcF):.4f}  "
            f"dAUC={auc_delta(yF, pcF, pbF):+.4f}  DeLong p={pF:.3f}",
            flush=True,
        )
    print(
        f"   [ref: O base AUC={roc_auc_score(yE, pb):.4f}  fills-only base AUC="
        f"{roc_auc_score(yF, pbF):.4f}  --> reversal-relevant headroom]",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", default="BTC,ETH,SOL")
    ap.add_argument("--start", default="20260601")
    ap.add_argument("--end", default="20260606")
    args = ap.parse_args()
    tags = sorted(
        {
            p.name.split("_")[1].split(".")[0]
            for p in CACHE.glob("BTC_*.parquet")
            if args.start <= p.name.split("_")[1].split(".")[0] <= args.end
        }
    )
    n_train = max(1, round(len(tags) * 0.6))
    print(f"days={tags} train={tags[:n_train]} test={tags[n_train:]}", flush=True)
    for c in [x.strip().upper() for x in args.coins.split(",")]:
        run(c, tags, n_train)
    print("\nRQ1_ROBUSTNESS DONE", flush=True)


if __name__ == "__main__":
    main()
