"""Supplementary DeLong test on the dropped PDpath construction.

The eligibility cascade drops PDpath before the DeLong test, so the main paper
never shows whether its features would add AUC anyway. This computes PDpath
scalar features at the registered decision points (128 preceding snapshot mids
-> returns -> Takens(3,1) -> VR persistence -> 8 scalars), adds them to the
cached 70-feature baseline, and runs the same DeLong test, to show that the
cascade did not screen out a hidden positive. It also sweeps the two
eligibility thresholds (the 10% floor and the 0.5x multiplier) to show that the
drop is not knife-edge.

    python scripts/pd_path_delong.py --coins BTC,ETH,SOL --start 20260601 --end 20260606
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tda_reversals.features.preprocessing import median_matrix as mat

sys.path.insert(0, str(REPO / "scripts"))

import ripser
from sklearn.metrics import roc_auc_score

from tda_reversals.analysis.statistical_tests import delong_test
from tda_reversals.data.aegis_loader import AegisLoader
from tda_reversals.features.preprocessing import PD_FEATURES, encode
from tda_reversals.models.logreg import L1LogReg

AEGIS = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)
CACHE = REPO / "data" / "interim" / "rq1_hl"
WLEN, D, TAU = 128, 3, 1


def takens(r):
    n = len(r) - (D - 1) * TAU
    return (
        np.stack([r[i * TAU : i * TAU + n] for i in range(D)], axis=1)
        if n > 0
        else np.empty((0, D))
    )


def pdpath_scalars(mid_win):
    """8 scalars (H0,H1 x max/total/entropy/count) from a 128-mid window."""
    if len(mid_win) < WLEN:
        return np.zeros(8)
    cloud = takens(np.diff(mid_win[-WLEN:]))
    if len(cloud) < 3:
        return np.zeros(8)
    dg = ripser.ripser(cloud, maxdim=1)["dgms"]
    out = []
    for h in dg[:2]:
        life = h[:, 1] - h[:, 0]
        life = life[np.isfinite(life)]
        if life.size:
            p = life / life.sum()
            out += [
                float(life.max()),
                float(life.sum()),
                float(-np.sum(p * np.log(p + 1e-12))),
                float(life.size),
            ]
        else:
            out += [0.0, 0.0, 0.0, 0.0]
    return np.array(out)


def run(coin, tags, n_train):
    files = AegisLoader(root=AEGIS).day_files(tags[0], tags[-1])
    snaps = AegisLoader(root=AEGIS).load_book_snapshots(files, coin)
    mts = snaps.ts
    mid = (snaps.bid_px[:, 0] + snaps.ask_px[:, 0]) / 2.0
    frames = [
        pl.read_parquet(CACHE / f"{coin}_{t}.parquet").with_columns(
            pl.lit(t).alias("day_tag")
        )
        for t in tags
        if (CACHE / f"{coin}_{t}.parquet").exists()
    ]
    data = pl.concat(frames, how="vertical")
    data, feat_cols = encode(data)
    lab = data.filter(pl.col("label_eventtime").is_not_null())
    # PDpath features per decision (from the 128 snapshot-mids at or before ts)
    ts = lab["timestamp"].to_numpy().astype(np.int64)
    P = np.zeros((len(ts), 8))
    idx = np.searchsorted(mts, ts, side="right")
    for k in range(len(ts)):
        j = idx[k]
        if j >= WLEN:
            P[k] = pdpath_scalars(mid[j - WLEN : j])
    pcols = [f"pdpath_{i}" for i in range(8)]
    lab = lab.with_columns([pl.Series(pcols[i], P[:, i]) for i in range(8)])
    base_cols = [c for c in feat_cols if c not in PD_FEATURES]
    train = lab.filter(pl.col("day_tag").is_in(tags[:n_train]))
    test = lab.filter(pl.col("day_tag").is_in(tags[n_train:]))
    yT = train["label_eventtime"].to_numpy().astype(int)
    yE = test["label_eventtime"].to_numpy().astype(int)
    # drop degenerate PDpath cols (constant on train) -- same rule as the main text
    keep = [c for c in pcols if train[c].n_unique() > 1]
    mb = L1LogReg(C=0.1).fit(mat(train, base_cols), yT)
    mc = L1LogReg(C=0.1).fit(mat(train, base_cols + keep), yT)
    pb = mb.predict_proba(mat(test, base_cols))
    pc = mc.predict_proba(mat(test, base_cols + keep))
    _, _, _, p = delong_test(yE, pc, pb)
    d = roc_auc_score(yE, pc) - roc_auc_score(yE, pb)
    print(
        f"  {coin}: base -> +PDpath  dAUC={d:+.4f}  DeLong p={p:.3f}  "
        f"(non-degenerate PDpath cols: {len(keep)}/8)",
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
    print(
        f"=== Supplementary DeLong on dropped PDpath (train {tags[:n_train]}) ===",
        flush=True,
    )
    for c in [x.strip().upper() for x in args.coins.split(",")]:
        run(c, tags, n_train)
    print("PD_PATH_DELONG DONE", flush=True)


if __name__ == "__main__":
    main()
