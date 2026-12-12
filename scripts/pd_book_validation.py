"""PD_book validation on real Hyperliquid 20-level depth (aegis archive).

The development dataset was top-of-book only (BBO, L1), so it could not
exercise this construction. With PD_path dropped and PD_flow H_1 null on both
development symbols, whether book-depth topology carries signal was the
central open TDA question, and this archive was the first data that could
address it.

Two parts, because the shuffle control is weaker for PD_book than it was
for path/flow (a book cloud has strong built-in geometry — two monotone
bid/ask arms — so real != shuffled is near-trivial and cannot by itself
prove usefulness):

1. Characterization + shuffle control: confirm PD_book produces
   non-degenerate, varying H_0/H_1 diagrams on real depth, and contrast
   with a per-coordinate-shuffled-book null.

2. Label-free predictive probe: does a PD_book feature at time t carry
   forward-looking signal about the next 30 s |mid move|? Spearman
   correlation of each PD_book scalar with the future move magnitude,
   benchmarked against (a) the L1 imbalance baseline and (b) the same
   features on the shuffled-book null. This is not the registered RQ1
   (which discriminates event-time reversals on simulated HL maker fills);
   it is a cheap signal-presence check, run before the HL label pipeline
   was built.

Usage:
    python scripts/pd_book_validation.py --coin BTC --start 20260601 --end 20260603
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tda_reversals.data.aegis_loader import AegisLoader
from tda_reversals.tda.constructions import (
    PDBookConstruction,
    _vr_persistence,
)
from tda_reversals.tda.vectorization import scalar_summaries

AEGIS_ROOT = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)
OUT_DIR = REPO / "docs"
RNG_SEED = 42
N_ANCHORS = 500
HORIZON_US = 30 * 1_000_000  # 30s forward move
US = 1_000_000

PD_FEATURES = (
    "h0_max_persistence",
    "h0_total_persistence",
    "h0_persistence_entropy",
    "h1_max_persistence",
    "h1_total_persistence",
)


def pd_book_features(pd: np.ndarray) -> dict[str, float]:
    s0 = scalar_summaries(pd, dim=0)
    s1 = scalar_summaries(pd, dim=1)
    return {
        "h0_max_persistence": s0["max_persistence"],
        "h0_total_persistence": s0["total_persistence"],
        "h0_persistence_entropy": s0["persistence_entropy"],
        "h1_max_persistence": s1["max_persistence"],
        "h1_total_persistence": s1["total_persistence"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coin", default="BTC")
    ap.add_argument("--start", default="20260601")
    ap.add_argument("--end", default="20260603")
    args = ap.parse_args()
    rng = np.random.default_rng(RNG_SEED)

    loader = AegisLoader(root=AEGIS_ROOT)
    files = loader.day_files(args.start, args.end)
    print(f"loading {len(files)} day files for {args.coin} ...", flush=True)
    snaps = loader.load_book_snapshots(files, args.coin)
    print(f"  book snapshots: {len(snaps):,}", flush=True)
    if len(snaps) < 1000:
        print("too few snapshots")
        return 1

    con = PDBookConstruction(depth_levels=20)

    # anchors: uniform, leaving room for the 30s forward move
    t_lo, t_hi = int(snaps.ts[0]), int(snaps.ts[-1]) - HORIZON_US - US
    anchors = np.sort(rng.integers(t_lo, t_hi, size=N_ANCHORS))

    raw_clouds: list[np.ndarray] = []
    imbalance: list[float] = []
    fwd_move_bps: list[float] = []
    for a in anchors:
        i = snaps.index_at(int(a))
        if i < 0:
            raw_clouds.append(np.empty((0, 3)))
            imbalance.append(np.nan)
            fwd_move_bps.append(np.nan)
            continue
        mid = float((snaps.bid_px[i, 0] + snaps.ask_px[i, 0]) / 2.0)
        df = snaps.book_levels_df(i)
        raw_clouds.append(con.cloud(df, mid))
        bsz, asz = snaps.bid_sz[i, 0], snaps.ask_sz[i, 0]
        imbalance.append(
            float((bsz - asz) / (bsz + asz)) if (bsz + asz) > 0 else np.nan
        )
        mid_fwd = snaps.mid_at(int(a) + HORIZON_US)
        fwd_move_bps.append(
            abs(mid_fwd - mid) / mid * 1e4
            if mid > 0 and np.isfinite(mid_fwd)
            else np.nan
        )

    valid = [
        k
        for k, c in enumerate(raw_clouds)
        if c.shape[0] >= 3 and np.isfinite(fwd_move_bps[k])
    ]
    print(f"  valid anchors: {len(valid)}/{len(anchors)}", flush=True)

    # frozen z-stats on the first-half train clouds
    n_train = len(valid) // 2
    train_pts = np.vstack([raw_clouds[k] for k in valid[:n_train]])
    z_mean = train_pts.mean(axis=0)
    z_std = train_pts.std(axis=0)
    z_std[z_std == 0] = 1.0
    z_stats = (z_mean, z_std)

    real_feats: list[dict[str, float]] = []
    shuf_feats: list[dict[str, float]] = []
    for k in valid:
        c = raw_clouds[k]
        real_feats.append(pd_book_features(_vr_persistence(c, (0, 1), z_stats)))
        cs = c.copy()
        for j in range(3):
            cs[:, j] = cs[rng.permutation(cs.shape[0]), j]
        shuf_feats.append(pd_book_features(_vr_persistence(cs, (0, 1), z_stats)))

    target = np.array([fwd_move_bps[k] for k in valid])
    imb = np.abs(np.array([imbalance[k] for k in valid]))

    # ---- part 1: characterization + shuffle ----
    h0r = np.array([f["h0_max_persistence"] for f in real_feats])
    h0s = np.array([f["h0_max_persistence"] for f in shuf_feats])
    h1r = np.array([f["h1_max_persistence"] for f in real_feats])
    h1s = np.array([f["h1_max_persistence"] for f in shuf_feats])
    print("\n=== PD_book characterization (HL real depth) ===", flush=True)
    print(
        f"H0 max persistence: real median={np.median(h0r):.3f} (sd {h0r.std():.3f})  "
        f"shuffled median={np.median(h0s):.3f}",
        flush=True,
    )
    print(
        f"H1 max persistence: real median={np.median(h1r):.3f} (sd {h1r.std():.3f})  "
        f"shuffled median={np.median(h1s):.3f}",
        flush=True,
    )
    nontriv_h1 = float(np.mean(h1r > 0.5 * np.median(h0r)) * 100)
    print(f"non-trivial H1 (>0.5*medianH0): real={nontriv_h1:.1f}%", flush=True)
    print(
        f"feature variance (real): H0_max sd={h0r.std():.3f}, "
        f"H1_max sd={h1r.std():.3f} "
        f"-> {'VARYING' if h0r.std() > 1e-3 else 'DEGENERATE'}",
        flush=True,
    )

    # ---- part 2: label-free predictive probe ----
    from scipy.stats import spearmanr

    print(
        "\n=== predictive probe: Spearman vs next-30s |mid move| (bps) ===", flush=True
    )
    print(
        f"  baseline |L1 imbalance|: rho={spearmanr(imb, target).statistic:+.4f}",
        flush=True,
    )
    rows = []
    for feat in PD_FEATURES:
        fr = np.array([f[feat] for f in real_feats])
        fs = np.array([f[feat] for f in shuf_feats])
        rho_r = spearmanr(fr, target).statistic
        rho_s = spearmanr(fs, target).statistic
        print(
            f"  {feat:28s} real rho={rho_r:+.4f}  shuffled rho={rho_s:+.4f}", flush=True
        )
        rows.append((feat, rho_r, rho_s))

    best_real = max(abs(r[1]) for r in rows)
    imb_rho = abs(spearmanr(imb, target).statistic)
    verdict = (
        "book_topology_carries_signal"
        if best_real > max(0.05, 1.3 * max(abs(r[2]) for r in rows))
        else "weak_or_no_marginal_signal"
    )
    print(
        f"\nbest |PD_book rho|={best_real:.4f}  vs |imbalance rho|={imb_rho:.4f}  "
        f"vs best shuffled={max(abs(r[2]) for r in rows):.4f}",
        flush=True,
    )
    print(f"VERDICT: {verdict}", flush=True)

    with (OUT_DIR / f"pd_book_validation_{args.coin.lower()}.csv").open(
        "w", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "coin",
                "n_valid",
                "h0_max_median_real",
                "h0_max_median_shuf",
                "h1_max_median_real",
                "h1_max_median_shuf",
                "nontrivial_h1_pct",
                "imbalance_spearman",
                "best_pd_feature",
                "best_pd_spearman_real",
                "best_pd_spearman_shuf",
                "verdict",
            ]
        )
        best = max(rows, key=lambda r: abs(r[1]))
        w.writerow(
            [
                args.coin,
                len(valid),
                float(np.median(h0r)),
                float(np.median(h0s)),
                float(np.median(h1r)),
                float(np.median(h1s)),
                nontriv_h1,
                float(spearmanr(imb, target).statistic),
                best[0],
                best[1],
                best[2],
                verdict,
            ]
        )
    print(
        f"wrote {OUT_DIR / f'pd_book_validation_{args.coin.lower()}.csv'}", flush=True
    )
    print("PD_BOOK VALIDATION COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
