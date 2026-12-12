"""PD_path eligibility on the Hyperliquid archive itself.

The registered PD_path eligibility probes ran at development time on the
Binance dataset. A reader can reasonably ask whether a venue-specific
construction was dropped on the wrong venue's evidence. This runs the identical
diagnostic (128-length mid window -> returns -> Takens(d=3,tau=1) -> VR
persistence -> the non-trivial-H1 fraction, i.e. max persistence > 0.5 x median
H0 max, floor 10%) on the Hyperliquid l2Book mid series for each coin, plus a
per-coordinate shuffle null. If PD_path is null on Hyperliquid too, the drop is
confirmed on the venue itself.

    python scripts/pd_path_hl_validation.py --coins BTC,ETH,SOL --start 20260427 \
        --end 20260430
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
sys.path.insert(0, str(REPO / "scripts"))

from pd_path_common import (
    EMBEDDING_DIM,
    EMBEDDING_TAU,
    WINDOW_LENGTH,
    compute_pd_path_diagnostics,
    takens_embedding,
)
from tda_reversals.data.aegis_loader import AegisLoader

try:
    import ripser
except Exception:
    ripser = None

AEGIS_ROOT = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)
COINS = ["BTC", "ETH", "SOL", "ORDI", "TIA"]
N_WINDOWS = 500
RNG_SEED = 42
FLOOR_PCT = 10.0


def h1_max_of_returns(returns: np.ndarray) -> float:
    cloud = takens_embedding(returns, EMBEDDING_DIM, EMBEDDING_TAU)
    if len(cloud) < 3:
        return 0.0
    h1 = ripser.ripser(cloud, maxdim=1)["dgms"][1]
    life = h1[:, 1] - h1[:, 0]
    return float(life.max()) if len(life) else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", default="BTC,ETH,SOL")
    ap.add_argument("--start", default="20260427")
    ap.add_argument("--end", default="20260430")
    args = ap.parse_args()
    if ripser is None:
        print("REFUSING: ripser not available")
        return 2

    loader = AegisLoader(root=AEGIS_ROOT)
    files = loader.day_files(args.start, args.end)
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for coin in [c.strip().upper() for c in args.coins.split(",")]:
        snaps = loader.load_book_snapshots(files, coin)
        mid = (snaps.bid_px[:, 0] + snaps.ask_px[:, 0]) / 2.0
        mid = mid[np.isfinite(mid)]
        if mid.size < WINDOW_LENGTH + 10:
            print(f"  {coin}: too few snapshots ({mid.size})", flush=True)
            continue
        starts = rng.integers(0, mid.size - WINDOW_LENGTH, size=N_WINDOWS)
        h1_real, h1_shuf, h0_real = [], [], []
        for s in starts:
            w = mid[s : s + WINDOW_LENGTH].astype(np.float64)
            d = compute_pd_path_diagnostics(w)
            h1_real.append(d["h1_max_persistence"])
            h0_real.append(d["h0_max_persistence"])
            ret = np.diff(w)
            h1_shuf.append(
                h1_max_of_returns(rng.permutation(ret))
            )  # coord-shuffle null
        h1_real = np.array(h1_real)
        h1_shuf = np.array(h1_shuf)
        h0_real = np.array(h0_real)
        thr = 0.5 * float(np.median(h0_real))
        ntr = float(np.mean(h1_real > thr) * 100)
        nts = float(np.mean(h1_shuf > thr) * 100)
        try:
            from scipy.stats import wilcoxon

            nz = h1_real - h1_shuf
            nz = nz[nz != 0]
            p = float(wilcoxon(nz).pvalue) if nz.size >= 5 else float("nan")
        except Exception:
            p = float("nan")
        verdict = (
            "PASSES floor" if ntr >= FLOOR_PCT else "FAILS floor (dropped, on-venue)"
        )
        print(
            f"  {coin}: non-trivial H1 real={ntr:.1f}% shuf={nts:.1f}% "
            f"(floor {FLOOR_PCT:.0f}%)  wilcoxon p={p:.3g}  -> {verdict}",
            flush=True,
        )
        rows.append(
            {
                "coin": coin,
                "nontrivial_h1_real_pct": ntr,
                "nontrivial_h1_shuffled_pct": nts,
                "floor_pct": FLOOR_PCT,
                "wilcoxon_p": p,
                "verdict": verdict,
            }
        )

    out = REPO / "docs" / f"pd_path_hl_validation_{args.start}_{args.end}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}\nPD_PATH HL VALIDATION COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
