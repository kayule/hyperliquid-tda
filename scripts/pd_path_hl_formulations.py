"""PD_path trade-tape and 100 ms VWAP formulations on the Hyperliquid archive.

Completes the on-venue PD_path confirmation: the raw-mid-returns formulation is
checked in pd_path_hl_validation.py; this checks the other two registered
formulations (trade-tape signed log returns and 100 ms VWAP-binned trade
returns) on Hyperliquid trades, with the identical diagnostic (128-length
Takens d=3,tau=1 -> VR persistence -> non-trivial-H1 fraction, 10% floor) and a
per-coordinate shuffle null. If all three fail on the venue itself, the
registered drop is fully confirmed on Hyperliquid, not just on the development
data.

    python scripts/pd_path_hl_formulations.py --coins BTC,ETH,SOL \
        --start 20260428 --end 20260429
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

from tda_reversals.data.aegis_loader import AegisLoader

try:
    import ripser
except Exception:
    ripser = None

AEGIS_ROOT = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)
COINS = ["BTC", "ETH", "SOL", "ORDI", "TIA"]
N_ANCHORS = 500
WINDOW_TRADES = 128
EMB_D, EMB_TAU = 3, 1
BIN_US = 100_000
N_BINS = 128
MIN_NONEMPTY_BINS = 64
VWAP_SPAN_US = BIN_US * N_BINS  # 12.8 s
RNG_SEED = 42
FLOOR = 10.0
US = 1_000_000


def takens(returns, d=EMB_D, tau=EMB_TAU):
    n = len(returns) - (d - 1) * tau
    if n <= 0:
        return np.empty((0, d))
    return np.stack([returns[i * tau : i * tau + n] for i in range(d)], axis=1)


def nontrivial_h1(returns):
    """(h1_max, h0_max) of the Takens embedding of a return sequence."""
    cloud = takens(np.asarray(returns, float))
    if len(cloud) < 3:
        return 0.0, 0.0
    dg = ripser.ripser(cloud, maxdim=1)["dgms"]
    h0 = dg[0][:, 1] - dg[0][:, 0]
    h0 = h0[np.isfinite(h0)]
    h1 = dg[1][:, 1] - dg[1][:, 0]
    return (float(h1.max()) if len(h1) else 0.0), (float(h0.max()) if len(h0) else 0.0)


def frac(reals, h0s, shufs):
    reals = np.array(reals)
    shufs = np.array(shufs)
    thr = 0.5 * float(np.median(h0s))
    ntr = float(np.mean(reals > thr) * 100)
    nts = float(np.mean(shufs > thr) * 100)
    try:
        from scipy.stats import wilcoxon

        nz = reals - shufs
        nz = nz[nz != 0]
        p = float(wilcoxon(nz).pvalue) if nz.size >= 5 else float("nan")
    except Exception:
        p = float("nan")
    return ntr, nts, p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", default="BTC,ETH,SOL")
    ap.add_argument("--start", default="20260428")
    ap.add_argument("--end", default="20260429")
    args = ap.parse_args()
    if ripser is None:
        print("REFUSING: ripser unavailable")
        return 2

    loader = AegisLoader(root=AEGIS_ROOT)
    files = loader.day_files(args.start, args.end)
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for coin in [c.strip().upper() for c in args.coins.split(",")]:
        tr = loader.load_trades(files, coin)
        ts = tr["timestamp"].to_numpy().astype(np.int64)
        px = tr["price"].to_numpy().astype(np.float64)
        amt = tr["amount"].to_numpy().astype(np.float64)
        sgn = np.where(tr["side"].to_numpy() == "buy", 1.0, -1.0)
        if ts.size < WINDOW_TRADES + 10:
            print(f"  {coin}: too few trades ({ts.size})", flush=True)
            continue

        # --- (1) trade-tape signed log returns
        anchors = rng.integers(WINDOW_TRADES, ts.size, size=N_ANCHORS)
        tt_r, tt_h0, tt_s = [], [], []
        for a in anchors:
            p = px[a - WINDOW_TRADES : a]
            s = sgn[a - WINDOW_TRADES : a]
            ret = s[1:] * np.log(p[1:] / p[:-1])
            h1, h0 = nontrivial_h1(ret)
            tt_r.append(h1)
            tt_h0.append(h0)
            tt_s.append(nontrivial_h1(rng.permutation(ret))[0])
        ntr1, nts1, p1 = frac(tt_r, tt_h0, tt_s)

        # --- (2) 100 ms VWAP-binned trade returns
        t_anchors = rng.integers(int(ts[0]) + VWAP_SPAN_US, int(ts[-1]), size=N_ANCHORS)
        vw_r, vw_h0, vw_s, kept = [], [], [], 0
        for ta in t_anchors:
            lo = ta - VWAP_SPAN_US
            m = (ts >= lo) & (ts < ta)
            if m.sum() < MIN_NONEMPTY_BINS:
                continue
            bins = ((ts[m] - lo) // BIN_US).astype(int)
            pv = px[m] * amt[m]
            vwap = np.full(N_BINS, np.nan)
            num = np.bincount(bins, weights=pv, minlength=N_BINS)
            den = np.bincount(bins, weights=amt[m], minlength=N_BINS)
            nz = den > 0
            vwap[nz] = num[nz] / den[nz]
            # forward-fill empty bins
            idx = np.where(nz)[0]
            if idx.size < 3:
                continue
            vwap = np.interp(np.arange(N_BINS), idx, vwap[idx])
            ret = np.log(vwap[1:] / vwap[:-1])
            h1, h0 = nontrivial_h1(ret)
            vw_r.append(h1)
            vw_h0.append(h0)
            vw_s.append(nontrivial_h1(rng.permutation(ret))[0])
            kept += 1
        ntr2, nts2, p2 = frac(vw_r, vw_h0, vw_s) if vw_r else (0.0, 0.0, float("nan"))

        v1 = "FAILS" if ntr1 < FLOOR else "PASSES"
        v2 = "FAILS" if ntr2 < FLOOR else "PASSES"
        print(
            f"  {coin} trade-tape:  non-trivial H1 real={ntr1:.1f}% shuf={nts1:.1f}% "
            f"p={p1:.3g} -> {v1} floor",
            flush=True,
        )
        print(
            f"  {coin} 100ms-VWAP:  non-trivial H1 real={ntr2:.1f}% shuf={nts2:.1f}% "
            f"p={p2:.3g} (kept {kept}) -> {v2} floor",
            flush=True,
        )
        rows.append(
            {
                "coin": coin,
                "tradetape_real_pct": ntr1,
                "tradetape_shuf_pct": nts1,
                "vwap_real_pct": ntr2,
                "vwap_shuf_pct": nts2,
                "vwap_kept": kept,
            }
        )

    out = REPO / "docs" / f"pd_path_hl_formulations_{args.start}_{args.end}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}\nPD_PATH HL FORMULATIONS COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
