"""PD_flow H1-suppression check on the aegis Hyperliquid archive, all coins.

The development-time check ran on a Binance development dataset (Dec 2025,
btc/eth only; not redistributed). The first version of Paper 1 presented those
numbers in Table tab:h1-ratio with Hyperliquid tick sizes, a venue-attribution
error that the current version corrects. This script reruns the identical
procedure (500 anchors, 200-trade clouds, z frozen on the first half of the
anchors, per-coordinate shuffle null, non-trivial threshold 0.5 x median H0
max, Wilcoxon) on the archive the paper describes, for all five instruments, so
that the table is venue-clean and covers five symbols; the Binance development
rows become a cross-venue replication.

Uses the pipeline's own PDFlowConstruction.cloud coordinate formula.
PD_flow needs only BBO mids and trades, so a light single-pass parse of the day
files replaces the full 20-level book load. Also verifies the Data section's
continuity claim (inter-frame gap p99.9) and the per-coin l2Book cadence on the
window days.

    python scripts/pd_flow_validation_hl.py --start 20260428 --end 20260429
"""

from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tda_reversals.tda.constructions import (
    PDFlowConstruction,
    _vr_persistence,
)

AEGIS_ROOT = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)
OUT_DIR = REPO / "docs"
COINS = ["BTC", "ETH", "SOL", "ORDI", "TIA"]
RNG_SEED = 42
N_ANCHORS = 500
N_TRADES = 200
US = 1_000_000
MS_TO_US = 1000


def parse_window(start: str, end: str):
    """Parse the day files of the window in one pass.

    Returns the per-coin BBO mids, trades and l2Book timestamps, and the
    interleaved frame-time sequence (for the continuity check).
    """
    files = []
    for p in sorted(glob.glob(str(AEGIS_ROOT / "hl_*.jsonl.gz"))):
        name = Path(p).name
        if name.endswith(".partial.gz"):
            continue
        tag = name[3:11]
        if start <= tag <= end:
            files.append(Path(p))
    if not files:
        raise SystemExit(f"no day files in [{start},{end}] under {AEGIS_ROOT}")
    print(f"parsing {[f.name for f in files]}", flush=True)

    bbo = {c: {"ts": [], "mid": []} for c in COINS}
    tr = {c: {"ts": [], "px": [], "sz": [], "buy": []} for c in COINS}
    book_ts = {c: [] for c in COINS}
    frame_ts: list[int] = []
    for fp in files:
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    fr = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ch = fr.get("channel")
                if ch == "l2Book":
                    d = fr["data"]
                    c = d.get("coin")
                    levels = d.get("levels")
                    if c not in bbo or not levels or len(levels) != 2:
                        continue
                    bids, asks = levels
                    if not bids or not asks:
                        continue
                    t = int(d["time"]) * MS_TO_US
                    frame_ts.append(t)
                    book_ts[c].append(t)
                    bbo[c]["ts"].append(t)
                    bbo[c]["mid"].append(
                        (float(bids[0]["px"]) + float(asks[0]["px"])) / 2.0
                    )
                elif ch == "trades":
                    data = fr["data"]
                    if data:
                        frame_ts.append(int(data[0]["time"]) * MS_TO_US)
                    for t in data:
                        c = t.get("coin")
                        if c not in tr:
                            continue
                        tr[c]["ts"].append(int(t["time"]) * MS_TO_US)
                        tr[c]["px"].append(float(t["px"]))
                        tr[c]["sz"].append(float(t["sz"]))
                        tr[c]["buy"].append(t["side"] == "B")
    return bbo, tr, book_ts, np.asarray(frame_ts, dtype=np.int64)


def diag(pd: np.ndarray) -> dict[str, float]:
    h0 = pd[pd[:, 0] == 0]
    h1 = pd[pd[:, 0] == 1]
    h0l = h0[:, 2] - h0[:, 1]
    h1l = h1[:, 2] - h1[:, 1]
    return {
        "h0_max": float(h0l.max()) if h0l.size else 0.0,
        "h1_max": float(h1l.max()) if h1l.size else 0.0,
        "h1_n": float(h1l.size),
    }


def run_coin(coin: str, bbo, tr, rng: np.random.Generator):
    ts = np.asarray(tr["ts"], dtype=np.int64)
    if ts.size < N_TRADES + 10:
        print(f"  {coin}: only {ts.size} trades in window -- skipped", flush=True)
        return None
    order = np.argsort(ts, kind="mergesort")
    trades = pl.DataFrame(
        {
            "timestamp": ts[order],
            "ticker": [f"hl:{coin.lower()}"] * ts.size,
            "side": np.where(np.asarray(tr["buy"], dtype=bool)[order], "buy", "sell"),
            "price": np.asarray(tr["px"], dtype=np.float64)[order],
            "amount": np.asarray(tr["sz"], dtype=np.float64)[order],
        }
    )
    bts = np.asarray(bbo["ts"], dtype=np.int64)
    bmid = np.asarray(bbo["mid"], dtype=np.float64)
    bo = np.argsort(bts, kind="mergesort")
    bts, bmid = bts[bo], bmid[bo]

    tss = trades["timestamp"].to_numpy()
    lo_anchor = int(tss[N_TRADES + 1])
    anchors = np.sort(rng.integers(lo_anchor, int(tss[-1]), size=N_ANCHORS))

    flow = PDFlowConstruction(n_trades=N_TRADES, tau_seconds=2.0)
    clouds = []
    for a in anchors:
        j = int(np.searchsorted(bts, a, side="right")) - 1
        mid = float(bmid[j]) if j >= 0 else 0.0
        clouds.append(flow.cloud(trades, int(a), mid))
    valid = [c for c in clouds if c.shape[0] >= 3]
    print(
        f"  {coin}: trades={ts.size:,}  valid clouds: {len(valid)}/{len(clouds)}",
        flush=True,
    )
    if len(valid) < 50:
        print(f"  {coin}: too few valid clouds -- skipped", flush=True)
        return None

    n_train = len(valid) // 2
    train_pts = np.vstack(valid[:n_train])
    z_mean = train_pts.mean(axis=0)
    z_std = train_pts.std(axis=0)
    z_std[z_std == 0] = 1.0
    z_stats = (z_mean, z_std)

    real, shuf = [], []
    for c in valid:
        real.append(diag(_vr_persistence(c, (0, 1), z_stats)))
        cs = c.copy()
        for k in range(3):
            cs[:, k] = cs[rng.permutation(cs.shape[0]), k]
        shuf.append(diag(_vr_persistence(cs, (0, 1), z_stats)))

    h1r = np.array([d["h1_max"] for d in real])
    h1s = np.array([d["h1_max"] for d in shuf])
    h0r = np.array([d["h0_max"] for d in real])
    thr = 0.5 * float(np.median(h0r))
    ntr = float(np.mean(h1r > thr) * 100)
    nts = float(np.mean(h1s > thr) * 100)

    try:
        from scipy.stats import wilcoxon

        nz = h1r - h1s
        nz = nz[nz != 0]
        p = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else float("nan")
    except Exception:
        p = float("nan")
    med_s = float(np.median(h1s))
    ratio = float(np.median(h1r) / med_s) if med_s > 0 else float("inf")

    print(
        f"  {coin}: median H1 real={np.median(h1r):.4f} shuffled={med_s:.4f} "
        f"ratio={ratio:.3f}  nontrivial real={ntr:.1f}% shuf={nts:.1f}%  "
        f"wilcoxon p={p:.3g}",
        flush=True,
    )
    return {
        "symbol": coin,
        "n_valid": len(valid),
        "nontrivial_h1_real_pct": ntr,
        "nontrivial_h1_shuffled_pct": nts,
        "median_h1_real": float(np.median(h1r)),
        "median_h1_shuffled": med_s,
        "median_h0": float(np.median(h0r)),
        "wilcoxon_p": p,
        "real_shuffled_ratio": ratio,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20260428")
    ap.add_argument("--end", default="20260429")
    ap.add_argument("--coins", default=",".join(COINS))
    args = ap.parse_args()

    bbo, tr, book_ts, frame_ts = parse_window(args.start, args.end)

    # continuity / cadence verification for the Data section
    print(
        f"\n=== cadence / continuity ({args.start}..{args.end}) ===",
        flush=True,
    )
    gaps = np.diff(np.sort(frame_ts))
    gaps = gaps[gaps > 0]
    print(
        f"interleaved frame gap: median={np.median(gaps) / 1e3:.0f} ms  "
        f"p99.9={np.quantile(gaps, 0.999) / 1e3:.0f} ms  max={gaps.max() / 1e6:.1f} s",
        flush=True,
    )
    for c in COINS:
        bt = np.asarray(book_ts[c], dtype=np.int64)
        if bt.size < 2:
            continue
        g = np.diff(np.sort(bt))
        g = g[g > 0]
        print(
            f"  {c}: l2Book snapshots={bt.size:,}  "
            f"median gap={np.median(g) / 1e3:.0f} ms  "
            f"p99.9={np.quantile(g, 0.999) / 1e3:.0f} ms",
            flush=True,
        )

    print("\n=== PD_flow H1 suppression, Hyperliquid archive ===", flush=True)
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for c in [x.strip().upper() for x in args.coins.split(",")]:
        r = run_coin(c, bbo[c], tr[c], rng)
        if r is not None:
            rows.append(r)

    out = OUT_DIR / f"pd_flow_validation_hl_{args.start}_{args.end}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}", flush=True)
    print("PD_FLOW HL VALIDATION COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
