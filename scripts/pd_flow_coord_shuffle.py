"""H1-suppression mechanism: which coordinate coupling drives it.

The PDflow H1 max persistence is lower for the real cloud than for a full
per-coordinate shuffle. To turn that reading into a demonstrated mechanism, we
shuffle one coordinate at a time (breaking only that coordinate's coupling to
the others) and see which break recovers H1. The 3 coords are
  x1 = signed log notional, x2 = recency exp-decay, x3 = signed price deviation.
We also report the cloud's coordinate correlation structure (the ridge). If
shuffling x1 or x3 recovers H1 but shuffling x2 does not, the suppressor is the
notional x deviation ridge, not recency.

    python scripts/pd_flow_coord_shuffle.py --coins BTC,ETH,SOL --start 20260428 \
        --end 20260429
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tda_reversals.tda.constructions import _vr_persistence

AEGIS_ROOT = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)
COINS = ["BTC", "ETH", "SOL", "ORDI", "TIA"]
N_ANCHORS = 500
N_TRADES = 200
TAU_S = 2.0
RNG = 42
MS_TO_US = 1000
US = 1_000_000


def load_trades(coin, start, end):
    files = [
        p
        for p in sorted(glob.glob(str(AEGIS_ROOT / "hl_*.jsonl.gz")))
        if not p.endswith(".partial.gz") and start <= Path(p).name[3:11] <= end
    ]
    ts, px, sz, buy, bts, bmid = [], [], [], [], [], []
    for fp in files:
        with gzip.open(fp, "rt") as f:
            for line in f:
                if (
                    '"trades"' not in line
                    and '"bbo"' not in line
                    and '"l2Book"' not in line
                ):
                    continue
                try:
                    fr = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ch = fr.get("channel")
                d = fr.get("data")
                if ch == "trades":
                    for t in d:
                        if t.get("coin") == coin:
                            ts.append(int(t["time"]) * MS_TO_US)
                            px.append(float(t["px"]))
                            sz.append(float(t["sz"]))
                            buy.append(t["side"] == "B")
                elif ch == "l2Book" and isinstance(d, dict) and d.get("coin") == coin:
                    lv = d.get("levels")
                    if lv and len(lv) == 2 and lv[0] and lv[1]:
                        bts.append(int(d["time"]) * MS_TO_US)
                        bmid.append((float(lv[0][0]["px"]) + float(lv[1][0]["px"])) / 2)
    return (
        np.array(ts, np.int64),
        np.array(px),
        np.array(sz),
        np.array(buy, bool),
        np.array(bts, np.int64),
        np.array(bmid),
    )


def cloud(ts, sgn, notl, price, t_anchor, mid):
    hi = int(np.searchsorted(ts, t_anchor, "right"))
    lo = max(0, hi - N_TRADES)
    if hi - lo < 3 or mid <= 0:
        return np.empty((0, 3))
    x1 = sgn[lo:hi] * np.log10(notl[lo:hi] + 1.0)
    x2 = np.exp(-(float(t_anchor) - ts[lo:hi].astype(float)) / (TAU_S * US))
    x3 = (price[lo:hi] - mid) / mid * 1e4
    return np.column_stack([x1, x2, x3])


def h1max(cl, z):
    pd = _vr_persistence(cl, (0, 1), z)
    h1 = pd[pd[:, 0] == 1]
    life = h1[:, 2] - h1[:, 1]
    return float(life.max()) if life.size else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", default="BTC,ETH,SOL")
    ap.add_argument("--start", default="20260428")
    ap.add_argument("--end", default="20260429")
    args = ap.parse_args()
    rng = np.random.default_rng(RNG)
    rows = []
    for coin in [c.strip().upper() for c in args.coins.split(",")]:
        ts, px, sz, buy, bts, bmid = load_trades(coin, args.start, args.end)
        if ts.size < N_TRADES + 10:
            print(f"  {coin}: too few trades")
            continue
        order = np.argsort(ts)
        ts, px, sz, buy = ts[order], px[order], sz[order], buy[order]
        sgn = np.where(buy, 1.0, -1.0)
        notl = px * sz
        bo = np.argsort(bts)
        bts, bmid = bts[bo], bmid[bo]
        lo = ts[N_TRADES + 1]
        anchors = np.sort(rng.integers(lo, ts[-1], size=N_ANCHORS))
        clouds = []
        for a in anchors:
            j = int(np.searchsorted(bts, a, "right")) - 1
            m = float(bmid[j]) if j >= 0 else 0.0
            c = cloud(ts, sgn, notl, px, int(a), m)
            if c.shape[0] >= 3:
                clouds.append(c)
        n_tr = len(clouds) // 2
        pts = np.vstack(clouds[:n_tr])
        z = (pts.mean(0), np.where(pts.std(0) > 0, pts.std(0), 1.0))
        # coordinate correlation on the pooled (z-scored) cloud
        Z = (np.vstack(clouds) - z[0]) / z[1]
        corr = np.corrcoef(Z.T)

        # per-shuffle H1 medians; med is called within this iteration, so it
        # reads this iteration's clouds and z
        def med(kind):
            out = []
            for c in clouds:  # noqa: B023
                cs = c.copy()
                if kind == "all":
                    for k in range(3):
                        cs[:, k] = cs[rng.permutation(cs.shape[0]), k]
                elif kind in (0, 1, 2):
                    cs[:, kind] = cs[rng.permutation(cs.shape[0]), kind]
                out.append(h1max(cs if kind != "real" else c, z))  # noqa: B023
            return float(np.median(out))

        real = med("real")
        alls = med("all")
        s1, s2, s3 = med(0), med(1), med(2)
        names = ["notional", "recency", "deviation"]
        print(f"\n== {coin} ({len(clouds)} clouds) ==", flush=True)
        print(
            f"  H1 median: real={real:.4f}  shuffle-all={alls:.4f}  "
            f"(ratio {real / max(alls, 1e-9):.2f})",
            flush=True,
        )
        for k, nm in enumerate(names):
            v = [s1, s2, s3][k]
            print(
                f"  shuffle {nm:9} only: H1={v:.4f}  "
                f"recovery={100 * (v - real) / max(alls - real, 1e-9):.0f}%",
                flush=True,
            )
        print(
            f"  cloud corr: notl-dev={corr[0, 2]:+.2f}  recency-dev={corr[1, 2]:+.2f}  "
            f"notl-recency={corr[0, 1]:+.2f}",
            flush=True,
        )
        rows.append(
            {
                "coin": coin,
                "h1_real": real,
                "h1_shuffle_all": alls,
                "h1_sh_notional": s1,
                "h1_sh_recency": s2,
                "h1_sh_deviation": s3,
                "corr_notl_dev": float(corr[0, 2]),
                "corr_rec_dev": float(corr[1, 2]),
            }
        )
    out = REPO / "docs" / f"pd_flow_coord_shuffle_{args.start}_{args.end}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}\nPD_FLOW COORD SHUFFLE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
