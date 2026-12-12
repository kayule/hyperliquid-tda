"""fig_flow_cloud: PDflow point clouds for a quiet vs a busy window (3D scatter).

Illustrates the ridge structure behind the H1-suppression side-finding (Sec 8.2):
the (signed log notional, recency, signed price deviation) cloud arranges into a
directional notional x deviation ridge, which is *less* loop-friendly than its
per-coordinate-shuffled marginal. Two panels: a low-activity window and a
high-activity window from the Hyperliquid archive.
"""

from __future__ import annotations

import glob
import gzip
import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
AEGIS = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)
FIG = REPO / "paper" / "figures"
N_TRADES, TAU_S, US, MS = 200, 2.0, 1_000_000, 1000


def load_btc(day="20260428"):
    ts, px, sz, buy, bts, bmid = [], [], [], [], [], []
    for fp in glob.glob(str(AEGIS / f"hl_{day}*.jsonl.gz")):
        if fp.endswith(".partial.gz"):
            continue
        with gzip.open(fp, "rt") as f:
            for line in f:
                if '"trades"' not in line and '"l2Book"' not in line:
                    continue
                try:
                    fr = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ch, d = fr.get("channel"), fr.get("data")
                if ch == "trades":
                    for t in d:
                        if t.get("coin") == "BTC":
                            ts.append(int(t["time"]) * MS)
                            px.append(float(t["px"]))
                            sz.append(float(t["sz"]))
                            buy.append(t["side"] == "B")
                elif ch == "l2Book" and isinstance(d, dict) and d.get("coin") == "BTC":
                    lv = d.get("levels")
                    if lv and len(lv) == 2 and lv[0] and lv[1]:
                        bts.append(int(d["time"]) * MS)
                        bmid.append((float(lv[0][0]["px"]) + float(lv[1][0]["px"])) / 2)
    o = np.argsort(ts)
    return (
        np.array(ts)[o],
        np.array(px)[o],
        np.array(sz)[o],
        np.array(buy)[o],
        np.array(bts),
        np.array(bmid),
    )


def cloud_at(ts, sgn, notl, price, t_anchor, mid):
    hi = int(np.searchsorted(ts, t_anchor, "right"))
    lo = max(0, hi - N_TRADES)
    x1 = sgn[lo:hi] * np.log10(notl[lo:hi] + 1.0)
    x2 = np.exp(-(float(t_anchor) - ts[lo:hi].astype(float)) / (TAU_S * US))
    x3 = (price[lo:hi] - mid) / mid * 1e4
    return np.column_stack([x1, x2, x3])


def main():
    ts, px, sz, buy, bts, bmid = load_btc()
    sgn = np.where(buy, 1.0, -1.0)
    notl = px * sz
    # trade rate in a trailing 20s window at each trade -> pick low & high percentiles
    win_us = 20 * US
    lo_idx = np.searchsorted(ts, ts - win_us, "right")
    rate = np.arange(len(ts)) - lo_idx  # trades in trailing 20s
    valid = np.where(np.arange(len(ts)) > N_TRADES + 5)[0]
    rate_v = rate[valid]
    quiet = valid[np.argsort(rate_v)[int(0.05 * len(rate_v))]]
    busy = valid[np.argsort(rate_v)[int(0.98 * len(rate_v))]]

    fig = plt.figure(figsize=(9.5, 4.4))
    for k, (idx, name) in enumerate([(quiet, "quiet book"), (busy, "busy book")]):
        j = int(np.searchsorted(bts, ts[idx], "right")) - 1
        mid = float(bmid[j]) if j >= 0 else float(px[idx])
        c = cloud_at(ts, sgn, notl, px, int(ts[idx]), mid)
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.scatter(
            c[:, 0], c[:, 1], c[:, 2], c=c[:, 0], cmap="coolwarm", s=10, alpha=0.7
        )
        ax.set_xlabel("signed log notional", fontsize=8, labelpad=-2)
        ax.set_ylabel("recency", fontsize=8, labelpad=-2)
        ax.set_zlabel("signed dev (bps)", fontsize=8, labelpad=-2)
        ax.set_title(f"{name} ($n={c.shape[0]}$ trades)", fontsize=9)
        ax.tick_params(labelsize=6)
    fig.suptitle(
        r"$\mathrm{PD}_{\mathrm{flow}}$ point cloud: the notional$\times$"
        "deviation ridge that suppresses $H_1$",
        fontsize=10,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(FIG / "fig_flow_cloud.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_flow_cloud.png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    print("wrote fig_flow_cloud")


if __name__ == "__main__":
    sys.exit(main())
