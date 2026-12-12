"""fig_betti_dynamics: Betti numbers of the PDflow cloud over time.

Rolling PDflow persistence over a ~15-min BTC window: number of H0 components
and H1 loops (Betti_0, Betti_1 at the frozen VR scale), plus the longest H1
bar, alongside the mid price. Illustrates that H1 is chronically low (the
paper's H1-null finding, visualized as a time series) while H0 clustering
structure varies with activity.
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
import ripser

REPO = Path(__file__).resolve().parents[1]
AEGIS = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)
FIG = REPO / "paper" / "figures"
N_TRADES, TAU_S, US, MS = 200, 2.0, 1_000_000, 1000
STEP_S, SPAN_MIN = 5, 15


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
    if hi - lo < 3 or mid <= 0:
        return np.empty((0, 3))
    x1 = sgn[lo:hi] * np.log10(notl[lo:hi] + 1.0)
    x2 = np.exp(-(float(t_anchor) - ts[lo:hi].astype(float)) / (TAU_S * US))
    x3 = (price[lo:hi] - mid) / mid * 1e4
    c = np.column_stack([x1, x2, x3])
    return (c - c.mean(0)) / np.where(c.std(0) > 0, c.std(0), 1.0)


def main():
    ts, px, sz, buy, bts, bmid = load_btc()
    sgn = np.where(buy, 1.0, -1.0)
    notl = px * sz
    t0 = ts[N_TRADES + 50]
    anchors = np.arange(t0, t0 + SPAN_MIN * 60 * US, STEP_S * US)
    tt, b0, b1, h1max, mids = [], [], [], [], []
    for a in anchors:
        j = int(np.searchsorted(bts, a, "right")) - 1
        mid = float(bmid[j]) if j >= 0 else 0.0
        c = cloud_at(ts, sgn, notl, px, int(a), mid)
        if c.shape[0] < 3:
            continue
        dg = ripser.ripser(c, maxdim=1)["dgms"]
        eps = 0.5 * np.median(dg[0][:, 1][np.isfinite(dg[0][:, 1])])  # frozen-ish scale
        b0.append(int(np.sum((dg[0][:, 0] <= eps) & (dg[0][:, 1] > eps))) + 1)
        h1 = dg[1]
        life = h1[:, 1] - h1[:, 0]
        b1.append(int(np.sum((h1[:, 0] <= eps) & (h1[:, 1] > eps))))
        h1max.append(float(life.max()) if life.size else 0.0)
        mids.append(mid)
        tt.append((a - t0) / 1e6 / 60)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.5, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    ax1.plot(tt, b0, color="C0", lw=1.1, label=r"$\beta_0$ (components)")
    ax1b = ax1.twinx()
    ax1b.plot(tt, b1, color="C3", lw=1.1, label=r"$\beta_1$ (loops)")
    ax1b.plot(tt, h1max, color="C1", lw=0.9, ls="--", label=r"longest $H_1$ bar")
    ax1.set_ylabel(r"$\beta_0$", color="C0")
    ax1b.set_ylabel(r"$\beta_1$ / $H_1$ bar")
    l1, la1 = ax1.get_legend_handles_labels()
    l2, la2 = ax1b.get_legend_handles_labels()
    ax1.legend(l1 + l2, la1 + la2, loc="upper right", fontsize=7)
    ax1.set_title(
        r"$\mathrm{PD}_{\mathrm{flow}}$ Betti dynamics (BTC, 15-min window): "
        r"$\beta_1$ stays $\approx 0$ while $\beta_0$ tracks activity",
        fontsize=10,
    )
    ax2.plot(tt, mids, color="gray", lw=0.9)
    ax2.set_ylabel("mid")
    ax2.set_xlabel("minutes")
    fig.tight_layout()
    fig.savefig(FIG / "fig_betti_dynamics.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_betti_dynamics.png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    print(
        f"wrote fig_betti_dynamics ({len(tt)} steps, median beta1={np.median(b1):.1f})"
    )


if __name__ == "__main__":
    sys.exit(main())
