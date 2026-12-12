"""fig_pd_heatmap: correlation of the 7 PD scalars with the baseline features.

Visualizes the redundancy that Appendix B quantifies as ridge R^2: for each of
the seven PD scalars that enter the DeLong test, the Pearson correlation with
each baseline microstructure feature (pooled over the BTC test fold). Baseline
features are ordered and trimmed to those most correlated with any PD scalar,
so the heatmap is readable; the point is that the PD scalars are substantially
spanned by ordinary microstructure features (warm cells).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from tda_reversals.features.preprocessing import PD_FEATURES, encode

CACHE = REPO / "data" / "interim" / "rq1_hl"
FIG = REPO / "paper" / "figures"
TAGS = ["20260601", "20260602", "20260603", "20260604", "20260605", "20260606"]
PRETTY = {
    "book_h0_max": r"book $H_0$ max",
    "book_h0_total": r"book $H_0$ total",
    "book_h0_entropy": r"book $H_0$ ent",
    "book_h1_max": r"book $H_1$ max",
    "flow_h0_max": r"flow $H_0$ max",
    "flow_h0_total": r"flow $H_0$ total",
    "flow_h0_entropy": r"flow $H_0$ ent",
}


def main(coin="BTC", top=18):
    frames = [pl.read_parquet(CACHE / f"{coin}_{t}.parquet") for t in TAGS]
    data = pl.concat(frames, how="vertical")
    data, feat_cols = encode(data)
    base = [c for c in feat_cols if c not in PD_FEATURES]
    pdc = [c for c in PD_FEATURES if c in feat_cols]
    X = data.select(base + pdc).to_numpy().astype(float)
    X = np.where(np.isnan(X), np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0), X)
    nb = len(base)
    C = np.corrcoef(X.T)
    corr = C[nb:, :nb]  # (7 PD, nb base)
    corr = np.nan_to_num(corr)
    # keep the `top` baseline features with the largest max |corr| to any PD scalar
    order = np.argsort(-np.max(np.abs(corr), axis=0))[:top]
    order = order[np.argsort([base[i] for i in order])]
    M = corr[:, order]

    fig, ax = plt.subplots(figsize=(11, 4.2))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks(range(len(pdc)))
    ax.set_yticklabels([PRETTY.get(c, c) for c in pdc], fontsize=8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(
        [base[i].replace("_", " ") for i in order], rotation=60, ha="right", fontsize=7
    )
    fig.colorbar(im, ax=ax, label="Pearson $r$", shrink=0.8)
    ax.set_title(
        f"{coin}: PD scalars vs. baseline microstructure features "
        "(redundancy quantified in Appendix B as $R^2$)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(FIG / "fig_pd_heatmap.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_pd_heatmap.png", bbox_inches="tight", dpi=140)
    plt.close(fig)
    print("wrote fig_pd_heatmap")


if __name__ == "__main__":
    sys.exit(main())
