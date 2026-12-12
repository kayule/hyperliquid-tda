"""5-symbol headline figure: Δ AUC ± SE with the MDE band overlaid.

A single visual that conveys the full cross-asset registered RQ1
result. Runs over whatever symbols have parquet caches in
data/interim/rq1_hl/.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "paper" / "figures"
sys.path.insert(0, str(REPO / "src"))

from scipy.stats import norm

from tda_reversals.analysis.statistical_tests import (
    _fast_delong_components,
)
from tda_reversals.features.preprocessing import PD_FEATURES, encode
from tda_reversals.features.preprocessing import median_matrix as mat
from tda_reversals.models.logreg import L1LogReg

CACHE = REPO / "data" / "interim" / "rq1_hl"
US = 1_000_000


def measure(coin):
    files = sorted(CACHE.glob(f"{coin}_*.parquet"))
    if not files:
        return None
    data = pl.concat([pl.read_parquet(f) for f in files], how="vertical")
    data = data.with_columns(
        pl.col("timestamp")
        .map_elements(
            lambda t: datetime.fromtimestamp(t / US, tz=UTC).strftime("%Y%m%d"),
            return_dtype=pl.Utf8,
        )
        .alias("day_tag")
    )
    data, fc = encode(data)
    labeled = data.filter(pl.col("label_eventtime").is_not_null())
    tags = sorted(labeled["day_tag"].unique().to_list())
    nT = max(1, round(len(tags) * 0.6))
    train = labeled.filter(pl.col("day_tag").is_in(tags[:nT]))
    test = labeled.filter(pl.col("day_tag").is_in(tags[nT:]))
    base = [c for c in fc if c not in PD_FEATURES]
    pd_c = [c for c in fc if c in PD_FEATURES]

    yT = train["label_eventtime"].to_numpy().astype(np.int64)
    yE = test["label_eventtime"].to_numpy().astype(np.int64)
    if len(np.unique(yT)) < 2 or len(np.unique(yE)) < 2:
        return None

    Xtr_b, Xte_b = mat(train, base), mat(test, base)
    Xtr_c, Xte_c = mat(train, base + pd_c), mat(test, base + pd_c)
    m_b = L1LogReg(C=0.1).fit(Xtr_b, yT)
    m_c = L1LogReg(C=0.1).fit(Xtr_c, yT)
    p_b = m_b.predict_proba(Xte_b)
    p_c = m_c.predict_proba(Xte_c)
    auc_c, v10c, v01c = _fast_delong_components(yE, p_c)
    auc_b, v10b, v01b = _fast_delong_components(yE, p_b)
    n_pos, n_neg = len(v10c), len(v01c)
    s_aa = np.var(v10c, ddof=1) / n_pos + np.var(v01c, ddof=1) / n_neg
    s_bb = np.var(v10b, ddof=1) / n_pos + np.var(v01b, ddof=1) / n_neg
    s_ab = (
        np.cov(v10c, v10b, ddof=1)[0, 1] / n_pos
        + np.cov(v01c, v01b, ddof=1)[0, 1] / n_neg
    )
    se = float(np.sqrt(max(s_aa + s_bb - 2 * s_ab, 1e-18)))
    delta = float(auc_c - auc_b)
    z_a = norm.ppf(0.975)
    z_b = norm.ppf(0.80)
    mde80 = (z_a + z_b) * se
    return {
        "coin": coin,
        "n_test": len(yE),
        "rate": float(yE.mean()),
        "auc_base": float(auc_b),
        "auc_pd": float(auc_c),
        "delta": delta,
        "se": se,
        "mde80": float(mde80),
    }


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 130,
        }
    )
    rows = []
    for coin in ("BTC", "ETH", "SOL", "ORDI", "TIA"):
        r = measure(coin)
        if r is not None:
            rows.append(r)
            print(
                f"{coin}: delta={r['delta']:+.4f} SE={r['se']:.4f} "
                f"MDE80={r['mde80']:+.4f}"
            )

    if len(rows) < 2:
        print("not enough symbols to plot")
        return 1

    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    xs = np.arange(len(rows))
    deltas = np.array([r["delta"] for r in rows]) * 1000
    ses = np.array([r["se"] for r in rows]) * 1000
    mdes = np.array([r["mde80"] for r in rows]) * 1000

    # MDE band
    ax.axhspan(
        -max(mdes),
        max(mdes),
        color="#fff2e0",
        zorder=0,
        alpha=0.7,
        label="$\\pm$ MDE$_{0.80}$ envelope",
    )
    ax.axhline(0, color="gray", lw=0.8, zorder=1)

    # observed delta ± 1.96 SE (~ 95% CI for the delta)
    ci = 1.96 * ses
    ax.errorbar(
        xs,
        deltas,
        yerr=ci,
        fmt="o",
        color="C0",
        markersize=7,
        capsize=4,
        lw=1.2,
        label="observed $\\Delta$AUC $\\pm$ 1.96 SE",
    )

    # per-symbol MDE markers
    for i, m in enumerate(mdes):
        ax.plot([i - 0.2, i + 0.2], [m, m], color="C3", lw=1.4, alpha=0.6)
        ax.plot([i - 0.2, i + 0.2], [-m, -m], color="C3", lw=1.4, alpha=0.6)

    ax.set_xticks(xs)
    ax.set_xticklabels([r["coin"] for r in rows])
    ax.set_ylabel("$\\Delta$AUC (milli-AUC = $10^{-3}$)")
    ax.set_title("Cross-asset registered RQ$_1$: $\\Delta$AUC vs MDE$_{0.80}$")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25, lw=0.4)

    fig.tight_layout()
    fig.savefig(FIG / "fig_headline.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_headline.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_headline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
