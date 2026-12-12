"""Generate the publication figures from cached results.

Outputs (PDF + PNG, embedded fonts) into paper/figures/:
  fig_pd_examples.{pdf,png}     - sample PD_book diagrams (reversal vs not)
  fig_roc.{pdf,png}             - ROC overlay baseline vs baseline+PD
  fig_mde.{pdf,png}             - power curve + observed Δ vs MDE

All figures use a single matplotlib style and reference per-symbol
cached parquet outputs from the RQ1-HL pipeline.
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from scipy.stats import norm

from tda_reversals.analysis.statistical_tests import delong_test
from tda_reversals.data.aegis_loader import AegisLoader
from tda_reversals.features.preprocessing import PD_FEATURES, encode
from tda_reversals.features.preprocessing import median_matrix as mat
from tda_reversals.models.logreg import L1LogReg
from tda_reversals.tda.constructions import (
    PDBookConstruction,
    _vr_persistence,
)

CACHE = REPO / "data" / "interim" / "rq1_hl"
FIG = REPO / "paper" / "figures"
AEGIS = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)


plt.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 130,
    }
)


def _load_coin(coin: str):
    files = sorted(CACHE.glob(f"{coin}_*.parquet"))
    return (
        pl.concat([pl.read_parquet(f) for f in files], how="vertical")
        if files
        else None
    )


def _fit_split(data: pl.DataFrame):
    data = data.with_columns(
        pl.col("timestamp")
        .map_elements(
            lambda t: datetime.fromtimestamp(t / 1_000_000, tz=UTC).strftime("%Y%m%d"),
            return_dtype=pl.Utf8,
        )
        .alias("day_tag")
    )
    data, feature_cols = encode(data)
    labeled = data.filter(pl.col("label_eventtime").is_not_null())
    tags = sorted(labeled["day_tag"].unique().to_list())
    nT = max(1, round(len(tags) * 0.6))
    return labeled, feature_cols, tags[:nT], tags[nT:]


def _models(train, test, feature_cols, label_col="label_eventtime"):
    base = [c for c in feature_cols if c not in PD_FEATURES]
    pd_c = [c for c in feature_cols if c in PD_FEATURES]

    yT = train[label_col].to_numpy().astype(np.int64)
    yE = test[label_col].to_numpy().astype(np.int64)
    Xtr_b, Xte_b = mat(train, base), mat(test, base)
    Xtr_c, Xte_c = mat(train, base + pd_c), mat(test, base + pd_c)
    m_b = L1LogReg(C=0.1).fit(Xtr_b, yT)
    m_c = L1LogReg(C=0.1).fit(Xtr_c, yT)
    return yE, m_b.predict_proba(Xte_b), m_c.predict_proba(Xte_c)


# ---------- figure 1: persistence diagram examples ----------


def fig_pd_examples():
    """Plot sample PD_book diagrams on each side of the event-time label.

    One anchor per class makes the topology concrete to the reader.
    """
    loader = AegisLoader(root=AEGIS)
    files = loader.day_files("20260601", "20260601")
    snaps = loader.load_book_snapshots(files, "BTC")
    if len(snaps) < 1000:
        print("fig_pd_examples skipped: insufficient HL snapshots")
        return

    # find two snapshots with sharp opposite mid moves over 5s (proxy for
    # the reversal/non-reversal asymmetry — purely illustrative; the real
    # label is in the cached parquet but mapping back to a snapshot index
    # is fragile, so we use the move-magnitude pair instead).
    mid = (snaps.bid_px[:, 0] + snaps.ask_px[:, 0]) / 2.0
    fwd_idx = np.minimum(np.arange(len(mid)) + 50, len(mid) - 1)
    move = np.abs(mid[fwd_idx] / mid - 1) * 1e4
    move[~np.isfinite(move)] = 0
    sorted_idx = np.argsort(move)
    quiet_i = int(sorted_idx[len(sorted_idx) // 4])
    busy_i = int(sorted_idx[-len(sorted_idx) // 200])

    book = PDBookConstruction(depth_levels=20)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    for ax, idx, label in zip(axes, (quiet_i, busy_i), ("quiet book", "busy book")):
        df = snaps.book_levels_df(idx)
        m = float(mid[idx])
        cloud = book.cloud(df, m)
        pd = _vr_persistence(cloud, (0, 1), None)
        h0 = pd[pd[:, 0] == 0]
        h1 = pd[pd[:, 0] == 1]
        ax.scatter(
            h0[:, 1],
            h0[:, 2],
            s=22,
            label=f"$H_0$ (n={len(h0)})",
            facecolors="none",
            edgecolors="C0",
            linewidth=1.0,
        )
        ax.scatter(
            h1[:, 1],
            h1[:, 2],
            s=22,
            label=f"$H_1$ (n={len(h1)})",
            facecolors="none",
            edgecolors="C3",
            linewidth=1.0,
            marker="s",
        )
        lo = float(np.min(pd[:, 1])) if len(pd) else 0.0
        hi = float(np.max(pd[:, 2])) if len(pd) else 1.0
        ax.plot([lo, hi], [lo, hi], "k-", lw=0.6, alpha=0.5)
        ax.set_xlabel("birth")
        ax.set_ylabel("death")
        ax.set_title(f"BTC — {label} ({move[idx]:.1f} bps forward move)")
        ax.legend(loc="lower right")
    fig.suptitle(
        "Vietoris–Rips persistence on PD$_\\mathrm{book}$ (20 levels per side)", y=1.02
    )
    fig.tight_layout()
    fig.savefig(FIG / "fig_pd_examples.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_pd_examples.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_pd_examples")


# ---------- figure 2: ROC overlay ----------


def fig_roc():
    from sklearn.metrics import roc_curve

    coins = ("BTC", "ETH", "SOL", "ORDI", "TIA")
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6))
    axes = axes.ravel()
    for ax, coin in zip(axes, coins):
        data = _load_coin(coin)
        if data is None:
            ax.text(0.5, 0.5, f"{coin} cache missing", ha="center")
            continue
        labeled, feature_cols, train_tags, test_tags = _fit_split(data)
        train = labeled.filter(pl.col("day_tag").is_in(train_tags))
        test = labeled.filter(pl.col("day_tag").is_in(test_tags))
        yE, p_b, p_c = _models(train, test, feature_cols)
        auc_c, auc_b, diff, p = delong_test(yE, p_c, p_b)
        fpr_b, tpr_b, _ = roc_curve(yE, p_b)
        fpr_c, tpr_c, _ = roc_curve(yE, p_c)
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=0.6)
        ax.plot(fpr_b, tpr_b, color="C0", lw=1.2, label=f"baseline (AUC {auc_b:.3f})")
        ax.plot(
            fpr_c, tpr_c, color="C3", lw=1.2, label=f"baseline + PD (AUC {auc_c:.3f})"
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.set_title(f"{coin}: $\\Delta$AUC = {diff:+.4f}  (DeLong $p$ = {p:.2f})")
        ax.legend(loc="lower right", fontsize=7)
    axes[-1].axis("off")  # 6th cell unused (5 symbols)
    fig.suptitle("ROC: event-time reversal label, held-out 2-day test fold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG / "fig_roc.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_roc.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_roc")


# ---------- figure 3: power / MDE ----------


def fig_mde():
    summary = pl.read_csv(REPO / "docs" / "rq1_power_analysis.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    deltas = np.linspace(-0.005, 0.030, 200)
    for coin, color, marker in [("BTC", "C0", "o"), ("ETH", "C3", "s")]:
        row = summary.filter(pl.col("coin") == coin)
        if not len(row):
            continue
        se = float(row["se_delta"][0])
        d_obs = float(row["delta_observed"][0])
        mde80 = float(row["mde_alpha05_power80"][0])
        # power curve
        z_a = norm.ppf(0.975)
        power = norm.sf(z_a - deltas / se) + norm.cdf(-z_a - deltas / se)
        ax.plot(
            deltas * 1000,
            power,
            color=color,
            lw=1.3,
            label=f"{coin}  (MDE$_{{0.80}}$ = {mde80 * 1000:+.1f} milli-AUC)",
        )
        # observed delta + MDE markers
        ax.axvline(d_obs * 1000, ls=":", color=color, alpha=0.7)
        ax.axvline(mde80 * 1000, ls="--", color=color, alpha=0.4)
        ax.scatter(
            [d_obs * 1000],
            [norm.sf(z_a - d_obs / se) + norm.cdf(-z_a - d_obs / se)],
            color=color,
            marker=marker,
            s=40,
            zorder=5,
            label=f"observed $\\Delta$ = {d_obs * 1000:+.1f} milli-AUC",
        )
    ax.axhline(0.80, ls="-", color="gray", lw=0.6, alpha=0.5)
    ax.set_xlabel("$\\Delta$AUC (milli-AUC = $10^{-3}$)")
    ax.set_ylabel("statistical power")
    ax.set_title("Registered RQ$_1$ DeLong test — power against AUC lifts")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=7.5)
    ax.grid(alpha=0.25, lw=0.4)
    fig.tight_layout()
    fig.savefig(FIG / "fig_mde.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_mde.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_mde")


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_pd_examples()
    fig_roc()
    fig_mde()
    print("FIGURES COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
