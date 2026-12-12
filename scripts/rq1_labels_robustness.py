"""Label robustness: RQ1 under the materiality label alongside the event-time primary.

Pre-registered deviation D4 set event-time as the primary interpretation
of the Albers label. Would the conclusion flip under the materiality
reading used during development? This script answers that without new
computation: it reads the cached parquet, re-derives both labels on each
held-out test fold, and reports the DeLong test for both.

If both labels give a null DeLong test, the conclusion is robust to the
label choice — a stronger statement than the event-time result alone.

Reads `data/interim/rq1_hl/{coin}_*.parquet`. Output:
`docs/rq1_labels_robustness.csv`.
"""

from __future__ import annotations

import csv
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tda_reversals.analysis.statistical_tests import delong_test
from tda_reversals.backtest.maker_fill_l2 import (
    apply_albers_label,
    calibrate_label_delta,
)
from tda_reversals.features.preprocessing import PD_FEATURES, encode
from tda_reversals.features.preprocessing import median_matrix as mat
from tda_reversals.models.logreg import L1LogReg

CACHE = REPO / "data" / "interim" / "rq1_hl"
OUT_DIR = REPO / "docs"
US = 1_000_000


def fit_and_delong(train, test, feature_cols, label_col):
    base_cols = [c for c in feature_cols if c not in PD_FEATURES]
    pd_cols = [c for c in feature_cols if c in PD_FEATURES]

    yT = train[label_col].to_numpy().astype(np.int64)
    yE = test[label_col].to_numpy().astype(np.int64)
    if len(np.unique(yT)) < 2 or len(np.unique(yE)) < 2:
        return None
    Xtr_b, Xte_b = mat(train, base_cols), mat(test, base_cols)
    Xtr_c, Xte_c = mat(train, base_cols + pd_cols), mat(test, base_cols + pd_cols)
    m_b = L1LogReg(C=0.1).fit(Xtr_b, yT)
    m_c = L1LogReg(C=0.1).fit(Xtr_c, yT)
    p_b = m_b.predict_proba(Xte_b)
    p_c = m_c.predict_proba(Xte_c)
    auc_pd, auc_base, diff, p_delong = delong_test(yE, p_c, p_b)
    return {
        "auc_base": float(auc_base),
        "auc_pd": float(auc_pd),
        "delta": float(diff),
        "p_delong": float(p_delong),
        "rate_test": float(yE.mean()),
        "n_test": len(yE),
    }


def analyze_coin(coin: str) -> list[dict] | None:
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
    tags = sorted(data["day_tag"].unique().to_list())
    n_train_days = max(1, round(len(tags) * 0.6))
    train_raw = data.filter(pl.col("day_tag").is_in(tags[:n_train_days]))
    test_raw = data.filter(pl.col("day_tag").is_in(tags[n_train_days:]))

    # materiality label: calibrate delta on train fills, apply to both
    delta = calibrate_label_delta(train_raw, target_rate=0.15)
    train_mat = apply_albers_label(train_raw, delta)
    test_mat = apply_albers_label(test_raw, delta)

    data_enc, feature_cols = encode(data)
    train_enc = data_enc.filter(pl.col("day_tag").is_in(tags[:n_train_days]))
    test_enc = data_enc.filter(pl.col("day_tag").is_in(tags[n_train_days:]))
    train_enc = train_enc.with_columns(train_mat["label"].alias("label"))
    test_enc = test_enc.with_columns(test_mat["label"].alias("label"))

    out = []
    for label_col in ("label_eventtime", "label"):
        sub_tr = train_enc.filter(pl.col(label_col).is_not_null())
        sub_te = test_enc.filter(pl.col(label_col).is_not_null())
        r = fit_and_delong(sub_tr, sub_te, feature_cols, label_col)
        if r is None:
            continue
        r["coin"] = coin
        r["label_type"] = (
            "event_time" if label_col == "label_eventtime" else "materiality"
        )
        r["delta_bps_train_calibrated"] = (
            float(delta) if label_col == "label" else float("nan")
        )
        out.append(r)
    return out


def main() -> int:
    print(
        "RQ1 label-robustness: event-time (primary) vs materiality (secondary)\n",
        flush=True,
    )
    all_rows: list[dict] = []
    for coin in ("BTC", "ETH", "SOL", "ORDI", "TIA"):
        try:
            rows = analyze_coin(coin)
        except Exception as e:
            print(f"  {coin}: skipped ({e})", flush=True)
            continue
        if rows is None:
            print(f"  {coin}: no cache yet", flush=True)
            continue
        all_rows.extend(rows)
        for r in rows:
            tag = (
                "δ*=" + f"{r['delta_bps_train_calibrated']:.1f}bps"
                if r["label_type"] == "materiality"
                else ""
            )
            print(
                f"  {coin}  {r['label_type']:11s}  n_test={r['n_test']:>6,}  "
                f"rate={r['rate_test']:.3f}  AUC base={r['auc_base']:.4f}  "
                f"+PD={r['auc_pd']:.4f}  Δ={r['delta']:+.4f}  "
                f"p={r['p_delong']:.3f}  {tag}",
                flush=True,
            )

    if all_rows:
        with (OUT_DIR / "rq1_labels_robustness.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            for r in all_rows:
                w.writerow(r)
        print(f"\nwrote {OUT_DIR / 'rq1_labels_robustness.csv'}", flush=True)
    print("LABELS ROBUSTNESS COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
