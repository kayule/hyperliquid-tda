"""C-sensitivity check for the registered RQ1.

The L1 regularization strength C=0.1 was fixed across the registered
RQ1 evaluation. Would a different C have produced a positive result?
This script re-runs the registered DeLong test on the cached per-day
parquet for C in a grid {0.01, 0.03, 0.1, 0.3, 1.0, 3.0}, reporting
AUC(baseline), AUC(baseline+PD), Δ, and DeLong p for each C and each
symbol. If the verdict is invariant across the grid, the choice of C is
not a degree of freedom that could have flipped the conclusion.

Reads `data/interim/rq1_hl/{coin}_*.parquet`. Output:
`docs/rq1_c_sensitivity.csv`.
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
from tda_reversals.features.preprocessing import PD_FEATURES, encode
from tda_reversals.features.preprocessing import median_matrix as mat
from tda_reversals.models.logreg import L1LogReg

CACHE = REPO / "data" / "interim" / "rq1_hl"
OUT = REPO / "docs"
US = 1_000_000

C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)


def main() -> int:
    rows = []
    for coin in ("BTC", "ETH", "SOL", "ORDI", "TIA"):
        files = sorted(CACHE.glob(f"{coin}_*.parquet"))
        if not files:
            print(f"{coin}: no cache, skipped")
            continue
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
        Xtr_b, Xte_b = mat(train, base), mat(test, base)
        Xtr_c, Xte_c = mat(train, base + pd_c), mat(test, base + pd_c)

        print(f"\n=== {coin} (n_train={len(yT):,}, n_test={len(yE):,}) ===")
        print(
            f"{'C':>7s}  {'auc_base':>9s}  {'auc_pd':>9s}  {'delta':>8s}  "
            f"{'delong_p':>9s}"
        )
        for C in C_GRID:
            m_b = L1LogReg(C=C).fit(Xtr_b, yT)
            m_c = L1LogReg(C=C).fit(Xtr_c, yT)
            p_b = m_b.predict_proba(Xte_b)
            p_c = m_c.predict_proba(Xte_c)
            auc_pd, auc_b, diff, p = delong_test(yE, p_c, p_b)
            print(f"{C:7.3f}  {auc_b:9.4f}  {auc_pd:9.4f}  {diff:+8.4f}  {p:9.4f}")
            rows.append(
                {
                    "coin": coin,
                    "C": C,
                    "n_test": len(yE),
                    "auc_base": float(auc_b),
                    "auc_pd": float(auc_pd),
                    "delta": float(diff),
                    "delong_p": float(p),
                }
            )

    if rows:
        with (OUT / "rq1_c_sensitivity.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"\nwrote {OUT / 'rq1_c_sensitivity.csv'}")
    print("C-SENSITIVITY COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
