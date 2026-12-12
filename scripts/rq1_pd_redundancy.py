"""Operationalize "PD features are linearly redundant with the baseline".

The question: the registered DeLong test says baseline+PD does not
beat baseline. We have argued, but not directly shown, that the
information PD carries is already encoded in the baseline. This script
shows it directly: for each PD scalar, regress it on the baseline
feature matrix and report the held-out R^2.

Reading:
- R^2 close to 1 -> the PD scalar is (a linear combination of) baseline
  features. Adding it to the baseline cannot add discriminative power
  to a linear model. Direct mechanistic explanation of the DeLong null
  for that feature.
- R^2 substantially below 1 -> the feature carries information
  orthogonal to the baseline. If that feature also fails the DeLong
  test, the conclusion is stronger: the information is genuinely
  uninformative for the label, not just redundant.

In particular this resolves the apparent puzzle of `flow_h0_total`,
which survives BH-FDR per-feature significance but does not lift the
DeLong AUC: if its R^2 on the baseline is high, the redundancy is
established, not asserted.

Output: docs/rq1_pd_redundancy.csv with per-coin per-PD-feature R^2,
plus a print summary.
"""

from __future__ import annotations

import csv
import sys
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from sklearn.linear_model import Ridge

from tda_reversals.features.preprocessing import PD_FEATURES, encode
from tda_reversals.features.preprocessing import median_matrix as mat

CACHE = REPO / "data" / "interim" / "rq1_hl"
OUT = REPO / "docs"
US = 1_000_000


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
        base_cols = [c for c in fc if c not in PD_FEATURES]
        pd_cols = [c for c in fc if c in PD_FEATURES]

        Xtr_b = mat(train, base_cols)
        Xte_b = mat(test, base_cols)

        print(f"\n=== {coin} ===")
        print(f"{'PD feature':<22s}  {'train R^2':>10s}  {'test R^2':>10s}")
        for pdf in pd_cols:
            ytr = mat(train, [pdf]).ravel()
            yte = mat(test, [pdf]).ravel()
            # standardize y so R^2 is in a comparable scale
            r = Ridge(alpha=1.0).fit(Xtr_b, ytr)
            yhat_tr = r.predict(Xtr_b)
            yhat_te = r.predict(Xte_b)

            def _r2(y, yhat):
                ss_res = float(((y - yhat) ** 2).sum())
                ss_tot = float(((y - y.mean()) ** 2).sum())
                return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

            r2_tr = _r2(ytr, yhat_tr)
            r2_te = _r2(yte, yhat_te)
            print(f"  {pdf:<20s}  {r2_tr:>10.4f}  {r2_te:>10.4f}")
            rows.append(
                {
                    "coin": coin,
                    "pd_feature": pdf,
                    "n_train": len(ytr),
                    "n_test": len(yte),
                    "r2_train": r2_tr,
                    "r2_test": r2_te,
                }
            )

    if rows:
        with (OUT / "rq1_pd_redundancy.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"\nwrote {OUT / 'rq1_pd_redundancy.csv'}")
    print("REDUNDANCY ANALYSIS COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
