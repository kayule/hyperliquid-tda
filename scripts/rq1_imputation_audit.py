"""Compare historical test-frame imputation with train-fitted medians.

Uses the included six-day cache, fixed seed and registered C=0.1. Outputs are
post-publication sensitivity checks, not replacements for the saved results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tda_reversals.analysis.statistical_tests import delong_test
from tda_reversals.features.preprocessing import (
    PD_FEATURES,
    encode,
    train_test_matrices,
)
from tda_reversals.models.logreg import L1LogReg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=REPO / "results" / "imputation_audit.csv"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rows = []
    inputs = {}
    for coin in ("BTC", "ETH", "SOL", "ORDI", "TIA"):
        tags = [f"202606{day:02d}" for day in range(1, 7)]
        frames = []
        for tag in tags:
            path = REPO / "data" / "interim" / "rq1_hl" / f"{coin}_{tag}.parquet"
            inputs[path.relative_to(REPO).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            frames.append(
                pl.read_parquet(path).with_columns(pl.lit(tag).alias("day_tag"))
            )
        data, cols = encode(pl.concat(frames))
        labeled = data.filter(pl.col("label_eventtime").is_not_null())
        train = labeled.filter(pl.col("day_tag").is_in(tags[:4]))
        test = labeled.filter(pl.col("day_tag").is_in(tags[4:]))
        base = [c for c in cols if c not in PD_FEATURES]
        combined = base + [c for c in cols if c in PD_FEATURES]
        yt = train["label_eventtime"].to_numpy().astype(int)
        ye = test["label_eventtime"].to_numpy().astype(int)
        for mode in ("historical", "train"):
            predictions = []
            for names in (base, combined):
                xt, xe = train_test_matrices(train, test, names, mode=mode)
                model = L1LogReg(C=0.1, random_state=args.seed).fit(xt, yt)
                predictions.append(model.predict_proba(xe))
            auc_pd, auc_base, delta, p = delong_test(ye, predictions[1], predictions[0])
            row = dict(
                coin=coin,
                imputation=mode,
                seed=args.seed,
                n_train=len(yt),
                n_test=len(ye),
                test_nan_cells=int(np.isnan(test.select(combined).to_numpy()).sum()),
                auc_baseline=auc_base,
                auc_baseline_pd=auc_pd,
                delta=delta,
                delong_p=p,
            )
            rows.append(row)
            print(f"{coin} {mode}: delta={delta:+.8f} p={p:.8f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "kind": "post-publication imputation sensitivity",
        "seed": args.seed,
        "C": 0.1,
        "train_days": tags[:4],
        "test_days": tags[4:],
        "inputs_sha256": inputs,
        "environment": {
            name: version(name) for name in ("numpy", "polars", "scipy", "scikit-learn")
        },
        "source_sha256": {
            path.relative_to(REPO).as_posix(): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in [
                Path(__file__),
                REPO / "src/tda_reversals/models/logreg.py",
                REPO / "src/tda_reversals/features/preprocessing.py",
                REPO / "src/tda_reversals/analysis/statistical_tests.py",
            ]
        },
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
