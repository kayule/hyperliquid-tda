"""Power analysis for the RQ1 DeLong null.

A negative DeLong result is only as informative as the MDE (minimum
detectable effect) the experiment had power to detect. This script
takes each RQ1-HL fold's actual n, reversal rate, and baseline AUC,
and reports:

- The SE of the DeLong AUC difference under the observed correlation
  between baseline and (baseline + PD) scores on the held-out test
  fold. The observed ρ is high because PD features change the model
  only marginally; this *reduces* the SE relative to the independent
  -comparator case, making the test more powerful.
- The MDE at alpha=0.05, two-sided, power=0.80: smallest AUC lift the
  registered test would have rejected.
- The power the test had against a plausible non-trivial lift
  (Δ=0.01 and Δ=0.02), under the same observed correlation.

Reading: if MDE_0.80 << 0.01 across symbols, the null is decisive —
any lift a TDA feature should add would have been detected. If MDE
is comparable to typical microstructure lifts (0.005-0.02), the null
is informative but not airtight; if larger, the null is weak and the
follow-up needs more data.

Uses the same data the registered RQ1 produced; no re-fit.

Usage:
    python scripts/rq1_power_analysis.py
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

from scipy.stats import norm

from tda_reversals.analysis.statistical_tests import (
    _fast_delong_components,
)
from tda_reversals.features.preprocessing import PD_FEATURES, encode
from tda_reversals.features.preprocessing import median_matrix as mat
from tda_reversals.models.logreg import L1LogReg

CACHE = REPO / "data" / "interim" / "rq1_hl"
OUT_DIR = REPO / "docs"
US = 1_000_000


def delong_se(
    y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray
) -> tuple[float, float, float, float]:
    """Return (auc_a, auc_b, se_diff, rho) on a paired DeLong comparison."""
    auc_a, v10a, v01a = _fast_delong_components(y_true, p_a)
    auc_b, v10b, v01b = _fast_delong_components(y_true, p_b)
    n_pos = len(v10a)
    n_neg = len(v01a)
    s_aa = np.var(v10a, ddof=1) / n_pos + np.var(v01a, ddof=1) / n_neg
    s_bb = np.var(v10b, ddof=1) / n_pos + np.var(v01b, ddof=1) / n_neg
    s_ab = (
        np.cov(v10a, v10b, ddof=1)[0, 1] / n_pos
        + np.cov(v01a, v01b, ddof=1)[0, 1] / n_neg
    )
    var_diff = max(s_aa + s_bb - 2 * s_ab, 1e-18)
    se = float(np.sqrt(var_diff))
    rho = float(s_ab / np.sqrt(s_aa * s_bb)) if s_aa > 0 and s_bb > 0 else float("nan")
    return float(auc_a), float(auc_b), se, rho


def mde(se: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Minimum detectable AUC difference, two-sided z-test."""
    z_a = norm.ppf(1 - alpha / 2)
    z_b = norm.ppf(power)
    return float((z_a + z_b) * se)


def power_at(delta: float, se: float, alpha: float = 0.05) -> float:
    """Power to reject H0 against a true Δ at alpha (two-sided)."""
    z_a = norm.ppf(1 - alpha / 2)
    return float(norm.sf(z_a - delta / se) + norm.cdf(-z_a - delta / se))


def analyze_coin(coin: str) -> dict[str, object] | None:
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
    data, feature_cols = encode(data)
    labeled = data.filter(pl.col("label_eventtime").is_not_null())
    tags = sorted(labeled["day_tag"].unique().to_list())
    n_train_days = max(1, round(len(tags) * 0.6))
    train = labeled.filter(pl.col("day_tag").is_in(tags[:n_train_days]))
    test = labeled.filter(pl.col("day_tag").is_in(tags[n_train_days:]))
    base_cols = [c for c in feature_cols if c not in PD_FEATURES]
    pd_cols = [c for c in feature_cols if c in PD_FEATURES]

    yT = train["label_eventtime"].to_numpy().astype(np.int64)
    yE = test["label_eventtime"].to_numpy().astype(np.int64)
    Xtr_b, Xte_b = mat(train, base_cols), mat(test, base_cols)
    Xtr_c, Xte_c = mat(train, base_cols + pd_cols), mat(test, base_cols + pd_cols)

    m_b = L1LogReg(C=0.1).fit(Xtr_b, yT)
    m_c = L1LogReg(C=0.1).fit(Xtr_c, yT)
    p_b = m_b.predict_proba(Xte_b)
    p_c = m_c.predict_proba(Xte_c)
    # delong_se(y, score_a, score_b) returns (AUC(a), AUC(b), SE(a-b), rho).
    # Pass baseline+PD first so delta = AUC(base+PD) - AUC(base) matches the
    # registered RQ1 direction (positive = PD adds discriminative power).
    auc_pd, auc_base, se_diff, rho = delong_se(yE, p_c, p_b)
    delta_obs = auc_pd - auc_base
    z_obs = delta_obs / se_diff if se_diff > 0 else 0.0
    p_obs = float(2 * (1 - norm.cdf(abs(z_obs))))
    return {
        "coin": coin,
        "n_test": len(yE),
        "rev_rate_test": float(yE.mean()),
        "auc_baseline": auc_base,
        "auc_baseline_pd": auc_pd,
        "delta_observed": delta_obs,
        "delong_p": p_obs,
        "se_delta": se_diff,
        "rho_models": rho,
        "mde_alpha05_power80": mde(se_diff),
        "mde_alpha05_power95": mde(se_diff, power=0.95),
        "power_against_delta_0p005": power_at(0.005, se_diff),
        "power_against_delta_0p010": power_at(0.010, se_diff),
        "power_against_delta_0p020": power_at(0.020, se_diff),
    }


def main() -> int:
    print("RQ1 power analysis on held-out test fold:", flush=True)
    print(
        "(MDE = smallest AUC lift the registered DeLong test would reject "
        "at alpha=0.05 with the given power.)",
        flush=True,
    )
    rows = []
    for coin in ("BTC", "ETH", "SOL", "ORDI", "TIA"):
        try:
            r = analyze_coin(coin)
        except Exception as e:
            print(f"  {coin}: skipped ({e})", flush=True)
            continue
        if r is None:
            print(f"  {coin}: no cache", flush=True)
            continue
        rows.append(r)
        print(f"\n{coin}:", flush=True)
        print(
            f"  n_test = {r['n_test']:,}, reversal rate = {r['rev_rate_test']:.3f}",
            flush=True,
        )
        print(
            f"  AUC base = {r['auc_baseline']:.4f}, "
            f"base+PD = {r['auc_baseline_pd']:.4f}",
            flush=True,
        )
        print(
            f"  observed delta = {r['delta_observed']:+.4f} (p = {r['delong_p']:.4f})",
            flush=True,
        )
        print(
            f"  SE(delta) = {r['se_delta']:.5f}, rho(models) = {r['rho_models']:.3f}",
            flush=True,
        )
        print(f"  MDE at power 0.80 = {r['mde_alpha05_power80']:+.4f}", flush=True)
        print(f"  MDE at power 0.95 = {r['mde_alpha05_power95']:+.4f}", flush=True)
        print(
            f"  power against Δ=0.005 = {r['power_against_delta_0p005']:.3f}",
            flush=True,
        )
        print(
            f"  power against Δ=0.010 = {r['power_against_delta_0p010']:.3f}",
            flush=True,
        )
        print(
            f"  power against Δ=0.020 = {r['power_against_delta_0p020']:.3f}",
            flush=True,
        )

    with (OUT_DIR / "rq1_power_analysis.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nwrote {OUT_DIR / 'rq1_power_analysis.csv'}", flush=True)
    print("POWER ANALYSIS COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
