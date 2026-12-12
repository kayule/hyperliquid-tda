"""Combined cross-asset statistic and effect size in context for the static-PD lift.

Covers two robustness points:
  - a combined statistic that respects the cross-asset correlation of BTC/ETH/SOL
    order flow, in place of a "3/3 replications" reading;
  - the lift reported relative to the baseline PR-AUC, not in isolation.

Parses the committed offset-0 (registered alignment) static-PD fold lines from
docs/paper2_negctrl_{btc,eth,sol}.log; no model is refit and dionysus is not
needed.

  python scripts/paper2_combined.py
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
LOGS = REPO / "docs"
COINS = ["btc", "eth", "sol"]
_FOLD = re.compile(
    r"fold (\d+): base PR-AUC=([\d.]+) aug=([\d.]+) lift=([+-][\d.]+) "
    r"\(n=(\d+), pos=(\d+)\)"
)


def parse_offset0_static(coin: str) -> dict:
    """Per-fold (lift, base_pr, aug_pr, n, pos) for offset-0 baseline+static-PD."""
    txt = (LOGS / f"paper2_negctrl_{coin}.log").read_text().splitlines()
    in0 = in_static = False
    rows = []
    for line in txt:
        if "##########" in line:
            in0 = "shift=0" in line
            in_static = False
            continue
        if in0 and line.strip().startswith("==="):
            in_static = "static-PD" in line
            continue
        if in0 and in_static:
            m = _FOLD.search(line)
            if m:
                rows.append(
                    dict(
                        fold=int(m[1]),
                        base=float(m[2]),
                        aug=float(m[3]),
                        lift=float(m[4]),
                        n=int(m[5]),
                        pos=int(m[6]),
                    )
                )
    return {r["fold"]: r for r in rows}


def one_sample_t(x):
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(x.size)
    t = m / se
    return m, se, t, float(2 * stats.t.sf(abs(t), x.size - 1))


def main() -> int:
    data = {c: parse_offset0_static(c) for c in COINS}
    folds = sorted(set.intersection(*[set(d) for d in data.values()]))
    L = np.array([[data[c][f]["lift"] for f in folds] for c in COINS])  # 3 x K
    B = np.array([[data[c][f]["base"] for f in folds] for c in COINS])
    A = np.array([[data[c][f]["aug"] for f in folds] for c in COINS])
    K = len(folds)

    print(f"folds={folds}  (K={K})\n")
    print("per-coin static-PD lift (reproduced from logs):")
    z = []
    for i, c in enumerate(COINS):
        m, se, t, p = one_sample_t(L[i])
        z.append(stats.norm.isf(p / 2) * np.sign(m))  # two-sided p -> signed z
        print(
            f"  {c.upper()}: mean={m:+.4f} se={se:.4f} t={t:+.2f} p={p:.4g}  "
            f"Bonf3 {'PASS' if p < 0.05 / 3 else 'fail'}"
        )

    # cross-asset correlation of the per-fold lift vectors
    R = np.corrcoef(L)
    rho = np.mean([R[0, 1], R[0, 2], R[1, 2]])
    print(
        f"\ncross-asset corr of fold-lift vectors: "
        f"BTC-ETH={R[0, 1]:+.2f} BTC-SOL={R[0, 2]:+.2f} ETH-SOL={R[1, 2]:+.2f} "
        f"(mean rho={rho:+.2f})"
    )

    # (1) naive Fisher (assumes independence; commonly quoted, but wrong here)
    ps = [one_sample_t(L[i])[3] for i in range(3)]
    chi2 = -2 * np.sum(np.log(ps))
    p_fisher = stats.chi2.sf(chi2, 2 * len(ps))
    print(
        f"\n(1) Fisher (independence ASSUMED, overstates): chi2={chi2:.1f} "
        f"p={p_fisher:.2e}"
    )

    # (2) Stouffer with estimated correlation: var(sum z) = k + 2*sum_{i<j} rho_ij
    zsum = np.sum(z)
    var = 3 + 2 * (R[0, 1] + R[0, 2] + R[1, 2])
    Zc = zsum / np.sqrt(var)
    print(
        f"(2) Stouffer + estimated rho: Z={Zc:.2f}  p={2 * stats.norm.sf(abs(Zc)):.2e}"
    )

    # (3) fold-clustered: average across coins within each fold, then t on K fold-means
    fold_mean = L.mean(axis=0)
    m, se, t, p = one_sample_t(fold_mean)
    print(
        f"(3) fold-clustered (avg coins within fold, t on K={K} fold-means): "
        f"mean={m:+.4f} se={se:.4f} t={t:+.2f} p={p:.4g}  [PRIMARY combined]"
    )

    # (4) block-bootstrap over folds (each fold carries all 3 coins -> preserves rho)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(20000):
        idx = rng.integers(0, K, K)
        boots.append(L[:, idx].mean())
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_boot = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    print(
        f"(4) block-bootstrap over folds: pooled mean={L.mean():+.4f} "
        f"95%CI=[{lo:+.4f},{hi:+.4f}] p~{max(p_boot, 1 / len(boots)):.2g}"
    )

    # --- review diagnostics ---
    # (i) is the negative correlation of the lifts a headroom artifact? Compare it
    # with the correlation of the base and augmented PR-AUCs.
    def mean_off(M):
        R = np.corrcoef(M)
        return float(np.mean([R[0, 1], R[0, 2], R[1, 2]]))

    print(
        f"\ncross-asset corr (mean off-diag): base PR-AUC={mean_off(B):+.2f}  "
        f"aug PR-AUC={mean_off(A):+.2f}  lift={rho:+.2f}"
    )
    print("  base/aug are strongly +corr (shared fold regime drives PR-AUC level);")
    print("  headroom artifact would predict +corr lifts too -> the -ve lift corr is a")
    print(
        "  residual, imprecise at K=6. Report as 'not positively biased', "
        "not 'independent'."
    )

    # (ii) fold-clustered t-CI vs block-bootstrap stability across resample counts
    tcrit = stats.t.ppf(0.975, K - 1)
    m_fc, se_fc, *_ = one_sample_t(fold_mean)
    print(
        f"\nfold-clustered t-CI (df={K - 1}): {m_fc:+.4f} "
        f"[{m_fc - tcrit * se_fc:+.4f}, {m_fc + tcrit * se_fc:+.4f}]  "
        "(wider, small-K honest)"
    )
    rng2 = np.random.default_rng(7)
    for Bn in (2000, 20000, 200000):
        bs = np.array([L[:, rng2.integers(0, K, K)].mean() for _ in range(Bn)])
        lo_, hi_ = np.percentile(bs, [2.5, 97.5])
        print(f"  block-bootstrap B={Bn:>6}: [{lo_:+.4f}, {hi_:+.4f}]")

    # effect size in context: lift vs baseline PR-AUC
    print("\neffect size in context (per coin, across folds):")
    print(
        f"  {'coin':4} {'base PR-AUC range':>20} {'mean lift':>10} "
        f"{'lift/base (med)':>16}"
    )
    for i, c in enumerate(COINS):
        rel = np.median(L[i] / B[i])
        print(
            f"  {c.upper():4} {B[i].min():.3f}-{B[i].max():.3f}{'':>10} "
            f"{L[i].mean():+.4f}    {rel:+.1%}"
        )
    print(
        f"\n  pooled base PR-AUC range {B.min():.3f}-{B.max():.3f}; "
        f"pos-rate-implied random PR-AUC ~ 0.03-0.08 (early-late folds), so the "
        f"baseline already sits well above chance and the lift is a "
        f"{np.median(L / B):.0%} median relative gain."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
