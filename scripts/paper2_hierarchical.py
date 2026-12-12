"""Cross-asset consolidation of the static-PD lift: robustness versions.

The fold-clustered t and the block bootstrap (paper2_combined.py) can be fragile
with K=6 folds and 3 symbols. This adds two more robust summaries:

  (A) A Bayesian normal-normal hierarchical (random-effects) model with weakly
      informative priors: per-symbol mean m_c ~ Normal(mu, sqrt(se_c^2 + tau^2)),
      mu ~ Normal(0, 0.05), tau ~ HalfNormal(0.02). The posterior over (mu, tau)
      is computed on a grid; we report the population mean mu with a 95%
      credible interval and a prior-sensitivity check. Flat priors are
      inappropriate with three groups, so we do not use them.
  (B) A wild cluster bootstrap over the six fold means (Rademacher weights).

Reads the offset-0 static-PD per-fold lifts from the committed negative-control
logs.

    python scripts/paper2_hierarchical.py
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

LOGS = Path(__file__).resolve().parents[1] / "docs"
COINS = ["btc", "eth", "sol"]
_FOLD = re.compile(r"fold \d+: base PR-AUC=[\d.]+ aug=[\d.]+ lift=([+-][\d.]+)")


def fold_lifts(coin):
    txt = (LOGS / f"paper2_negctrl_{coin}.log").read_text().splitlines()
    in0 = in_static = False
    out = []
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
                out.append(float(m.group(1)))
    return np.array(out)


def hierarchical(m, se, s_mu=0.05, s_tau=0.02):
    """Posterior over the population mean mu, marginalizing tau on a grid."""
    mu_grid = np.linspace(-0.01, 0.05, 601)
    tau_grid = np.linspace(1e-5, 0.06, 400)
    logpost = np.full((tau_grid.size, mu_grid.size), -np.inf)
    for i, tau in enumerate(tau_grid):
        v = se**2 + tau**2  # per-symbol total variance
        # log-lik of the three symbol means given (mu, tau), summed over symbols
        ll = -0.5 * np.sum(
            ((m[None, :] - mu_grid[:, None]) ** 2) / v[None, :]
            + np.log(2 * np.pi * v[None, :]),
            axis=1,
        )  # over mu
        lp_mu = -0.5 * (mu_grid**2) / s_mu**2  # mu prior
        lp_tau = -0.5 * (tau**2) / s_tau**2  # half-Normal(tau>=0)
        logpost[i] = ll + lp_mu + lp_tau
    logpost -= logpost.max()
    post = np.exp(logpost)
    post /= post.sum()
    p_mu = post.sum(axis=0)  # marginal over tau
    p_mu /= p_mu.sum()
    mean = float(np.sum(mu_grid * p_mu))
    cdf = np.cumsum(p_mu)
    lo = float(mu_grid[np.searchsorted(cdf, 0.025)])
    hi = float(mu_grid[np.searchsorted(cdf, 0.975)])
    p_tau = post.sum(axis=1)
    tau_post = float(np.sum(tau_grid * p_tau / p_tau.sum()))
    return mean, lo, hi, tau_post


def main():
    L = {c: fold_lifts(c) for c in COINS}
    m = np.array([L[c].mean() for c in COINS])
    se = np.array([L[c].std(ddof=1) / np.sqrt(L[c].size) for c in COINS])
    print("per-symbol static-PD lift (offset 0):")
    for c, mc, sc in zip(COINS, m, se):
        print(f"  {c.upper()}: mean={mc:+.4f} se={sc:.4f}")

    # (A) hierarchical, with prior sensitivity
    print("\n(A) Bayesian hierarchical (random-effects) population mean mu:")
    for s_tau in (0.01, 0.02, 0.04):
        mean, lo, hi, tau = hierarchical(m, se, s_tau=s_tau)
        print(
            f"  prior tau~HalfNormal({s_tau}): "
            f"mu={mean:+.4f} 95%CrI=[{lo:+.4f},{hi:+.4f}] "
            f"E[tau]={tau:.4f}"
        )

    # (B) wild cluster bootstrap over the 6 fold-means (Rademacher)
    K = min(len(L[c]) for c in COINS)
    fold_mean = np.mean([L[c][:K] for c in COINS], axis=0)  # 6 fold-means (avg coins)
    gm = fold_mean.mean()
    resid = fold_mean - gm
    rng = np.random.default_rng(0)
    boots = np.array(
        [(gm + rng.choice([-1.0, 1.0], K) * resid).mean() for _ in range(20000)]
    )
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(
        f"\n(B) wild cluster bootstrap over {K} fold-means: pooled={gm:+.4f} "
        f"95%CI=[{lo:+.4f},{hi:+.4f}]"
    )
    print(
        "\n(for comparison: fold-clustered t-CI [+0.011,+0.020]; block-bootstrap "
        "[+0.012,+0.019])"
    )


if __name__ == "__main__":
    raise SystemExit(main())
