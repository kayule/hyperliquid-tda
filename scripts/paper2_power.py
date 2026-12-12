"""Paper 2 power / sensitivity analysis for the registered static-PD test.

The registered test is a one-sample t-test on K fold-level PR-AUC lifts
(H0: mean lift = 0). Power depends on the true mean mu, the between-fold sd
sigma, the fold count K, and alpha. From the committed offset-0 (aligned)
results we read each coin's sigma = se * sqrt(K) and ask:

  - MDE: the smallest mean lift detectable at 80% power (K=6, the 47-day design;
    and K=8, the 56-day extension) -- compare to each coin's observed effect.
  - Power curves: power vs true effect at K=6 vs K=8, per coin, with the observed
    effect marked. Shows the 47-day design is well-powered for the BTC/ETH-scale
    effect but underpowered for SOL's smaller one, and that the extra folds of the
    56-day extension raise power (the motivation for the longer run).

We report MDE and power-vs-effect (design-prospective), not single post-hoc
"observed power" numbers (which are just a restatement of the p-value).

Pure numpy + scipy + matplotlib. Reproducible from docs/paper2_negctrl_*.log.
    python scripts/paper2_power.py
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
LOGS = REPO / "docs"
OUT = LOGS / "figures"
COINS = ["btc", "eth", "sol"]
COIN_LABEL = {"btc": "BTC", "eth": "ETH", "sol": "SOL"}
COIN_COLOR = {"btc": "#1f77b4", "eth": "#d62728", "sol": "#2ca02c"}
ALPHA = 0.05
K47, K56 = 6, 8  # walk-forward folds: 47-day -> 6, 56-day -> 8 (14/5/5)

_SHIFT0 = re.compile(r"shift=0\b")
_STATIC = re.compile(r"baseline \+ static-PD")
_SUMMARY = re.compile(r"mean_lift=([+-][\d.]+)\s+se=([\d.]+)")


def read_offset0_static(coin: str) -> tuple[float, float]:
    """(mean, se) of the offset-0 baseline+static-PD arm from the negctrl log."""
    in0 = False
    in_static = False
    for line in (LOGS / f"paper2_negctrl_{coin}.log").read_text().splitlines():
        if "##########" in line:
            in0 = bool(_SHIFT0.search(line))
            in_static = False
            continue
        if in0 and line.strip().startswith("===") and _STATIC.search(line):
            in_static = True
            continue
        if in0 and in_static:
            m = _SUMMARY.search(line)
            if m:
                return float(m.group(1)), float(m.group(2))
    raise ValueError(f"offset-0 static-PD summary not found for {coin}")


def power_one_sample_t(mu: float, sigma: float, k: int, alpha: float = ALPHA) -> float:
    """Exact two-sided one-sample t-test power via the noncentral t."""
    if sigma <= 0 or k < 2:
        return float("nan")
    df = k - 1
    ncp = (mu / sigma) * np.sqrt(k)
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    return float(stats.nct.sf(tcrit, df, ncp) + stats.nct.cdf(-tcrit, df, ncp))


def mde(sigma: float, k: int, target: float = 0.80, alpha: float = ALPHA) -> float:
    """Smallest mean lift reaching `target` power, by bisection on mu."""
    lo, hi = 0.0, 0.20
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if power_one_sample_t(mid, sigma, k, alpha) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    stat = {c: read_offset0_static(c) for c in COINS}
    sigma = {c: se * np.sqrt(K47) for c, (_, se) in stat.items()}

    print(
        f"[power] one-sample t on fold lifts, alpha={ALPHA}, K(47d)={K47}, K(56d)={K56}"
    )
    print(
        f"{'coin':4} {'mu_obs':>8} {'sigma':>8} {'MDE80@6':>9} {'MDE80@8':>9} "
        f"{'pow@6':>7} {'pow@8':>7}"
    )
    for c in COINS:
        mu, _ = stat[c]
        s = sigma[c]
        m6, m8 = mde(s, K47), mde(s, K56)
        p6, p8 = power_one_sample_t(mu, s, K47), power_one_sample_t(mu, s, K56)
        print(
            f"{COIN_LABEL[c]:4} {mu:+8.4f} {s:8.4f} {m6:9.4f} {m8:9.4f} "
            f"{p6:7.2f} {p8:7.2f}"
        )

    # power curves
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    mus = np.linspace(0, 0.026, 200)
    for c in COINS:
        s = sigma[c]
        ax.plot(
            mus,
            [power_one_sample_t(m, s, K47) for m in mus],
            color=COIN_COLOR[c],
            lw=1.8,
            label=f"{COIN_LABEL[c]} (K=6, 47d)",
        )
        ax.plot(
            mus,
            [power_one_sample_t(m, s, K56) for m in mus],
            color=COIN_COLOR[c],
            lw=1.4,
            ls="--",
            alpha=0.8,
            label=f"{COIN_LABEL[c]} (K=8, 56d)",
        )
        mu = stat[c][0]
        ax.plot(
            [mu],
            [power_one_sample_t(mu, s, K47)],
            marker="o",
            ms=7,
            color=COIN_COLOR[c],
            mec="k",
            mew=0.6,
            zorder=5,
        )
    ax.axhline(0.80, color="0.4", lw=1, ls=":")
    ax.text(0.0005, 0.815, "80% power", fontsize=8, color="0.3")
    ax.set_xlabel("true mean PR-AUC lift")
    ax.set_ylabel("power (two-sided, alpha=0.05)")
    ax.set_title(
        "Design power vs effect size (dots = observed static-PD effect)\n"
        "47-day design powers BTC/ETH; SOL's smaller effect needs the 56-day folds"
    )
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7.5, ncol=3, frameon=False, loc="lower right")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig3_power_curves.{ext}", dpi=200)
    plt.close(fig)
    print(f"[power] wrote fig3_power_curves (png+pdf) to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
