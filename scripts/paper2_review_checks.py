"""Cross-asset robustness checks on the committed logs (no new computation).

Reads the registered negative-control logs (per-fold base+static-PD lifts at
the registered alignment and at the four time shifts) and computes:

  (A) Leave-one-symbol-out cross-asset pooling: refit the fold-clustered pooled
      estimate dropping each symbol in turn, to show what carries the
      combination.

  (B) A dependence-aware empirical-null p per symbol: the 14-day training
      window advancing in 5-day steps makes the 6 fold lifts positively
      dependent, so the iid one-sample fold t-test is anti-conservative. The
      four time-shift controls give 4x6 = 24 null fold lifts that carry the same
      fold-overlap dependence. We bootstrap 6-fold means from that null pool
      (resampling adjacent pairs of folds to preserve the block dependence) and
      read the empirical p = P(null mean >= observed).

  (C) Per-fold positive counts: the effective rare-class N per fold and the
      activity regime of the late window.

  (D) The static lift in the low-activity folds (0-3) vs the high-activity
      folds (4-5).

  (E) Fold-weighting sensitivity: the unweighted mean of the fold lifts vs a
      mean weighted by the number of positives, with a wild-bootstrap p.

  (F) An exact sign-permutation test over the six folds, and the
      information-ceiling numbers converted from nats to bits.

    python scripts/paper2_review_checks.py
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy import stats

LOGS = Path(__file__).resolve().parents[1] / "docs"
COINS = ["btc", "eth", "sol"]
_FOLD = re.compile(
    r"fold \d+: base PR-AUC=([\d.]+) aug=[\d.]+ lift=([+-][\d.]+) \(n=\d+, pos=(\d+)\)"
)


def parse(coin):
    """Return {shift: [(base, lift, pos), ...6]} for the base+static-PD arm."""
    txt = (LOGS / f"paper2_negctrl_{coin}.log").read_text().splitlines()
    out, shift, arm = {}, None, None
    for line in txt:
        if "##########" in line:
            m = re.search(r"shift=([+-]?\d+)", line)
            shift = int(m.group(1)) if m else None
            arm = None
            continue
        if line.strip().startswith("==="):
            arm = "static" if "baseline + static-PD" in line else "other"
            continue
        if arm == "static":
            m = _FOLD.search(line)
            if m:
                out.setdefault(shift, []).append(
                    (float(m.group(1)), float(m.group(2)), int(m.group(3)))
                )
    return out


def tci(x):
    x = np.asarray(x, float)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(x.size)
    lo, hi = stats.t.interval(0.95, x.size - 1, loc=m, scale=se)
    return m, lo, hi


def main():
    data = {c: parse(c) for c in COINS}
    reg = {
        c: np.array([f[1] for f in data[c][0]]) for c in COINS
    }  # 6 fold lifts @ shift0
    pos = {c: np.array([f[2] for f in data[c][0]]) for c in COINS}
    base = {c: np.array([f[0] for f in data[c][0]]) for c in COINS}

    print("== (C) per-fold positives & base PR-AUC (effective rare-class N) ==")
    for c in COINS:
        print(
            f"  {c.upper()}: pos/fold={pos[c].tolist()}  base PR-AUC/fold="
            f"{[round(b, 3) for b in base[c]]}"
        )

    print("\n== (A) leave-one-symbol-out cross-asset pooling (fold-clustered) ==")
    allc = np.vstack([reg[c] for c in COINS])  # 3 x 6
    m, lo, hi = tci(allc.mean(axis=0))
    print(f"  ALL 3:        {m:+.4f} [{lo:+.4f},{hi:+.4f}]")
    for drop in COINS:
        keep = [c for c in COINS if c != drop]
        fm = np.vstack([reg[c] for c in keep]).mean(axis=0)
        m, lo, hi = tci(fm)
        print(
            f"  drop {drop.upper()}:      {m:+.4f} [{lo:+.4f},{hi:+.4f}]  "
            f"(keep {'+'.join(k.upper() for k in keep)})"
        )

    print(
        "\n== (D) regime-conditional static lift "
        "(low-activity folds 0-3 vs high 4-5) =="
    )
    for c in COINS:
        lo, hi = reg[c][:4], reg[c][4:]
        plo, phi = int(pos[c][:4].sum()), int(pos[c][4:].sum())
        print(
            f"  {c.upper()}: low(0-3) lift={lo.mean():+.4f} (pos~{plo})  "
            f"high(4-5) lift={hi.mean():+.4f} (pos~{phi})  "
            f"share of positives in folds 4-5: {phi / (plo + phi):.0%}"
        )

    print(
        "\n== (E) fold-weighting sensitivity: unweighted mean-of-fold vs positives- "
        "(inverse-variance-proxy) weighted =="
    )
    rng_w = np.random.default_rng(0)
    for c in COINS:
        unw = reg[c].mean()
        w = pos[c] / pos[c].sum()  # Var(PR-AUC) ~ 1/n_pos  =>  w ~ n_pos
        mw = float((reg[c] * w).sum())
        resid = reg[c] - mw
        signs = rng_w.choice([-1.0, 1.0], size=(100000, reg[c].size))
        ci = np.percentile((w * (mw + signs * resid)).sum(axis=1), [2.5, 97.5])
        nm = (w * (signs * resid)).sum(axis=1)  # null (mean 0)
        p = 2 * min((nm >= mw).mean(), (nm <= mw).mean())
        bonf = "CLEARS" if p < 0.05 / 3 else "misses"
        print(
            f"  {c.upper()}: unweighted={unw:+.4f}  positives-weighted={mw:+.4f} "
            f"95%CI=[{ci[0]:+.4f},{ci[1]:+.4f}] wild-p={p:.4g}  "
            f"vs Bonferroni alpha=0.0167: {bonf}"
        )

    print("\n== (F) exact sign-permutation test + info-ceiling unit check ==")
    from itertools import product

    for c in COINS:
        x = reg[c]
        obs = abs(x.mean())
        cnt = sum(
            1
            for s in product([-1, 1], repeat=x.size)
            if abs((np.array(s) * x).mean()) >= obs - 1e-12
        )
        npos = int((x > 0).sum())
        print(
            f"  {c.upper()}: {npos}/6 folds +, "
            f"sign-perm two-sided p = {cnt}/{2**x.size} = {cnt / 2**x.size:.4f}"
        )
    print(
        "  (sign-perm two-sided FLOOR at K=6 = 2/64 = 0.0313 > Bonferroni 0.0167 = "
        "resolution limit)"
    )
    # info-ceiling nats -> bits; the natural-log H(Y) and dI values come from the
    # INFO-CEILING runs of paper2_battery_driver.py
    HY_nats = {"BTC": 0.3026, "ETH": 0.2996, "SOL": 0.3415}
    dI_nats = {"BTC": 0.0040, "ETH": 0.0102, "SOL": 0.0050}
    ln2 = np.log(2)
    for c in HY_nats:
        print(
            f"  {c}: H(Y)={HY_nats[c]:.3f} nats = {HY_nats[c] / ln2:.3f} bits ; "
            f"dI_static={dI_nats[c]:.4f} nats = {dI_nats[c] / ln2:.4f} bits"
        )

    print(
        "\n== (B) dependence-aware empirical-null p (time-shift null, "
        "block-resampled) =="
    )
    rng = np.random.default_rng(0)
    for c in COINS:
        nulls = np.concatenate(
            [np.array([f[1] for f in data[c][s]]) for s in data[c] if s != 0]
        )  # 24 null fold-lifts
        obs = reg[c].mean()
        # resample 3 adjacent pairs (block=2) to preserve fold-overlap dependence
        pairs = np.array([nulls[i : i + 2] for i in range(len(nulls) - 1)])
        boot = np.array([rng.choice(len(pairs), 3) for _ in range(50000)])
        means = pairs[boot].reshape(50000, 6).mean(axis=1)
        p_emp = float((means >= obs).mean())
        se_naive = reg[c].std(ddof=1) / np.sqrt(6)
        p_t = float(stats.t.sf(obs / se_naive, 5))
        print(
            f"  {c.upper()}: obs={obs:+.4f}  iid t-p(1-sided)={p_t:.4g}  "
            f"empirical-null p={p_emp:.4g}  "
            f"(null sd/fold={nulls.std():.4f} vs reg sd/fold={reg[c].std(ddof=1):.4f})"
        )


if __name__ == "__main__":
    raise SystemExit(main())
