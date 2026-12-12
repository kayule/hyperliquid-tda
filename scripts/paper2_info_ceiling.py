"""Information-theoretic ceiling for Paper 2: how much signal is there at all.

Read this before quoting numbers. Tail prediction is a rare-event problem
(pi ~ 7%), so 0-1 error and Fano's inequality are nearly vacuous (the trivial
"always negative" rule already errs only with probability pi). The defensible
ceiling statements are in information units and at the operating-point level,
not a single closed-form PR-AUC bound (which is neither standard nor tight):

  (A) Captured information, a rigorous lower bound.
      For any probabilistic predictor q, E[-log q(Y|X)] = CE(q) >= H(Y|X)
      (Gibbs), so   I(Y;X) >= H(Y) - CE(q).
      Plugging in the out-of-fold model q gives a rigorous lower bound on the
      information the features carry about tail onset. The incremental
      CE_base - CE_aug estimates I(Y; extra | base); it is one-sided only if the
      two models are equally well specified, so it is reported as an estimate,
      not a bound.

  (B) Operating-point ceiling: Youden's J* = TV(P1,P0) (the best TPR-FPR over
      all thresholds equals the total variation between the class
      conditionals). Pinsker's inequality and the mutual-information mixture
      identity give
          J* = TV(P1,P0) <= sqrt(I(Y;X)/2) * (pi^-1/2 + (1-pi)^-1/2),
      i.e. no threshold rule can separate the classes beyond this, from I alone.

  (C) Bayes-optimal AUC floor (not a ceiling): the optimal ROC curve is concave,
      so AUC >= (1 + J*)/2. It is included only to make explicit that the
      MI->AUC upper bound is loose; a real PR-AUC ceiling needs the
      Bayes-optimal score estimated with a saturated model and its PR curve
      integrated (the empirical ceiling).

Readout for the paper: (1) the information captured by the topology features
(A) and the fraction of an MI estimate it represents, and (2) the Youden ceiling
(B). The +0.018 PR-AUC lift is then read as "capturing ~X of the Y extractable
bits", not as "near a provable PR-AUC ceiling".

    python scripts/paper2_info_ceiling.py --self-test        # validate the math
    python scripts/paper2_info_ceiling.py --coin BTC ...     # real data
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import brentq

LN2 = np.log(2.0)


def binary_entropy(p: float) -> float:
    """Binary entropy in nats."""
    p = float(np.clip(p, 1e-15, 1 - 1e-15))
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def cross_entropy(y: np.ndarray, p: np.ndarray) -> float:
    """Mean negative log-likelihood (nats) of labels y under probabilities p."""
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def captured_mi(y: np.ndarray, p_base: np.ndarray, p_aug: np.ndarray) -> dict:
    """Compute the (A) information bounds from out-of-fold probabilities, in nats."""
    pi = float(np.mean(y))
    HY = binary_entropy(pi)
    ce_b, ce_a = cross_entropy(y, p_base), cross_entropy(y, p_aug)
    return dict(
        pi=pi,
        H_Y=HY,
        ce_base=ce_b,
        ce_aug=ce_a,
        I_base_lb=max(HY - ce_b, 0.0),  # rigorous lower bound on I(Y; X_base)
        I_aug_lb=max(HY - ce_a, 0.0),  # rigorous lower bound on I(Y; X_aug)
        dI_incr=ce_b - ce_a,  # estimate of I(Y; extra | base)
        frac_of_HY=(HY - ce_a) / HY if HY > 0 else float("nan"),
    )


def fano_error_lb(h_y_given_x: float) -> float:
    """(C') Fano lower bound on Bayes error for binary Y, given H(Y|X) in nats."""
    target = min(h_y_given_x, LN2 - 1e-12)
    if target <= 0:
        return 0.0
    return float(brentq(lambda pe: binary_entropy(pe) - target, 1e-12, 0.5))


def youden_ceiling_from_mi(mi: float, pi: float) -> float:
    """(B) Upper bound on Youden's J* = TV(P1,P0) from I(Y;X) (nats) via Pinsker."""
    return float(min(1.0, np.sqrt(mi / 2.0) * (pi**-0.5 + (1 - pi) ** -0.5)))


def auc_floor_from_tv(tv: float) -> float:
    """Bayes-optimal AUC is >= (1+TV)/2 (concave ROC). A floor, not a ceiling."""
    return 0.5 * (1.0 + tv)


# --------------------------------------------------------------------------- #
#  Self-test: 1-D Gaussian classes N(0,1) vs N(mu,1), equal priors, where I,   #
#  TV, AUC and Bayes error are all known in closed form.                       #
# --------------------------------------------------------------------------- #
def _gaussian_truth(mu: float) -> dict:
    Phi = stats.norm.cdf
    tv = 2 * Phi(mu / 2) - 1  # TV(N0,Nmu)
    auc = Phi(mu / np.sqrt(2))  # P(X1 > X0)
    bayes_err = Phi(-mu / 2)  # equal-prior Bayes error

    def H_Y_given_x(x):  # binary entropy of posterior, weighted by M(x)
        f1, f0 = stats.norm.pdf(x - mu), stats.norm.pdf(x)
        s = f1 + f0
        if s <= 1e-300:  # both densities underflowed: zero contribution
            return 0.0
        return binary_entropy(f1 / s) * 0.5 * s

    HYgX, _ = quad(H_Y_given_x, -20, 20, limit=400)
    mi = LN2 - HYgX  # I(X;Y) for pi=0.5
    return dict(tv=tv, auc=auc, bayes_err=bayes_err, mi=mi, pi=0.5)


def self_test() -> int:
    print("self-test: 1-D Gaussian classes, equal priors (closed-form truth)\n")
    print(
        f"{'mu':>4} {'I(nats)':>8} {'TV=J*':>7} {'Jceil(B)':>8} {'AUC':>6} "
        f"{'AUCfloor':>8} {'BayesErr':>8} {'Fano_lb':>8}"
    )
    ok = True
    rng = np.random.default_rng(0)
    for mu in (0.5, 1.0, 2.0, 3.0):
        t = _gaussian_truth(mu)
        jceil = youden_ceiling_from_mi(t["mi"], t["pi"])
        afloor = auc_floor_from_tv(t["tv"])
        fano = fano_error_lb(LN2 - t["mi"])
        # checks: (B) is an upper bound on J*=TV; (C) floor <= true AUC;
        # Fano <= Bayes error
        ok &= jceil >= t["tv"] - 1e-9
        ok &= afloor <= t["auc"] + 1e-9
        ok &= fano <= t["bayes_err"] + 1e-9
        print(
            f"{mu:>4.1f} {t['mi']:>8.4f} {t['tv']:>7.4f} {jceil:>8.4f} "
            f"{t['auc']:>6.3f} {afloor:>8.3f} {t['bayes_err']:>8.4f} {fano:>8.4f}"
        )

    # (A) captured-MI lower bound: simulate, fit logistic, check H(Y)-CE <= true I
    print("\ncaptured-MI lower bound (A): H(Y)-CE_model must be <= true I(X;Y)")
    n = 200_000
    for mu in (1.0, 2.0):
        t = _gaussian_truth(mu)
        y = rng.integers(0, 2, n)
        x = rng.normal(mu * y, 1.0)
        # Bayes posterior (the best q) -> tightest lower bound
        p = 1 / (1 + np.exp(-(mu * x - mu * mu / 2)))
        c = captured_mi(y, np.full(n, y.mean()), p)
        lb = c["I_aug_lb"]
        ok &= lb <= t["mi"] + 5e-3
        print(
            f"  mu={mu}: H(Y)-CE={lb:.4f}  true I={t['mi']:.4f}  "
            f"(captures {lb / t['mi']:.0%} of the bits)"
        )

    print("\nSELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="validate the math on synthetic Gaussians (no WSL/features)",
    )
    args, _ = ap.parse_known_args()
    if args.self_test:
        return self_test()
    print(
        "real-data path: run after the 56-day chain. Wire model out-of-fold "
        "probabilities (base, aug) into captured_mi(); see module docstring."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
