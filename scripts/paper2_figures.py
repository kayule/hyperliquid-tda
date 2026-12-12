"""Paper 2 figures from the committed time-shift negative-control logs.

Parses docs/paper2_negctrl_{btc,eth,sol}.log (each = one assemble + the 3 arms
evaluated at several label-roll offsets) and renders:

  fig1_negcontrol_shift_profile : static-PD PR-AUC lift vs label offset, per coin.
      The leakage-control centerpiece: the effect lives only at offset 0 and
      collapses to ~0 at every decoupled offset.
  fig2_replication_forest       : offset-0 (aligned) lift +/- 95% CI for the three
      arms across the three coins -- shows the static/zigzag positives replicate
      and the registered primary (dynamic > static) is a null.

Pure numpy + matplotlib (no dionysus); run with any Python that has them:
    python scripts/paper2_figures.py
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
LOGS = REPO / "docs"
OUT = LOGS / "figures"
COINS = ["btc", "eth", "sol"]
COIN_LABEL = {"btc": "BTC", "eth": "ETH", "sol": "SOL"}
COIN_COLOR = {"btc": "#1f77b4", "eth": "#d62728", "sol": "#2ca02c"}
ARMS = ["baseline + static-PD", "baseline + zigzag", "baseline+static + zigzag"]
ARM_SHORT = {
    "baseline + static-PD": "static-PD",
    "baseline + zigzag": "zigzag",
    "baseline+static + zigzag": "static -> +zigzag",
}
SEC_PER_STEP = 60.0  # stride 60 * grid 1s

_BANNER = re.compile(r"shift=([+-]?\d+)")
_ARM = re.compile(r"^===\s+(.*?)\s+===")
_SUMMARY = re.compile(
    r"mean_lift=([+-][\d.]+)\s+se=([\d.]+)\s+t=([+-][\d.]+)\s+"
    r"p=([\d.]+)\s+shuffle_mean_lift=([+-][\d.]+)"
)


def parse_log(path: Path) -> dict:
    """Return {shift_steps: {arm_name: dict(mean, se, t, p, shuffle)}}."""
    out: dict[int, dict] = {}
    shift = None
    arm = None
    for line in path.read_text().splitlines():
        if "##########" in line:
            m = _BANNER.search(line)
            if m:
                shift = int(m.group(1))
                out.setdefault(shift, {})
                arm = None
            continue
        ma = _ARM.match(line.strip())
        if ma:
            arm = ma.group(1)
            continue
        ms = _SUMMARY.search(line)
        if ms and shift is not None and arm is not None:
            out[shift][arm] = dict(
                mean=float(ms.group(1)),
                se=float(ms.group(2)),
                t=float(ms.group(3)),
                p=float(ms.group(4)),
                shuffle=float(ms.group(5)),
            )
    return out


def steps_to_days(steps: int) -> float:
    return steps * SEC_PER_STEP / 86400.0


def fig_shift_profile(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for coin in COINS:
        d = data[coin]
        shifts = sorted(d.keys(), key=steps_to_days)
        xs = [steps_to_days(s) for s in shifts]
        ys = [d[s]["baseline + static-PD"]["mean"] for s in shifts]
        es = [d[s]["baseline + static-PD"]["se"] for s in shifts]
        ax.errorbar(
            xs,
            ys,
            yerr=es,
            marker="o",
            ms=5,
            capsize=3,
            lw=1.5,
            color=COIN_COLOR[coin],
            label=COIN_LABEL[coin],
        )
    ax.axhline(0, color="0.4", lw=1, ls="--")
    ax.axvline(0, color="0.75", lw=1, ls=":")
    ax.annotate(
        "registered\nalignment",
        xy=(0, 0.0185),
        xytext=(3.5, 0.017),
        fontsize=8,
        color="0.3",
        arrowprops=dict(arrowstyle="->", color="0.5", lw=0.8),
    )
    ax.set_xlabel("label time-shift relative to features (days)")
    ax.set_ylabel("static-PD incremental PR-AUC lift")
    ax.set_title(
        "Time-shift alignment placebo: the lift exists only at registered alignment"
    )
    ax.legend(title="coin", frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig1_negcontrol_shift_profile.{ext}", dpi=200)
    plt.close(fig)


def fig_replication_forest(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    rows = []
    for arm in ARMS:
        for coin in COINS:
            v = data[coin][0][arm]
            rows.append((arm, coin, v["mean"], v["se"], v["p"]))
    y = len(rows)
    yticks, ylabels = [], []
    for arm, coin, mean, se, p in rows:
        ci = 1.96 * se
        sig = p < 0.05
        ax.errorbar(
            mean,
            y,
            xerr=ci,
            marker="o",
            ms=6,
            capsize=3,
            color=COIN_COLOR[coin],
            mfc=(COIN_COLOR[coin] if sig else "white"),
            lw=1.6,
        )
        ax.text(
            mean,
            y + 0.28,
            f"p={p:.3g}",
            ha="center",
            va="bottom",
            fontsize=7,
            color="0.3",
        )
        yticks.append(y)
        ylabels.append(f"{ARM_SHORT[arm]} | {COIN_LABEL[coin]}")
        y -= 1
    ax.axvline(0, color="0.4", lw=1, ls="--")
    ax.set_ylim(0.4, len(rows) + 0.9)  # headroom so the top p-label clears the title
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=9)
    ax.set_xlabel("incremental PR-AUC lift at registered alignment (mean +/- 95% CI)")
    ax.set_title(
        "Replication across coins (filled = p<0.05): static & zigzag positive;\n"
        "registered primary (static -> +zigzag) is null"
    )
    # arm group separators
    for sep in (len(COINS) + 0.5, 2 * len(COINS) + 0.5):
        ax.axhline(sep, color="0.9", lw=0.8)
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig2_replication_forest.{ext}", dpi=200)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    data = {c: parse_log(LOGS / f"paper2_negctrl_{c}.log") for c in COINS}
    # sanity: every coin must have offset 0 + 4 control offsets, all 3 arms
    for c in COINS:
        assert 0 in data[c], f"{c}: no offset-0 block parsed"
        for s, arms in data[c].items():
            missing = set(ARMS) - set(arms)
            assert not missing, f"{c} shift={s}: missing arms {missing}"
    print("[fig] parsed: " + ", ".join(f"{c}={len(data[c])} offsets" for c in COINS))
    for c in COINS:
        a = data[c][0]["baseline + static-PD"]
        print(
            f"  {COIN_LABEL[c]} offset-0 static-PD: "
            f"lift={a['mean']:+.4f} p={a['p']:.4g}"
        )
    fig_shift_profile(data)
    fig_replication_forest(data)
    print(
        f"[fig] wrote fig1_negcontrol_shift_profile and fig2_replication_forest "
        f"(png+pdf) to {OUT}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
