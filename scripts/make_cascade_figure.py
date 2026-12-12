"""Cascade-of-tests diagram for Paper 1.

Shows in one figure which tests were applied, in what order, and at which step
each TDA construction was dropped or retained by the pre-specified cascade.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as mp
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "paper" / "figures"


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 130,
        }
    )

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    NULL_FACE = "#fdecec"
    NULL_EDGE = "#c64545"
    PASS_FACE = "#eaf4ea"
    PASS_EDGE = "#4a8a4a"
    NEUTRAL_FACE = "#f3f3f3"
    NEUTRAL_EDGE = "#5d5d5d"

    def box(x, y, w, h, label, face, edge):
        ax.add_patch(
            mp.FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.05,rounding_size=0.15",
                linewidth=1.2,
                edgecolor=edge,
                facecolor=face,
                zorder=2,
            )
        )
        ax.text(
            x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9, zorder=3
        )

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            zorder=1,
            arrowprops=dict(arrowstyle="->", color="#5d5d5d", lw=1.0),
        )

    # title row: construction labels
    box(
        0.4, 8.7, 3.0, 0.9, r"$\mathrm{PD}_{\mathrm{path}}$", NEUTRAL_FACE, NEUTRAL_EDGE
    )
    box(
        3.7, 8.7, 3.0, 0.9, r"$\mathrm{PD}_{\mathrm{flow}}$", NEUTRAL_FACE, NEUTRAL_EDGE
    )
    box(
        7.0, 8.7, 2.7, 0.9, r"$\mathrm{PD}_{\mathrm{book}}$", NEUTRAL_FACE, NEUTRAL_EDGE
    )

    # row 1: 10% non-trivial-H1 eligibility cascade
    box(
        0.4,
        7.2,
        3.0,
        1.2,
        r"$H_1$ non-trivial floor" + "\n" + r"$3$ formulations $\times$ shuffle null",
        NULL_FACE,
        NULL_EDGE,
    )
    box(
        3.7,
        7.2,
        3.0,
        1.2,
        r"$H_1$ shuffle test" + "\n" + r"500 anchors, 5 instruments",
        NULL_FACE,
        NULL_EDGE,
    )
    box(
        7.0,
        7.2,
        2.7,
        1.2,
        r"$H_1$ shuffle test" + "\n" + r"500 anchors, 5 instruments",
        NULL_FACE,
        NULL_EDGE,
    )

    arrow(1.9, 8.7, 1.9, 8.4)
    arrow(5.2, 8.7, 5.2, 8.4)
    arrow(8.35, 8.7, 8.35, 8.4)

    # row 2: verdicts for H1
    box(
        0.4,
        5.7,
        3.0,
        1.2,
        r"DROPPED" + "\n" + r"all 3 branches null",
        NULL_FACE,
        NULL_EDGE,
    )
    box(
        3.7,
        5.7,
        3.0,
        1.2,
        r"$H_1$ null on all 5" + "\n" + r"real/shuffled ratio $0.68$--$0.92$",
        NULL_FACE,
        NULL_EDGE,
    )
    box(
        7.0,
        5.7,
        2.7,
        1.2,
        r"$H_1$ null on both" + "\n" + r"real $<$ shuffled",
        NULL_FACE,
        NULL_EDGE,
    )

    arrow(1.9, 7.2, 1.9, 6.9)
    arrow(5.2, 7.2, 5.2, 6.9)
    arrow(8.35, 7.2, 8.35, 6.9)

    # row 3: H0 carries forward
    box(
        3.7,
        4.3,
        3.0,
        1.1,
        r"$H_0$ retained" + "\n" + r"non-trivial structure",
        PASS_FACE,
        PASS_EDGE,
    )
    box(
        7.0,
        4.3,
        2.7,
        1.1,
        r"$H_0$ retained" + "\n" + r"varying diagrams",
        PASS_FACE,
        PASS_EDGE,
    )

    arrow(5.2, 5.7, 5.2, 5.4)
    arrow(8.35, 5.7, 8.35, 5.4)

    # row 4: label-free predictive probe
    box(
        7.0,
        2.8,
        2.7,
        1.2,
        r"$|$mid move$|$ probe"
        + "\n"
        + r"BTC entropy $\rho{=}{+}0.107$"
        + "\n"
        + r"ETH flips sign $\rho{=}{-}0.079$",
        NULL_FACE,
        NULL_EDGE,
    )

    arrow(8.35, 4.3, 8.35, 4.0)

    # row 5: registered DeLong (the final question)
    box(
        2.5,
        0.8,
        5.5,
        1.6,
        r"Registered RQ$_1$ DeLong test on event-time reversal label"
        + "\n"
        + r"BTC $\Delta\mathrm{AUC}{=}{+}0.0016$; ETH ${-}0.0038$; SOL ${+}0.0008$"
        + "\n"
        + r"all $p>0.15$ — NULL",
        NULL_FACE,
        NULL_EDGE,
    )

    # arrows to final test from PDflow H0 and PDbook H0
    arrow(5.2, 4.3, 5.2, 2.4)
    arrow(7.5, 2.8, 6.5, 2.4)

    ax.text(0.4, 9.85, "Constructions", fontsize=10, fontweight="bold")
    ax.text(
        0.4,
        0.2,
        r"Decision rules are pre-registered; "
        r"the same test is applied to both eligible constructions.",
        fontsize=8,
        style="italic",
        color="#444444",
    )

    fig.savefig(FIG / "fig_cascade.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_cascade.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_cascade")
    return 0


if __name__ == "__main__":
    sys.exit(main())
