"""Paper 2 go/no-go probe (registered plan §9), run after the OSF registration.

Does the OFI delay embedding carry ordinary (per-window) H1 persistence that
separates pre-tail-onset windows from control windows on the training portion?

  GO    -> pre-tail and control barcode statistics differ (Mann-Whitney, with a
           cross-window effect size); invest in the zigzag/Dionysus features.
  NO-GO -> no separation; pivot to the information-theoretic-ceiling companion.

Registration gate: the probe looks at signal, so, following the Paper 1
pre-registration discipline, it was run only after
`docs/paper2_zigzag_ofi_plan.md` had been frozen and SHA-anchored in a new OSF
registration. It reads the training days only; the test fold stays sealed for
the registered evaluation. The script refuses to run unless --i-have-registered
is passed, which makes the gate explicit.

Usage:
    python scripts/paper2_probe.py --coin BTC --train-start 20260427 \
        --train-end 20260510 --i-have-registered
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tda_reversals.data.aegis_loader import AegisLoader
from tda_reversals.paper2.delay_embedding import (
    WindowPDConfig,
    select_lag_ami,
)
from tda_reversals.paper2.ofi import compute_multilevel_ofi, ofi_on_grid
from tda_reversals.paper2.probe import (
    barcode_stats_at,
    compare_distributions,
    onset_window_ends,
    sample_control_ends,
)
from tda_reversals.paper2.tail_label import (
    TailLabelConfig,
    build_uniform_mid_grid,
    make_tail_labels,
)

US = 1_000_000
AEGIS = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coin", default="BTC")
    ap.add_argument("--train-start", required=True)
    ap.add_argument("--train-end", required=True)
    ap.add_argument("--grid-sec", type=int, default=1)
    ap.add_argument("--horizon-sec", type=int, default=30)
    ap.add_argument("--window-steps", type=int, default=60)
    ap.add_argument("--embed-dim", type=int, default=3)
    ap.add_argument("--n-control", type=int, default=2000)
    ap.add_argument(
        "--i-have-registered",
        action="store_true",
        help="confirm the plan is OSF-anchored before looking at signal",
    )
    args = ap.parse_args()

    if not args.i_have_registered:
        print(
            "REFUSING TO RUN: this probe looks at signal. Freeze + OSF-anchor "
            "docs/paper2_zigzag_ofi_plan.md first, then pass --i-have-registered."
        )
        return 2

    step = args.grid_sec * US
    loader = AegisLoader(root=AEGIS)
    files = loader.day_files(args.train_start, args.train_end)
    print(
        f"[probe] {args.coin} train days {args.train_start}..{args.train_end} "
        f"({len(files)} files)"
    )
    book = loader.load_book_snapshots(files, args.coin)
    print(f"[probe] {len(book):,} snapshots")

    # OFI summed into the bins of the decision grid, which starts at book.ts[0].
    ofi_pairs = compute_multilevel_ofi(book)
    ts_grid, _ = build_uniform_mid_grid(book, book.ts[0], book.ts[-1], step)
    ofi_vals, _ = ofi_on_grid(ofi_pairs, ts_grid)

    # tail-onset labels (train threshold = whole train portion here, since this
    # IS the train portion; the registered eval recomputes per fold)
    cfg_lab = TailLabelConfig(
        grid_step_us=step,
        horizon_us=args.horizon_sec * US,
        quantile=0.99,
        embargo_us=args.horizon_sec * US,
        pred_window_us=args.horizon_sec * US,
    )
    train_mask = np.ones(len(ts_grid), dtype=bool)
    lab = make_tail_labels(
        book, book.ts[0], book.ts[-1], cfg_lab, train_mask=train_mask
    )
    print(f"[probe] theta={lab.theta:.2e}; onsets={int(lab.onset.sum())}")

    # freeze embedding lag on the train OFI
    lag = select_lag_ami(np.nan_to_num(ofi_vals), max_lag=20)
    win = WindowPDConfig(
        embed_dim=args.embed_dim,
        embed_lag=lag,
        window_steps=args.window_steps,
        homology_dims=(0, 1),
    )
    print(
        f"[probe] frozen embed lag={lag}, dim={args.embed_dim}, "
        f"window={args.window_steps}"
    )

    embargo_steps = cfg_lab.delta_us // step
    pre_ends = onset_window_ends(lab.onset, embargo_steps)
    rng = np.random.default_rng(42)
    ctrl_ends = sample_control_ends(
        len(ts_grid),
        lab.onset,
        args.window_steps,
        embargo_steps,
        exclusion_steps=args.window_steps,
        n_samples=args.n_control,
        rng=rng,
    )
    print(f"[probe] pre-tail windows={pre_ends.size}, control windows={ctrl_ends.size}")

    pre = barcode_stats_at(ofi_vals, ts_grid, pre_ends, win)
    ctrl = barcode_stats_at(ofi_vals, ts_grid, ctrl_ends, win)

    print("\n[probe] pre-tail vs control (Mann-Whitney, train portion):")
    for col in (
        "h1_max_persistence",
        "h1_total_persistence",
        "h1_n_features",
        "h0_persistence_entropy",
        "h1_persistence_entropy",
    ):
        r = compare_distributions(pre, ctrl, col)
        print(
            f"  {col:24s} med_pre={r['median_pre']:.4f} "
            f"med_ctrl={r['median_ctrl']:.4f} "
            f"p={r['p']:.4g} rbc={r['rank_biserial']:+.3f} "
            f"(n_pre={int(r['n_pre'])}, n_ctrl={int(r['n_ctrl'])})"
        )
    print(
        "\n[probe] GO if any H1 statistic separates with a stable effect size; "
        "else NO-GO -> pivot to the info-theoretic-ceiling companion."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
