"""Confound control for the Paper 2 go/no-go probe (exploratory, training days only).

The raw probe found that pre-tail OFI windows have much larger H1 persistence
than control windows, but the effect is concentrated in scale-sensitive
statistics (max and total persistence) and weak in the scale-robust loop count:
the signature of a volatility (amplitude) confound, since pre-tail OFI is
simply larger, which inflates the embedding diameter and hence the persistence.

This diagnostic recomputes the same comparison twice per window: (a) raw, as in
the probe, and (b) standardized within the window (each window's OFI z-scored
to zero mean and unit variance before embedding, which removes amplitude and
keeps shape). If the H1 separation survives standardization, the precursor
structure is genuinely topological and the zigzag features are justified. If it
collapses, the raw effect was one of scale, and the registered
PR-AUC-over-baseline test (which already controls for volatility) decides.

This is not the registered feature (the registered construction uses
train-frozen global z-stats, registered plan §5); it is a confound diagnostic
only.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tda_reversals.data.aegis_loader import AegisLoader
from tda_reversals.paper2.delay_embedding import (
    WindowPDConfig,
    _ffill_bfill,
    delay_embed,
    select_lag_ami,
)
from tda_reversals.paper2.ofi import compute_multilevel_ofi, ofi_on_grid
from tda_reversals.paper2.probe import (
    compare_distributions,
    onset_window_ends,
    sample_control_ends,
)
from tda_reversals.paper2.tail_label import (
    TailLabelConfig,
    build_uniform_mid_grid,
    make_tail_labels,
)
from tda_reversals.tda.constructions import _vr_persistence
from tda_reversals.tda.vectorization import scalar_summaries

US = 1_000_000
AEGIS = Path(
    os.environ.get("AEGIS_ROOT", Path(__file__).resolve().parents[1] / "data" / "aegis")
)
STATS = (
    "h1_max_persistence",
    "h1_total_persistence",
    "h1_n_features",
    "h1_persistence_entropy",
    "h0_persistence_entropy",
)


def _barcodes(values, ends, cfg, normalize):
    W = cfg.window_steps
    rows = {k: [] for k in STATS}
    for e in ends:
        e = int(e)
        if e - W + 1 < 0:
            continue
        seg = values[e - W + 1 : e + 1]
        finite = np.isfinite(seg)
        if finite.mean() < cfg.min_finite_frac:
            continue
        seg = _ffill_bfill(np.where(finite, seg, np.nan))
        if normalize:
            m, sd = float(np.mean(seg)), float(np.std(seg))
            seg = (seg - m) / sd if sd > 0 else seg - m
        pts = delay_embed(seg, cfg.embed_dim, cfg.embed_lag)
        pd = _vr_persistence(pts, cfg.homology_dims, None)
        s1 = scalar_summaries(pd, 1)
        s0 = scalar_summaries(pd, 0)
        rows["h1_max_persistence"].append(s1["max_persistence"])
        rows["h1_total_persistence"].append(s1["total_persistence"])
        rows["h1_n_features"].append(s1["n_features"])
        rows["h1_persistence_entropy"].append(s1["persistence_entropy"])
        rows["h0_persistence_entropy"].append(s0["persistence_entropy"])
    return pl.DataFrame(rows)


def main() -> int:
    step = US
    loader = AegisLoader(root=AEGIS)
    files = loader.day_files("20260427", "20260510")
    print(f"[confound] loading BTC {len(files)} files ...")
    book = loader.load_book_snapshots(files, "BTC")
    print(f"[confound] {len(book):,} snapshots")

    ofi_pairs = compute_multilevel_ofi(book)
    ts_grid, _ = build_uniform_mid_grid(book, book.ts[0], book.ts[-1], step)
    ofi_vals, _ = ofi_on_grid(ofi_pairs, ts_grid)

    cfg_lab = TailLabelConfig(
        grid_step_us=step,
        horizon_us=30 * US,
        quantile=0.99,
        embargo_us=30 * US,
        pred_window_us=30 * US,
    )
    lab = make_tail_labels(
        book,
        book.ts[0],
        book.ts[-1],
        cfg_lab,
        train_mask=np.ones(len(ts_grid), dtype=bool),
    )
    lag = select_lag_ami(np.nan_to_num(ofi_vals), max_lag=20)
    win = WindowPDConfig(
        embed_dim=3, embed_lag=lag, window_steps=60, homology_dims=(0, 1)
    )

    embargo_steps = cfg_lab.delta_us // step
    pre_ends = onset_window_ends(lab.onset, embargo_steps)
    rng = np.random.default_rng(42)
    ctrl_ends = sample_control_ends(
        len(ts_grid),
        lab.onset,
        60,
        embargo_steps,
        exclusion_steps=60,
        n_samples=2000,
        rng=rng,
    )
    print(f"[confound] lag={lag}; pre={pre_ends.size} ctrl={ctrl_ends.size}\n")

    for label, normalize in (
        ("RAW (amplitude kept)", False),
        ("WITHIN-WINDOW STANDARDIZED (shape only)", True),
    ):
        pre = _barcodes(ofi_vals, pre_ends, win, normalize)
        ctrl = _barcodes(ofi_vals, ctrl_ends, win, normalize)
        print(f"=== {label} ===")
        for col in STATS:
            r = compare_distributions(pre, ctrl, col)
            print(
                f"  {col:24s} med_pre={r['median_pre']:.4f} "
                f"med_ctrl={r['median_ctrl']:.4f} "
                f"p={r['p']:.3g} rbc={r['rank_biserial']:+.3f}"
            )
        print()
    print(
        "[confound] READ: if h1_max/total rbc stays large under standardization "
        "-> genuine topology (GO for zigzag). If it collapses toward 0 -> the raw "
        "effect was amplitude (vol confound) -> defer to the registered baseline test."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
