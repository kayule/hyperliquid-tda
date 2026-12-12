"""Feature assembly for Paper 2 (registered plan §5 and §8).

Builds the row-aligned matrices that the evaluation harness consumes. Given a
coin's book and trades, it produces on a common decision grid:

- ``y``: tail-onset labels (the label-free target, §4);
- ``micro``: the microstructure baseline (§8, baseline 2);
- ``static_pd``: static per-window OFI persistence (§8, baseline 3, the static
  half of the static-vs-dynamic contrast);
- ``zigzag``: dynamic zigzag persistence of OFI (§5; needs dionysus, else None).

Decision points are the inner join of all feature sets with a finite label:
window features need a full trailing window, so the grid is trimmed at the start.
Everything is ex-ante at each decision time: the extractors look only backward
and the labels carry the embargo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from tda_reversals.data.aegis_loader import BookSnapshots
from tda_reversals.paper2.delay_embedding import WindowPDConfig, window_pd_features
from tda_reversals.paper2.micro_features import (
    MicroConfig,
    compute_micro_features,
    feature_names,
)
from tda_reversals.paper2.ofi import compute_multilevel_ofi, ofi_on_grid
from tda_reversals.paper2.tail_label import (
    TailLabelConfig,
    build_uniform_mid_grid,
    make_tail_labels,
)
from tda_reversals.paper2.zigzag import ZigzagConfig, has_dionysus, zigzag_features


@dataclass
class FeatureBundle:
    """Row-aligned labels and feature matrices for one coin."""

    decision_ts: NDArray[np.int64]
    y: NDArray[np.float64]
    micro: NDArray[np.float64]
    micro_names: list[str]
    static_pd: NDArray[np.float64]
    static_pd_names: list[str]
    zigzag: NDArray[np.float64] | None
    zigzag_names: list[str]


def _feature_cols(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c != "timestamp"]


def assemble_features(
    book: BookSnapshots,
    trades: pl.DataFrame,
    *,
    label_cfg: TailLabelConfig,
    micro_cfg: MicroConfig,
    win_cfg: WindowPDConfig,
    zz_cfg: ZigzagConfig | None = None,
    train_mask: NDArray[np.bool_] | None = None,
    theta: float | None = None,
    with_zigzag: bool = True,
    ofi_dtype: type = np.float64,
) -> FeatureBundle:
    """Assemble the aligned feature/label bundle for one coin.

    Exactly one of `train_mask` / `theta` selects the tail threshold (train fold
    vs frozen). `zz_cfg` is required when `with_zigzag` and dionysus is present.
    `ofi_dtype=np.float32` halves the per-pair OFI memory on long spans.
    """
    step = label_cfg.grid_step_us
    ts_grid, _mid = build_uniform_mid_grid(book, book.ts[0], book.ts[-1], step)
    ofi_series = compute_multilevel_ofi(book, dtype=ofi_dtype)
    ofi_best, _ofi_total = ofi_on_grid(ofi_series, ts_grid)

    labels = make_tail_labels(
        book, book.ts[0], book.ts[-1], label_cfg, train_mask=train_mask, theta=theta
    )
    # labels grid must match ts_grid (same origin/step)
    y_df = pl.DataFrame(
        {"timestamp": ts_grid, "y": labels.y},
        schema={"timestamp": pl.Int64, "y": pl.Float64},
    )

    micro_df = compute_micro_features(
        book, ts_grid, _mid, ofi_series, trades, micro_cfg
    )
    static_df = window_pd_features(ofi_best, ts_grid, win_cfg)
    static_df = static_df.rename({c: f"sp_{c}" for c in _feature_cols(static_df)})

    do_zz = with_zigzag and has_dionysus() and zz_cfg is not None
    zz_df = zigzag_features(ofi_best, ts_grid, zz_cfg) if do_zz else None

    # inner-join everything on timestamp; window features define the decision set
    df = y_df.join(micro_df, on="timestamp", how="inner")
    df = df.join(static_df, on="timestamp", how="inner")
    if zz_df is not None:
        df = df.join(zz_df, on="timestamp", how="inner")
    df = df.filter(pl.col("y").is_finite()).sort("timestamp")

    micro_names = feature_names()
    static_names = [c for c in df.columns if c.startswith("sp_")]
    zz_names = [c for c in df.columns if c.startswith("zz_")]

    decision_ts = df["timestamp"].to_numpy().astype(np.int64)
    y = df["y"].to_numpy().astype(np.float64)
    micro = df.select(micro_names).to_numpy().astype(np.float64)
    static_pd = df.select(static_names).to_numpy().astype(np.float64)
    zigzag = df.select(zz_names).to_numpy().astype(np.float64) if zz_names else None

    return FeatureBundle(
        decision_ts=decision_ts,
        y=y,
        micro=micro,
        micro_names=micro_names,
        static_pd=static_pd,
        static_pd_names=static_names,
        zigzag=zigzag,
        zigzag_names=zz_names,
    )
