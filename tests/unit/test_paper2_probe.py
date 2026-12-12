"""Tests for paper2.probe — go/no-go probe primitives (no real data)."""

from __future__ import annotations

import numpy as np

from tda_reversals.paper2.delay_embedding import WindowPDConfig
from tda_reversals.paper2.probe import (
    barcode_stats_at,
    compare_distributions,
    onset_window_ends,
    sample_control_ends,
)

US = 1_000_000


def test_onset_window_ends_embargo() -> None:
    onset = np.zeros(20, dtype=bool)
    onset[10] = True
    onset[15] = True
    ends = onset_window_ends(onset, embargo_steps=3)
    assert ends.tolist() == [7, 12]  # 10-3, 15-3


def test_onset_window_ends_drops_negative() -> None:
    onset = np.zeros(10, dtype=bool)
    onset[2] = True  # 2 - 5 = -3 -> dropped
    ends = onset_window_ends(onset, embargo_steps=5)
    assert ends.tolist() == []


def test_control_ends_avoid_onset_neighborhoods() -> None:
    n = 200
    onset = np.zeros(n, dtype=bool)
    onset[100] = True
    rng = np.random.default_rng(0)
    ends = sample_control_ends(
        n,
        onset,
        window_steps=20,
        embargo_steps=5,
        exclusion_steps=10,
        n_samples=50,
        rng=rng,
    )
    # no control end within the excluded band around the onset
    assert ends.size > 0
    assert np.all(np.abs(ends - 100) > 5)  # at least outside the immediate band


def test_control_ends_respect_window_room() -> None:
    n = 100
    onset = np.zeros(n, dtype=bool)
    rng = np.random.default_rng(1)
    ends = sample_control_ends(
        n,
        onset,
        window_steps=30,
        embargo_steps=0,
        exclusion_steps=0,
        n_samples=10,
        rng=rng,
    )
    assert (ends >= 29).all()  # need a full 30-step trailing window


def test_barcode_stats_at_sine_loop() -> None:
    # window ending at a sine-rich index should show an H1 loop
    n = 300
    t = np.arange(n)
    x = np.sin(2 * np.pi * t / 20.0)
    ts = (t * US).astype(np.int64)
    cfg = WindowPDConfig(
        embed_dim=2, embed_lag=5, window_steps=80, homology_dims=(0, 1)
    )
    tbl = barcode_stats_at(x, ts, np.array([200, 250]), cfg)
    assert tbl.height == 2
    assert tbl["h1_max_persistence"].max() > 0.5
    assert "end_idx" in tbl.columns


def test_compare_distributions_separates() -> None:
    import polars as pl

    pre = pl.DataFrame({"h1_max_persistence": list(np.linspace(1.0, 2.0, 30))})
    ctrl = pl.DataFrame({"h1_max_persistence": list(np.linspace(0.0, 0.5, 30))})
    res = compare_distributions(pre, ctrl, "h1_max_persistence")
    assert res["median_pre"] > res["median_ctrl"]
    assert res["p"] < 0.05
    # Regression check: conventional sign -> POSITIVE when pre_tail exceeds control
    assert res["rank_biserial"] > 0.9


def test_compare_distributions_too_few() -> None:
    import polars as pl

    pre = pl.DataFrame({"x": [1.0, 2.0]})
    ctrl = pl.DataFrame({"x": [0.0, 0.5, 0.6, 0.7]})
    res = compare_distributions(pre, ctrl, "x")
    assert np.isnan(res["p"])  # < 3 in pre -> undefined
