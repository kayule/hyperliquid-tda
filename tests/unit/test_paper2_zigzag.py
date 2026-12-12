"""Tests for paper2.zigzag — true Carlsson-de Silva zigzag via dionysus.

Skipped where dionysus is unavailable (e.g. on Windows); runs on Linux or WSL.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("dionysus")

from tda_reversals.paper2.zigzag import (
    ZigzagConfig,
    estimate_epsilon,
    multi_eps_zigzag_barcodes,
    multi_eps_zigzag_features,
    zigzag_barcode,
    zigzag_features,
    zigzag_stats,
)


def _barcode_key(bc):
    return sorted((round(r[0]), round(r[1], 6), round(r[2], 6)) for r in bc)


def test_multi_eps_matches_single_eps_per_scale() -> None:
    rng = np.random.default_rng(0)
    pts = rng.standard_normal((24, 3))
    eps_list = (0.8, 1.3, 2.0)
    multi = multi_eps_zigzag_barcodes(pts, frame_len=4, eps_list=eps_list, maxdim=1)
    for e in eps_list:
        single = zigzag_barcode(pts, frame_len=4, epsilon=e, maxdim=1)
        assert _barcode_key(multi[e]) == _barcode_key(single), f"mismatch at eps={e}"


def test_multi_eps_features_columns_and_alignment() -> None:
    rng = np.random.default_rng(1)
    vals = rng.standard_normal(200).cumsum()
    ts = (np.arange(200) * US).astype(np.int64)
    cfg = ZigzagConfig(
        embed_dim=3, embed_lag=2, window_steps=60, frame_len=10, stride=20
    )
    df = multi_eps_zigzag_features(vals, ts, cfg, eps_list=(1.0, 2.0))
    # two eps blocks, each with the zigzag stat schema
    assert any(c.startswith("zzm_e0_") for c in df.columns)
    assert any(c.startswith("zzm_e1_") for c in df.columns)
    assert (
        df["timestamp"].to_list()
        == zigzag_features(vals, ts, cfg)["timestamp"].to_list()
    )


US = 1_000_000


def test_zigzag_square_loop_present_only_at_bridge() -> None:
    # Unit square, side=1, diagonal=sqrt2. frame_len=2 -> frame0={pt0,pt1},
    # frame1={pt2,pt3}. At eps=1.1 the 4 sides connect, diagonals do not -> a
    # 4-cycle loop that exists ONLY in VR(F0 u F1) (the bridge complex L=1).
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    bc = zigzag_barcode(pts, frame_len=2, epsilon=1.1, maxdim=1)
    h1 = bc[bc[:, 0] == 1]
    assert h1.shape[0] == 1  # exactly one loop
    birth, death = h1[0, 1], h1[0, 2]
    assert death > birth  # finite positive lifetime
    assert np.isclose(birth, 1.0) and np.isclose(death, 2.0)  # born/dies at the bridge


def test_zigzag_empty_for_few_points() -> None:
    assert zigzag_barcode(np.zeros((2, 2)), frame_len=2, epsilon=1.0).shape == (0, 3)


def test_zigzag_filled_triangle_has_no_loop() -> None:
    # 3 mutually-close points -> VR fills the triangle -> no H1 (flag complex)
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.8], [0.5, 0.4]])
    bc = zigzag_barcode(pts, frame_len=2, epsilon=5.0, maxdim=1)  # everything connects
    assert bc[bc[:, 0] == 1].shape[0] == 0


def test_zigzag_stats_empty() -> None:
    s = zigzag_stats(np.empty((0, 3)), dim=1, last_L=4)
    assert s["n_bars"] == 0.0 and s["max_len"] == 0.0 and s["short_frac"] == 0.0


def test_zigzag_stats_known_barcode() -> None:
    bc = np.array([[1.0, 0.0, 4.0], [1.0, 1.0, 2.0]])  # lengths 4 and 1
    s = zigzag_stats(bc, dim=1, last_L=4)
    assert s["n_bars"] == 2.0
    assert s["max_len"] == 4.0
    assert s["total_len"] == 5.0
    assert np.isclose(s["mean_len"], 2.5)
    assert np.isclose(s["longest_death_frac"], 1.0)  # longest bar dies at last_L
    assert np.isclose(s["short_frac"], 0.5)  # one of two bars has len<=1


def test_zigzag_features_schema_and_runs() -> None:
    # a periodic signal whose embedding closes a loop within ~2 frames
    n = 200
    t = np.arange(n)
    x = np.sin(2 * np.pi * t / 14.0)
    ts = (t * US).astype(np.int64)
    cfg = ZigzagConfig(
        embed_dim=2,
        embed_lag=3,
        window_steps=60,
        frame_len=10,
        epsilon=1.2,
        stride=20,
        homology_dims=(0, 1),
    )
    feats = zigzag_features(x, ts, cfg)
    assert feats.height > 0
    for col in (
        "timestamp",
        "zz_h0_n_bars",
        "zz_h1_max_len",
        "zz_h1_longest_death_frac",
        "zz_h1_short_frac",
    ):
        assert col in feats.columns
    # a periodic signal should produce at least some H1 zigzag structure somewhere
    assert feats["zz_h1_total_len"].max() > 0.0


def test_estimate_epsilon_positive() -> None:
    rng = np.random.default_rng(0)
    windows = [rng.normal(size=60) for _ in range(5)]
    cfg = ZigzagConfig(embed_dim=3, embed_lag=5)
    eps = estimate_epsilon(windows, cfg, quantile=0.3)
    assert eps > 0.0
