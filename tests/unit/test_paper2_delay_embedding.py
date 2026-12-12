"""Tests for paper2.delay_embedding — Takens embedding + windowed persistence."""

from __future__ import annotations

import numpy as np

from tda_reversals.paper2.delay_embedding import (
    WindowPDConfig,
    _ffill_bfill,
    average_mutual_information,
    delay_embed,
    select_lag_ami,
    window_pd_features,
)

US = 1_000_000


def test_delay_embed_values() -> None:
    x = np.arange(5, dtype=float)  # 0,1,2,3,4
    pts = delay_embed(x, dim=2, lag=1)
    assert pts.tolist() == [[0, 1], [1, 2], [2, 3], [3, 4]]


def test_delay_embed_dim3_lag2() -> None:
    x = np.arange(7, dtype=float)
    pts = delay_embed(x, dim=3, lag=2)
    # point i = (x[i], x[i+2], x[i+4]); m = 7 - 4 = 3
    assert pts.tolist() == [[0, 2, 4], [1, 3, 5], [2, 4, 6]]


def test_delay_embed_too_short_is_empty() -> None:
    x = np.arange(3, dtype=float)
    pts = delay_embed(x, dim=5, lag=2)
    assert pts.shape == (0, 5)


def test_ami_independent_low_dependent_high() -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(size=4000)
    ramp = np.linspace(0, 10, 4000)  # strongly dependent across small lags
    ami_noise = average_mutual_information(noise, lag=1)
    ami_ramp = average_mutual_information(ramp, lag=1)
    assert ami_ramp > ami_noise


def test_select_lag_finds_local_min_for_periodic() -> None:
    t = np.arange(2000)
    x = np.sin(2 * np.pi * t / 40.0)  # period 40
    lag = select_lag_ami(x, max_lag=30)
    # AMI of a sinusoid first dips near a quarter period (~10)
    assert 5 <= lag <= 15


def test_window_pd_detects_loop_from_sine() -> None:
    # A periodic signal delay-embedded forms a circle -> a persistent H1 loop.
    n = 400
    t = np.arange(n)
    x = np.sin(2 * np.pi * t / 20.0)  # period 20
    ts = (t * US).astype(np.int64)
    cfg = WindowPDConfig(
        embed_dim=2, embed_lag=5, window_steps=60, stride=20, homology_dims=(0, 1)
    )
    feats = window_pd_features(x, ts, cfg)
    assert feats.height > 0
    # sine windows should carry a non-trivial loop
    assert feats["h1_max_persistence"].max() > 0.5
    assert feats["h1_n_features"].max() >= 1.0


def test_window_pd_loop_stronger_than_noise() -> None:
    n = 400
    t = np.arange(n)
    sine = np.sin(2 * np.pi * t / 20.0)
    rng = np.random.default_rng(1)
    noise = rng.normal(size=n)
    ts = (t * US).astype(np.int64)
    cfg = WindowPDConfig(embed_dim=2, embed_lag=5, window_steps=60, stride=30)
    f_sine = window_pd_features(sine, ts, cfg)
    f_noise = window_pd_features(noise, ts, cfg)
    assert f_sine["h1_max_persistence"].max() > f_noise["h1_max_persistence"].max()


def test_window_pd_schema_and_timestamps() -> None:
    n = 200
    x = np.linspace(0, 1, n)
    ts = (np.arange(n) * US).astype(np.int64)
    cfg = WindowPDConfig(embed_dim=3, embed_lag=4, window_steps=50, stride=10)
    feats = window_pd_features(x, ts, cfg)
    for col in (
        "timestamp",
        "h0_max_persistence",
        "h1_persistence_entropy",
        "h0_n_features",
        "h1_total_persistence",
    ):
        assert col in feats.columns
    # timestamps are a subset of the grid, strictly increasing
    tsl = feats["timestamp"].to_list()
    assert tsl == sorted(tsl)
    assert all(v in set(ts.tolist()) for v in tsl)


def test_ffill_bfill() -> None:
    x = np.array([np.nan, 1.0, np.nan, np.nan, 4.0, np.nan])
    out = _ffill_bfill(x)
    assert out.tolist() == [1.0, 1.0, 1.0, 1.0, 4.0, 4.0]
