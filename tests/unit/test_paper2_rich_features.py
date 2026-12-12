"""Tests for paper2.rich_features + the sampled-landscape vectorizer."""

from __future__ import annotations

import numpy as np

from tda_reversals.paper2.delay_embedding import WindowPDConfig, window_pd_features
from tda_reversals.paper2.rich_features import (
    RichBlockConfig,
    build_rich_block,
    calibrate_rich,
    window_pd_diagrams,
)
from tda_reversals.tda.vectorization import (
    LandscapeCalibration,
    landscape_samples,
    scalar_summaries,
)

US = 1_000_000


def _pd(rows):
    return np.array(rows, dtype=np.float64) if rows else np.empty((0, 3))


def test_landscape_single_bar_hand_case():
    pd = _pd([[0, 0.0, 2.0]])
    cal = LandscapeCalibration(t_min=0.0, t_max=2.0, k_landscapes=2, m_points=5)
    v = landscape_samples(pd, 0, cal).reshape(2, 5)
    assert np.allclose(v[0], [0.0, 0.5, 1.0, 0.5, 0.0])  # lambda_1 triangle
    assert np.allclose(v[1], 0.0)  # lambda_2 = 0, one bar


def test_landscape_second_landscape():
    pd = _pd([[0, 0.0, 2.0], [0, 1.0, 3.0]])
    cal = LandscapeCalibration(t_min=0.0, t_max=3.0, k_landscapes=2, m_points=7)
    v = landscape_samples(pd, 0, cal).reshape(2, 7)
    # grid point t=1.5: both triangles give min(1.5-b, d-1.5) = 0.5
    assert abs(v[0][3] - 0.5) < 1e-12
    assert abs(v[1][3] - 0.5) < 1e-12
    # empty dim -> zeros
    assert np.allclose(landscape_samples(pd, 1, cal), 0.0)


def test_window_pd_diagrams_matches_registered_scalars():
    rng = np.random.default_rng(0)
    n = 400
    values = rng.standard_normal(n).cumsum()
    ts = (np.arange(n) * US).astype(np.int64)
    cfg = WindowPDConfig(embed_dim=3, embed_lag=2, window_steps=60, stride=20)
    ref = window_pd_features(values, ts, cfg)
    ts_pd, pds = window_pd_diagrams(values, ts, cfg)
    assert ts_pd.tolist() == ref["timestamp"].to_list()  # same windows evaluated
    for r, pd in enumerate(pds):  # same diagrams -> same scalars
        for d in (0, 1):
            s = scalar_summaries(pd, d)
            for k, v in s.items():
                assert abs(v - ref[f"h{d}_{k}"][r]) < 1e-12


def test_build_rich_block_shapes_and_frozen_calibration():
    rng = np.random.default_rng(1)
    pds = [
        _pd([[0, 0.0, float(rng.uniform(0.5, 2.0))], [1, 0.2, 0.9]]) for _ in range(30)
    ]
    rcfg = RichBlockConfig(pi_resolution=5, k_landscapes=2, m_points=4)
    cal = calibrate_rich(pds[:20], rcfg)  # freeze on "train"
    X = build_rich_block(pds, cal, rcfg)
    width = 2 * (25 + 8)
    assert X.shape == (30, width)
    assert np.isfinite(X).all()
    # empty diagram vectorizes to zeros
    Xe = build_rich_block([_pd([])], cal, rcfg)
    assert np.allclose(Xe, 0.0)
    # calibration is frozen: transforming new diagrams reuses train grids
    far = _pd([[0, 100.0, 200.0]])  # far outside the train birth range
    Xf = build_rich_block([far], cal, rcfg)
    pi_part = Xf[0, :25]
    assert pi_part.max() < 1e-6  # gaussian mass falls off the frozen grid
