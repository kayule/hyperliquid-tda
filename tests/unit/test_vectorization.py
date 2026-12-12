"""Hand-computed checks for PD vectorization."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tda_reversals.tda.vectorization import (
    calibrate_persistence_image,
    persistence_image,
    persistence_landscape_norms,
    scalar_summaries,
    vectorize_pd,
)


def _pd(rows: list[tuple[int, float, float]]) -> np.ndarray:
    """rows: (dim, birth, death)."""
    return np.array(rows, dtype=np.float64) if rows else np.empty((0, 3))


def test_scalar_summaries_known_pd() -> None:
    """Two H_1 bars, lifetimes 1.0 and 3.0.

    max = 3.0, total = 4.0, n = 2,
    entropy = -(0.25 ln0.25 + 0.75 ln0.75).
    """
    pd = _pd([(1, 0.0, 1.0), (1, 2.0, 5.0)])
    s = scalar_summaries(pd, dim=1)
    assert s["max_persistence"] == pytest.approx(3.0)
    assert s["total_persistence"] == pytest.approx(4.0)
    assert s["n_features"] == 2.0
    expected_entropy = -(0.25 * math.log(0.25) + 0.75 * math.log(0.75))
    assert s["persistence_entropy"] == pytest.approx(expected_entropy)


def test_scalar_summaries_empty_is_zero() -> None:
    s = scalar_summaries(_pd([]), dim=1)
    assert s == {
        "max_persistence": 0.0,
        "persistence_entropy": 0.0,
        "total_persistence": 0.0,
        "n_features": 0.0,
    }


def test_scalar_summaries_filters_by_dim() -> None:
    pd = _pd([(0, 0.0, 5.0), (1, 1.0, 2.0)])
    assert scalar_summaries(pd, dim=0)["max_persistence"] == pytest.approx(5.0)
    assert scalar_summaries(pd, dim=1)["max_persistence"] == pytest.approx(1.0)


def test_landscape_norms_single_tent() -> None:
    """One bar (b=0, d=2): first landscape is a tent peaking at x=1, height 1.

    L^1 = area = 1.0 ; L^2 = sqrt(integral tent^2) = sqrt(2/3).
    """
    pd = _pd([(1, 0.0, 2.0)])
    norms = persistence_landscape_norms(pd, dim=1, p_norms=(1.0, 2.0))
    assert norms["landscape_L1"] == pytest.approx(1.0, rel=1e-2)
    assert norms["landscape_L2"] == pytest.approx(math.sqrt(2.0 / 3.0), rel=1e-2)


def test_landscape_norms_empty_is_zero() -> None:
    norms = persistence_landscape_norms(_pd([]), dim=1)
    assert all(v == 0.0 for v in norms.values())


def test_persistence_image_shape_and_nonneg() -> None:
    train = [_pd([(1, 0.0, 2.0), (1, 0.5, 1.0)]), _pd([(1, 0.1, 3.0)])]
    cal = calibrate_persistence_image(train, dim=1, resolution=10)
    img = persistence_image(train[0], dim=1, calibration=cal)
    assert img.shape == (100,)
    assert (img >= 0).all()
    assert img.sum() > 0


def test_persistence_image_empty_is_zeros() -> None:
    train = [_pd([(1, 0.0, 2.0)])]
    cal = calibrate_persistence_image(train, dim=1, resolution=8)
    img = persistence_image(_pd([]), dim=1, calibration=cal)
    assert img.shape == (64,)
    assert (img == 0).all()


def test_calibration_frozen_extent() -> None:
    """The calibration fixes the image extent from the training diagrams.

    A validation diagram with a larger bar does not change the image grid.
    """
    train = [_pd([(1, 0.0, 1.0)])]
    cal = calibrate_persistence_image(train, dim=1, resolution=8)
    assert cal.pers_max == pytest.approx(1.0)
    # val PD with persistence 10 still renders on the train grid without error
    img = persistence_image(_pd([(1, 0.0, 10.0)]), dim=1, calibration=cal)
    assert img.shape == (64,)


def test_vectorize_pd_keys_prefixed() -> None:
    pd = _pd([(0, 0.0, 4.0), (1, 1.0, 2.0)])
    out = vectorize_pd(pd, construction_name="flow", dims=(0, 1))
    assert "flow_H0_max_persistence" in out
    assert "flow_H1_landscape_L2" in out
    assert "flow_H1_n_features" in out
    # no persistence image unless requested
    assert not any(k.endswith("_pi") for k in out)


def test_vectorize_pd_with_image() -> None:
    train = [_pd([(1, 0.0, 2.0)]), _pd([(0, 0.0, 3.0)])]
    cal = {
        0: calibrate_persistence_image(train, dim=0, resolution=6),
        1: calibrate_persistence_image(train, dim=1, resolution=6),
    }
    pd = _pd([(0, 0.0, 3.0), (1, 0.5, 1.5)])
    out = vectorize_pd(
        pd, construction_name="book", dims=(0, 1), pi_calibration=cal, include_pi=True
    )
    assert out["book_H1_pi"].shape == (36,)
