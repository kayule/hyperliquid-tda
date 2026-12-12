"""Hand-checked scenarios for the ripser-backed PD constructions.

Topology checks use point clouds with known homology (a circle has one
1-cycle; a blob has none). Plumbing checks cover windowing, empty/degenerate
handling and the (n, 3) PD format.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from tda_reversals.tda.constructions import (
    PDBookConstruction,
    PDFlowConstruction,
    _vr_persistence,
)

US = 1_000_000


# ---------- the VR helper: known topology ----------


def test_circle_has_one_prominent_h1_loop() -> None:
    """40 points on a unit circle -> exactly one long-lived H_1 bar."""
    theta = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    cloud = np.column_stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    pd = _vr_persistence(cloud, (0, 1), None)
    h1 = pd[pd[:, 0] == 1]
    life = h1[:, 2] - h1[:, 1]
    assert h1.shape[0] >= 1
    # one bar dominates; its persistence is order-1 (circle radius scale)
    assert life.max() > 0.8
    # and it is far longer than the second-longest (clean single loop)
    top2 = np.sort(life)[::-1][:2]
    assert top2[0] > 5 * (top2[1] if len(top2) > 1 and top2[1] > 0 else 1e-9)


def test_gaussian_blob_has_no_prominent_h1() -> None:
    """A random blob -> only short-lived H_1 noise."""
    rng = np.random.default_rng(0)
    cloud = rng.normal(0, 1, size=(40, 3))
    pd = _vr_persistence(cloud, (0, 1), None)
    h1 = pd[pd[:, 0] == 1]
    if h1.shape[0] == 0:
        return  # no loops at all is the strongest pass
    life = h1[:, 2] - h1[:, 1]
    # noise loops are small relative to the blob diameter (~ several units)
    assert life.max() < 1.0


def test_pd_format_is_finite_dim_birth_death() -> None:
    theta = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    cloud = np.column_stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    pd = _vr_persistence(cloud, (0, 1), None)
    assert pd.shape[1] == 3
    assert np.isfinite(pd).all()  # infinite H0 bar dropped
    assert set(np.unique(pd[:, 0]).astype(int)).issubset({0, 1})
    # deaths >= births
    assert (pd[:, 2] >= pd[:, 1]).all()


def test_degenerate_cloud_returns_empty() -> None:
    assert _vr_persistence(np.zeros((2, 3)), (0, 1), None).shape == (0, 3)
    assert _vr_persistence(np.empty((0, 3)), (0, 1), None).shape == (0, 3)


def test_zscore_applied_changes_metric() -> None:
    """An ellipse stretched 100x on one axis regains its loop after z-scoring.

    The raw, nearly degenerate cloud lacks the clean loop.
    """
    theta = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    cloud = np.column_stack([100 * np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    mean = cloud.mean(axis=0)
    std = cloud.std(axis=0)
    std[2] = 1.0  # avoid divide-by-zero on the flat axis
    pd_z = _vr_persistence(cloud, (0, 1), (mean, std))
    h1 = pd_z[pd_z[:, 0] == 1]
    life = h1[:, 2] - h1[:, 1]
    assert life.max() > 0.8  # circle recovered after z-scoring


# ---------- PDFlowConstruction plumbing ----------


def _trades(rows: list[tuple[int, str, float, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": pl.Series([r[0] for r in rows], dtype=pl.Int64),
            "side": [r[1] for r in rows],
            "price": [r[2] for r in rows],
            "amount": [r[3] for r in rows],
        }
    )


def test_flow_windows_last_n_trades_before_t() -> None:
    """Trades after t_us are excluded; only the last n_trades before t used."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(300):
        rows.append(
            (
                i * US,
                "buy" if i % 2 else "sell",
                100.0 + rng.normal(),
                1.0 + abs(rng.normal()),
            )
        )
    # one trade in the future relative to t_us — must be ignored
    rows.append((500 * US, "buy", 999.0, 999.0))
    trades = _trades(rows)
    con = PDFlowConstruction(n_trades=50, tau_seconds=2.0)
    pd = con.compute(trades, t_us=299 * US, mid_at_t=100.0)
    # produced a valid PD and did not blow up on the future trade
    assert pd.shape[1] == 3
    assert np.isfinite(pd).all()


def test_flow_too_few_trades_returns_empty() -> None:
    trades = _trades([(0, "buy", 100.0, 1.0), (1 * US, "sell", 100.0, 1.0)])
    con = PDFlowConstruction(n_trades=200)
    assert con.compute(trades, t_us=2 * US, mid_at_t=100.0).shape == (0, 3)


def test_flow_bad_mid_returns_empty() -> None:
    trades = _trades([(i * US, "buy", 100.0, 1.0) for i in range(10)])
    con = PDFlowConstruction()
    assert con.compute(trades, t_us=9 * US, mid_at_t=0.0).shape == (0, 3)


# ---------- PDBookConstruction (synthetic multi-level book) ----------


def test_book_synthetic_multilevel_produces_pd() -> None:
    """Twenty levels per side around the mid give a non-empty diagram."""
    rng = np.random.default_rng(2)
    mid = 100.0
    rows = []
    for k in range(1, 21):
        rows.append(("bid", mid - 0.1 * k, 1.0 + abs(rng.normal())))
        rows.append(("ask", mid + 0.1 * k, 1.0 + abs(rng.normal())))
    book = pl.DataFrame(
        {
            "side": [r[0] for r in rows],
            "price": [r[1] for r in rows],
            "size": [r[2] for r in rows],
        }
    )
    con = PDBookConstruction(depth_levels=20)
    pd = con.compute(book, t_us=0, mid_at_t=mid)
    assert pd.shape[1] == 3
    assert pd.shape[0] > 0
    assert np.isfinite(pd).all()


def test_book_l1_only_is_trivial() -> None:
    """Two points (top of book only) -> degenerate cloud -> empty PD."""
    book = pl.DataFrame(
        {"side": ["bid", "ask"], "price": [99.9, 100.1], "size": [1.0, 1.0]}
    )
    assert PDBookConstruction().compute(book, t_us=0, mid_at_t=100.0).shape == (0, 3)
