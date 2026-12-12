"""PD_path helpers shared by the Hyperliquid PD_path eligibility scripts.

Takens delay embedding of mid-price returns and the Vietoris-Rips diagnostics of
the registered PD_path eligibility probe (128-length mid window, d=3, tau=1).
"""

from __future__ import annotations

import numpy as np
import ripser

WINDOW_LENGTH = 128
EMBEDDING_DIM = 3
EMBEDDING_TAU = 1


def takens_embedding(returns: np.ndarray, d: int, tau: int) -> np.ndarray:
    """Build a delay embedding: each row is (r[i], r[i+tau], ..., r[i+(d-1)*tau])."""
    n = len(returns) - (d - 1) * tau
    if n <= 0:
        return np.empty((0, d))
    return np.stack([returns[i * tau : i * tau + n] for i in range(d)], axis=1)


def compute_pd_path_diagnostics(mid_series: np.ndarray) -> dict[str, float]:
    """Build PD_path from a 128-length mid sequence and return scalar diagnostics."""
    if len(mid_series) < WINDOW_LENGTH:
        return {
            "h1_max_persistence": 0.0,
            "h1_count": 0,
            "h0_max_persistence": 0.0,
            "is_trivial": True,
        }
    # 127 returns from 128 prices
    returns = np.diff(mid_series[-WINDOW_LENGTH:])
    cloud = takens_embedding(returns, EMBEDDING_DIM, EMBEDDING_TAU)
    if len(cloud) < 3:
        return {
            "h1_max_persistence": 0.0,
            "h1_count": 0,
            "h0_max_persistence": 0.0,
            "is_trivial": True,
        }
    diagrams = ripser.ripser(cloud, maxdim=1)["dgms"]
    h0, h1 = diagrams[0], diagrams[1]
    h0_persist = h0[:, 1] - h0[:, 0]
    h0_persist = h0_persist[np.isfinite(h0_persist)]
    h1_persist = h1[:, 1] - h1[:, 0]
    return {
        "h1_max_persistence": float(h1_persist.max()) if len(h1_persist) > 0 else 0.0,
        "h1_count": len(h1_persist),
        "h0_max_persistence": float(h0_persist.max()) if len(h0_persist) > 0 else 0.0,
        "is_trivial": bool(len(h1_persist) == 0),
    }
