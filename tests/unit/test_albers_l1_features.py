"""Hand-checked scenario for the BBO-computable Albers feature subset."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from tda_reversals.features.albers_l1 import (
    ALBERS_L1_FEATURE_COUNT,
    compute_albers_l1_features,
)

US = 1_000_000

BBO = pl.DataFrame(
    {
        "timestamp": pl.Series([0, 2 * US, 4 * US], dtype=pl.Int64),
        "bid_price": [100.0, 100.1, 100.0],
        "bid_amount": [10.0, 4.0, 8.0],
        "ask_price": [100.1, 100.2, 100.1],
        "ask_amount": [5.0, 6.0, 8.0],
    }
)
# mids: 100.05, 100.15, 100.05

TRADES = pl.DataFrame(
    {
        "timestamp": pl.Series([1 * US, 3 * US, 3_500_000], dtype=pl.Int64),
        "side": ["buy", "sell", "buy"],
        "price": [100.1, 100.0, 100.2],
        "amount": [2.0, 1.0, 0.5],
    }
)
# notionals: 200.2 (buy), 100.0 (sell), 50.1 (buy)

SUB = pl.DataFrame({"timestamp": pl.Series([5 * US], dtype=pl.Int64)})


@pytest.fixture(scope="module")
def row() -> dict:
    out = compute_albers_l1_features(BBO, TRADES, SUB)
    return out.row(0, named=True)


def test_feature_count(row: dict) -> None:
    feature_cols = [c for c in row if c != "timestamp"]
    assert len(feature_cols) == ALBERS_L1_FEATURE_COUNT == 53


def test_top_of_book_state(row: dict) -> None:
    # as-of t=5s -> BBO row at t=4s: 100.0 x 8 | 100.1 x 8, mid 100.05
    assert row["spread_bps"] == pytest.approx(0.1 / 100.05 * 1e4)
    assert row["imbalance_l1"] == pytest.approx(0.0)
    assert row["log_l1_size_ratio"] == pytest.approx(0.0)
    # symmetric sizes -> microprice == mid
    assert row["microprice_dev_bps"] == pytest.approx(0.0)
    assert row["log1p_l1_total_size"] == pytest.approx(math.log1p(16.0))


def test_trade_aggregates(row: dict) -> None:
    # 10s window: all 3 trades
    assert row["log1p_trade_count_10s"] == pytest.approx(math.log1p(3))
    total = 200.2 + 100.0 + 50.1
    signed = 200.2 - 100.0 + 50.1
    assert row["log1p_trade_notional_10s"] == pytest.approx(math.log1p(total))
    assert row["flow_imbalance_10s"] == pytest.approx(signed / total)
    assert row["buy_share_10s"] == pytest.approx(2 / 3)
    # 2s window is half-open (3s, 5s]: the sell at exactly 3s is excluded,
    # only the 3.5s buy remains
    assert row["log1p_trade_count_2s"] == pytest.approx(math.log1p(1))
    assert row["flow_imbalance_2s"] == pytest.approx(1.0)
    assert row["buy_share_2s"] == pytest.approx(1.0)
    # 100ms window: empty -> count 0, ratios NaN (null in polars)
    assert row["log1p_trade_count_100ms"] == pytest.approx(0.0)
    assert row["flow_imbalance_100ms"] is None or math.isnan(
        row["flow_imbalance_100ms"]
    )
    assert row["buy_share_100ms"] is None or math.isnan(row["buy_share_100ms"])


def test_bbo_update_stats(row: dict) -> None:
    move1 = abs(100.15 - 100.05) / 100.05 * 1e4
    move2 = abs(100.05 - 100.15) / 100.15 * 1e4
    assert row["log1p_bbo_updates_10s"] == pytest.approx(math.log1p(3))
    assert row["log1p_mid_changes_10s"] == pytest.approx(math.log1p(2))
    assert row["abs_mid_move_bps_10s"] == pytest.approx(move1 + move2)


def test_volatility(row: dict) -> None:
    r1 = math.log(100.15 / 100.05)
    r2 = math.log(100.05 / 100.15)
    # 5s window (0, 5]: updates at 2s and 4s carry the two returns
    assert row["rv_bps_5s"] == pytest.approx(math.sqrt(r1**2 + r2**2) * 1e4)
    assert row["range_bps_5s"] == pytest.approx((100.15 - 100.05) / 100.05 * 1e4)
    # 30s window covers all updates; first return contribution is zero
    assert row["rv_bps_30s"] == pytest.approx(math.sqrt(r1**2 + r2**2) * 1e4)
    assert row["range_bps_30s"] == pytest.approx((100.15 - 100.05) / 100.05 * 1e4)
    # 1s window is half-open (4s, 5s]: the t=4s update sits on the boundary
    # and is excluded -> empty window -> NaN
    v = row["rv_bps_1s"]
    assert v is None or math.isnan(v)
    v = row["range_bps_1s"]
    assert v is None or math.isnan(v)


def test_momentum(row: dict) -> None:
    # mid is 100.05 both now and 1s/5s ago -> zero momentum
    assert row["mid_momentum_bps_1s"] == pytest.approx(0.0)
    assert row["mid_momentum_bps_5s"] == pytest.approx(0.0)
    # 30s ago precedes the first BBO snapshot -> NaN
    v = row["mid_momentum_bps_30s"]
    assert v is None or math.isnan(v)


def test_submission_before_first_bbo_is_nan() -> None:
    sub = pl.DataFrame({"timestamp": pl.Series([-1], dtype=pl.Int64)})
    out = compute_albers_l1_features(BBO, TRADES, sub).row(0, named=True)
    v = out["spread_bps"]
    assert v is None or (isinstance(v, float) and np.isnan(v))
