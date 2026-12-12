"""Hand-checked scenarios for the batch L2 maker-fill engine.

Mirrors the test_toy_simulator approach: tiny in-memory frames with
hand-computed expected outcomes. Any change to maker_fill_l2 semantics
must keep these green.
"""

from __future__ import annotations

import polars as pl
import pytest

from tda_reversals.backtest.maker_fill_l2 import (
    L2FillConfig,
    apply_albers_label,
    calibrate_label_delta,
    simulate_maker_fills,
)

DELTA_BPS = 2.0  # materiality threshold used in label tests

US = 1_000_000  # microseconds per second

CFG = L2FillConfig(
    submission_grid_us=10 * US,
    max_lifetime_us=60 * US,
    drift_horizon_us=5 * US,
    tick_size=0.1,
)


def bbo_frame(rows: list[tuple[int, float, float, float, float]]) -> pl.DataFrame:
    """Build a BBO frame from (ts, bid_price, bid_amount, ask_price, ask_amount)."""
    return pl.DataFrame(
        {
            "timestamp": pl.Series([r[0] for r in rows], dtype=pl.Int64),
            "bid_price": [r[1] for r in rows],
            "bid_amount": [r[2] for r in rows],
            "ask_price": [r[3] for r in rows],
            "ask_amount": [r[4] for r in rows],
        }
    )


def trades_frame(rows: list[tuple[int, str, float, float]]) -> pl.DataFrame:
    """Build a trades frame from (timestamp, taker_side, price, amount) rows."""
    return pl.DataFrame(
        {
            "timestamp": pl.Series([r[0] for r in rows], dtype=pl.Int64),
            "side": [r[1] for r in rows],
            "price": [r[2] for r in rows],
            "amount": [r[3] for r in rows],
        }
    )


def run_single_grid_point(bbo: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """One grid point at t=1s -> two submissions (buy + sell), labelled."""
    fills = simulate_maker_fills(
        bbo, trades, CFG, grid_start_us=1 * US, grid_end_us=1 * US + 1
    )
    return apply_albers_label(fills, DELTA_BPS)


# Base book at t=0: bid 100.0 x 10, ask 100.1 x 5; mid = 100.05;
# L1 imbalance = (10 - 5) / 15 = +1/3 (bid-heavy).
BASE_BBO_ROW = (0, 100.0, 10.0, 100.1, 5.0)


def test_buy_fill_by_queue_consumption_no_reversal() -> None:
    bbo = bbo_frame(
        [
            BASE_BBO_ROW,
            # mid rises after the fill: drift sign = +1 = imbalance sign
            (7 * US, 100.2, 1.0, 100.3, 1.0),  # mid 100.25
        ]
    )
    trades = trades_frame(
        [
            (2 * US, "sell", 100.0, 6.0),  # cum at-level = 6 <= queue 10
            (3 * US, "sell", 100.0, 5.0),  # cum = 11 > 10 -> fill here
        ]
    )
    out = run_single_grid_point(bbo, trades)
    buy = out.filter(pl.col("side") == "buy").row(0, named=True)

    assert buy["queue_at_submission"] == 10.0
    assert buy["imbalance_at_submission"] == pytest.approx(1 / 3)
    assert buy["filled"] is True
    assert buy["fill_time_us"] == 3 * US
    assert buy["fill_is_sweep"] is False
    # drift: mid goes 100.05 -> 100.25 = +19.99 bps; imbalance +1/3
    # same signs -> momentum continuation, NOT a reversal (material or not)
    assert buy["drift_bps"] == pytest.approx((100.25 - 100.05) / 100.05 * 1e4)
    assert buy["label"] == 0


def test_buy_fill_by_sweep() -> None:
    bbo = bbo_frame([BASE_BBO_ROW, (7 * US, 100.2, 1.0, 100.3, 1.0)])
    trades = trades_frame(
        [
            # one tiny sell strictly through the bid level -> level swept
            (2 * US, "sell", 99.8, 0.1),
        ]
    )
    out = run_single_grid_point(bbo, trades)
    buy = out.filter(pl.col("side") == "buy").row(0, named=True)

    assert buy["filled"] is True
    assert buy["fill_time_us"] == 2 * US
    assert buy["fill_is_sweep"] is True


def test_buy_expires_unfilled() -> None:
    bbo = bbo_frame([BASE_BBO_ROW])
    trades = trades_frame(
        [
            (2 * US, "sell", 100.0, 4.0),  # cum 4 <= 10, no sweep
            # next consuming trade is past max_lifetime (61s after t0=1s)
            (63 * US, "sell", 100.0, 50.0),
        ]
    )
    out = run_single_grid_point(bbo, trades)
    buy = out.filter(pl.col("side") == "buy").row(0, named=True)

    assert buy["filled"] is False
    assert buy["fill_time_us"] is None
    assert buy["drift_bps"] is None
    assert buy["label"] is None


def test_sell_fill_reversal_label() -> None:
    bbo = bbo_frame(
        [
            BASE_BBO_ROW,
            # mid falls after the fill: drift sign = -1 != imbalance sign +1
            (6 * US, 99.8, 1.0, 99.9, 1.0),  # mid 99.85
        ]
    )
    trades = trades_frame(
        [
            (2 * US, "buy", 100.1, 6.0),  # cum 6 > ask queue 5 -> fill
        ]
    )
    out = run_single_grid_point(bbo, trades)
    sell = out.filter(pl.col("side") == "sell").row(0, named=True)

    assert sell["filled"] is True
    assert sell["fill_time_us"] == 2 * US
    assert sell["drift_bps"] == pytest.approx((99.85 - 100.05) / 100.05 * 1e4)
    # bid-heavy book at submission, mid fell ~20 bps (>= 2 bps materiality)
    # against the imbalance -> reversal
    assert sell["label"] == 1


def test_zero_drift_is_not_a_reversal() -> None:
    bbo = bbo_frame([BASE_BBO_ROW])  # mid never changes
    trades = trades_frame([(2 * US, "sell", 100.0, 11.0)])
    out = run_single_grid_point(bbo, trades)
    buy = out.filter(pl.col("side") == "buy").row(0, named=True)

    assert buy["filled"] is True
    assert buy["drift_bps"] == pytest.approx(0.0)
    # immaterial (zero) drift: the maker is not adversely selected ->
    # counted as non-reversal; the denominator is all filled orders
    assert buy["label"] == 0


def test_small_adverse_drift_below_materiality_is_not_a_reversal() -> None:
    bbo = bbo_frame(
        [
            BASE_BBO_ROW,
            # mid falls only ~1 bps: against imbalance but immaterial
            (6 * US, 99.99, 1.0, 100.09, 1.0),  # mid 100.04
        ]
    )
    trades = trades_frame([(2 * US, "sell", 100.0, 11.0)])
    out = run_single_grid_point(bbo, trades)
    buy = out.filter(pl.col("side") == "buy").row(0, named=True)

    assert buy["filled"] is True
    assert buy["drift_bps"] == pytest.approx((100.04 - 100.05) / 100.05 * 1e4)
    assert abs(buy["drift_bps"]) < DELTA_BPS
    assert buy["label"] == 0


def test_calibrate_label_delta_matches_target_rate() -> None:
    # 20 labelable fills, all bid-heavy (imb > 0): 3 material adverse
    # (-5 bps), 7 small adverse (-0.5 bps), 10 with the imbalance (+3 bps).
    # Exactly 3/20 = 15% are material-adverse for any delta in (0.5, 5].
    n = 20
    drifts = [-5.0] * 3 + [-0.5] * 7 + [3.0] * 10
    fills = pl.DataFrame(
        {
            "timestamp": pl.Series(range(n), dtype=pl.Int64),
            "filled": [True] * n,
            "drift_bps": drifts,
            "imbalance_at_submission": [0.5] * n,
        }
    )
    delta = calibrate_label_delta(fills, target_rate=0.15)
    assert 0.5 < delta <= 5.0

    labelled = apply_albers_label(fills, delta)
    rate = labelled["label"].mean()
    assert rate == pytest.approx(0.15)


def test_trades_at_submission_instant_are_excluded() -> None:
    bbo = bbo_frame([BASE_BBO_ROW])
    trades = trades_frame(
        [
            (1 * US, "sell", 100.0, 100.0),  # exactly at t0 -> not counted
            (2 * US, "sell", 100.0, 4.0),  # insufficient on its own
        ]
    )
    out = run_single_grid_point(bbo, trades)
    buy = out.filter(pl.col("side") == "buy").row(0, named=True)

    assert buy["filled"] is False


def test_opposite_side_trades_do_not_consume() -> None:
    bbo = bbo_frame([BASE_BBO_ROW])
    trades = trades_frame(
        [
            # taker buys do not consume the resting bid queue
            (2 * US, "buy", 100.0, 50.0),
        ]
    )
    out = run_single_grid_point(bbo, trades)
    buy = out.filter(pl.col("side") == "buy").row(0, named=True)

    assert buy["filled"] is False
