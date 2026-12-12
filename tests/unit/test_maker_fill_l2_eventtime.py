"""Hand-checked scenarios for the event-time Albers label.

Covers the exact-paper construction added in maker_fill_l2:
- event_ret_bps: signed return between the order's limit price and the
  same-side top price at the first post-fill mid change
- apply_albers_label_eventtime: phi=1 iff filled and event_ret > 0;
  unfilled => 0; filled-without-observable-change => null

Same fixture style as test_maker_fill_l2: tiny in-memory frames with
hand-computed expectations.
"""

from __future__ import annotations

import polars as pl
import pytest

from tda_reversals.backtest.maker_fill_l2 import (
    L2FillConfig,
    apply_albers_label_eventtime,
    simulate_maker_fills,
)

US = 1_000_000

CFG = L2FillConfig(
    submission_grid_us=10 * US,
    max_lifetime_us=60 * US,
    drift_horizon_us=5 * US,
    tick_size=0.1,
)


def bbo_frame(rows: list[tuple[int, float, float, float, float]]) -> pl.DataFrame:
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
    return pl.DataFrame(
        {
            "timestamp": pl.Series([r[0] for r in rows], dtype=pl.Int64),
            "side": [r[1] for r in rows],
            "price": [r[2] for r in rows],
            "amount": [r[3] for r in rows],
        }
    )


def run_one(bbo: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    fills = simulate_maker_fills(
        bbo, trades, CFG, grid_start_us=1 * US, grid_end_us=1 * US + 1
    )
    return apply_albers_label_eventtime(fills)


# Base book at t=0: bid 100.0 x 10, ask 100.1 x 5; mid = 100.05.
BASE = (0, 100.0, 10.0, 100.1, 5.0)


def test_buy_fill_then_favorable_first_change() -> None:
    """Buy fills at 100.0 (queue 10 consumed by sells at t=2s,3s).

    First mid change after fill: t=7s, book moves up to bid 100.2/ask 100.3.
    Same-side (bid) price at T' = 100.2 > limit 100.0
    -> event_ret = +(100.2/100.0 - 1)*1e4 = +20 bps -> label 1.
    """
    bbo = bbo_frame([BASE, (7 * US, 100.2, 1.0, 100.3, 1.0)])
    trades = trades_frame(
        [
            (2 * US, "sell", 100.0, 6.0),
            (3 * US, "sell", 100.0, 5.0),  # cum 11 > queue 10 -> buy fills at t=3s
        ]
    )
    out = run_one(bbo, trades)
    buy = out.filter(pl.col("side") == "buy")
    assert buy["filled"].to_list() == [True]
    assert buy["event_ret_bps"].to_list()[0] == pytest.approx(20.0, abs=1e-9)
    assert buy["label_eventtime"].to_list() == [1]


def test_buy_fill_then_adverse_first_change() -> None:
    """Same fill; first mid change goes down (bid 99.8/ask 99.9).

    Same-side price at T' = 99.8 < 100.0 -> event_ret = -20 bps -> label 0.
    """
    bbo = bbo_frame([BASE, (7 * US, 99.8, 1.0, 99.9, 1.0)])
    trades = trades_frame(
        [
            (2 * US, "sell", 100.0, 6.0),
            (3 * US, "sell", 100.0, 5.0),
        ]
    )
    out = run_one(bbo, trades)
    buy = out.filter(pl.col("side") == "buy")
    assert buy["filled"].to_list() == [True]
    assert buy["event_ret_bps"].to_list()[0] == pytest.approx(-20.0, abs=1e-9)
    assert buy["label_eventtime"].to_list() == [0]


def test_sell_fill_mirror_favorable() -> None:
    """Sell order at ask 100.1 fills via taker buys; first mid change down.

    Same-side (ask) at T' = 99.9 < limit 100.1; sgn(sell) = -1
    -> event_ret = -(99.9/100.1 - 1)*1e4 = +19.98 bps -> label 1.
    """
    bbo = bbo_frame([BASE, (7 * US, 99.8, 1.0, 99.9, 1.0)])
    trades = trades_frame(
        [
            (2 * US, "buy", 100.1, 3.0),
            (3 * US, "buy", 100.1, 3.0),  # cum 6 > queue 5 -> sell fills
        ]
    )
    out = run_one(bbo, trades)
    sell = out.filter(pl.col("side") == "sell")
    assert sell["filled"].to_list() == [True]
    expected = -(99.9 / 100.1 - 1.0) * 1e4
    assert sell["event_ret_bps"].to_list()[0] == pytest.approx(expected, abs=1e-9)
    assert sell["label_eventtime"].to_list() == [1]


def test_unfilled_order_is_labeled_zero() -> None:
    """Paper semantics: unfilled orders are phi=0, not null.

    No trades at all -> both orders expire -> label 0, event_ret null.
    """
    bbo = bbo_frame([BASE, (7 * US, 100.0, 10.0, 100.1, 5.0)])
    out = run_one(bbo, trades_frame([(90 * US, "sell", 99.0, 1.0)]))
    assert out["filled"].to_list() == [False, False]
    assert out["label_eventtime"].to_list() == [0, 0]
    assert out["event_ret_bps"].to_list() == [None, None]


def test_filled_but_no_mid_change_in_frame_is_null() -> None:
    """Buy fills but the mid never changes inside the provided frame.

    Then event_ret is null and the label is null (excluded), not 0.
    """
    bbo = bbo_frame([BASE, (50 * US, 100.0, 10.0, 100.1, 5.0)])  # same mid
    trades = trades_frame(
        [
            (2 * US, "sell", 100.0, 6.0),
            (3 * US, "sell", 100.0, 5.0),
        ]
    )
    out = run_one(bbo, trades)
    buy = out.filter(pl.col("side") == "buy")
    assert buy["filled"].to_list() == [True]
    assert buy["event_ret_bps"].to_list() == [None]
    assert buy["label_eventtime"].to_list() == [None]


def test_sweep_fill_change_at_fill_counts() -> None:
    """A sweep through the level moves the mid at the fill itself.

    The next snapshot reflects the new book. T' >= T per the paper: that change
    is the first post-fill change (adverse by construction for the maker).
    Buy at bid 100.0 swept by a sell at 99.8 (t=2s); snapshot at 2s shows
    bid 99.8/ask 99.9 -> same-side at T' = 99.8 -> event_ret = -20 bps,
    label 0.
    """
    bbo = bbo_frame([BASE, (2 * US, 99.8, 5.0, 99.9, 5.0)])
    trades = trades_frame([(2 * US, "sell", 99.8, 1.0)])  # trade-through
    out = run_one(bbo, trades)
    buy = out.filter(pl.col("side") == "buy")
    assert buy["filled"].to_list() == [True]
    assert buy["fill_is_sweep"].to_list() == [True]
    assert buy["event_ret_bps"].to_list()[0] == pytest.approx(-20.0, abs=1e-9)
    assert buy["label_eventtime"].to_list() == [0]


def test_opp_queue_emitted_correctly() -> None:
    """Buy order's opposite queue = ask size (5); sell's = bid size (10)."""
    bbo = bbo_frame([BASE])
    out = simulate_maker_fills(
        bbo,
        trades_frame([(90 * US, "sell", 99.0, 1.0)]),
        CFG,
        grid_start_us=1 * US,
        grid_end_us=1 * US + 1,
    )
    buy = out.filter(pl.col("side") == "buy")
    sell = out.filter(pl.col("side") == "sell")
    assert buy["queue_at_submission"].to_list() == [10.0]
    assert buy["opp_queue_at_submission"].to_list() == [5.0]
    assert sell["queue_at_submission"].to_list() == [5.0]
    assert sell["opp_queue_at_submission"].to_list() == [10.0]
