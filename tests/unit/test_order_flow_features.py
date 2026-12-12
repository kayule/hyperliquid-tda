"""Tests for features.order_flow."""

from __future__ import annotations

import math

import polars as pl

from tda_reversals.features.order_flow import compute_order_flow_features

US = 1_000_000


def test_run_length_alternating_signs() -> None:
    """Trades alternate buy/sell -> current run length should always be 1 at end."""
    trades = pl.DataFrame(
        {
            "timestamp": [i * US for i in range(1, 11)],
            "side": ["buy", "sell"] * 5,
            "price": [100.0] * 10,
            "amount": [1.0] * 10,
        }
    )
    subs = pl.DataFrame({"timestamp": [11 * US]})
    out = compute_order_flow_features(trades, subs)
    assert out["current_run_length"].to_list() == [1]


def test_run_length_long_streak() -> None:
    """5 sells then 3 buys -> current run length = 3 at end."""
    trades = pl.DataFrame(
        {
            "timestamp": [i * US for i in range(1, 9)],
            "side": ["sell"] * 5 + ["buy"] * 3,
            "price": [100.0] * 8,
            "amount": [2.0] * 8,
        }
    )
    subs = pl.DataFrame({"timestamp": [9 * US]})
    out = compute_order_flow_features(trades, subs)
    assert out["current_run_length"].to_list() == [3]
    # current run volume = 3 trades * sign(+1) * 100 * 2 = +600
    assert out["current_run_volume"].to_list() == [600.0]


def test_time_since_last_flip() -> None:
    """Five sells at t=1..5, then three buys at t=6..8; submission at t=9.

    The last flip is between t=5 and t=6. The implementation uses t_trades[k+1],
    where k is the index of the last opposite-sign trade: here k=4 (the t=5
    sell), so t_trades[5] = 6 and time_since_last_sign_flip_us = (9 - 6) * US.
    """
    trades = pl.DataFrame(
        {
            "timestamp": [i * US for i in range(1, 9)],
            "side": ["sell"] * 5 + ["buy"] * 3,
            "price": [100.0] * 8,
            "amount": [1.0] * 8,
        }
    )
    subs = pl.DataFrame({"timestamp": [9 * US]})
    out = compute_order_flow_features(trades, subs)
    assert out["time_since_last_sign_flip_us"].to_list() == [3 * US]


def test_autocorr_perfect_persistence() -> None:
    """All trades have the same sign, so the autocorrelation is defined as 0.

    This is the std=0 case of the implementation.
    """
    trades = pl.DataFrame(
        {
            "timestamp": [i * US for i in range(1, 21)],
            "side": ["buy"] * 20,
            "price": [100.0] * 20,
            "amount": [1.0] * 20,
        }
    )
    subs = pl.DataFrame({"timestamp": [21 * US]})
    out = compute_order_flow_features(trades, subs)
    assert out["sign_autocorr_10_trades"].to_list() == [0.0]


def test_autocorr_perfect_alternation() -> None:
    """Perfectly alternating signs -> lag-1 autocorr = -1."""
    trades = pl.DataFrame(
        {
            "timestamp": [i * US for i in range(1, 21)],
            "side": ["buy", "sell"] * 10,
            "price": [100.0] * 20,
            "amount": [1.0] * 20,
        }
    )
    subs = pl.DataFrame({"timestamp": [21 * US]})
    out = compute_order_flow_features(trades, subs)
    assert out["sign_autocorr_10_trades"].to_list()[0] == -1.0


def test_nan_when_insufficient_history() -> None:
    """If <2 trades preceded, all autocorrs NaN."""
    trades = pl.DataFrame(
        {
            "timestamp": [1 * US],
            "side": ["buy"],
            "price": [100.0],
            "amount": [1.0],
        }
    )
    subs = pl.DataFrame({"timestamp": [2 * US]})
    out = compute_order_flow_features(trades, subs)
    assert math.isnan(out["sign_autocorr_10_trades"].to_list()[0])
