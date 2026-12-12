"""Batch L2 maker-fill simulation for synthetic submissions.

Generates synthetic maker order submissions on a fixed time grid (both sides,
priced at the prevailing best quote) and resolves their fills against the
historical tape with the L2 fill mechanics of the registered simulator
specification:

- queue position at submission is initialized as the displayed size at the
  order's price level (L2 timing approximation);
- the queue is consumed by opposite-side taker trades printed at the order's
  price level after submission;
- a trade printing strictly through the order's level (taker sell below our
  resting bid / taker buy above our resting ask) implies the level was swept,
  which fills the order immediately;
- an unfilled order expires after `max_lifetime_us`.

The order itself is treated as infinitesimally small (it fills when the queue
ahead is exhausted and at least one more trade unit prints), which matches the
label use case: the label needs fill times, not fill sizes.

Outputs per submission: queue and imbalance at submission, fill outcome and
the post-fill mid drift. The reversal labels are applied separately, by
`apply_albers_label_eventtime` (the Paper 1 primary label) and
`apply_albers_label` (the secondary materiality label, with its threshold
fixed on the training fold by `calibrate_label_delta`).

Paper 1 runs the simulation on the Hyperliquid archive, with the top of book
taken from the L2 snapshots.

Chunking contract: callers pass `bbo` and `trades` frames that cover
[grid_start, grid_end + max_lifetime_us + drift_horizon_us]; the module
generates submissions only inside [grid_start, grid_end). A driver script
iterates day-sized chunks with that pad.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

_REQUIRED_BBO = ("timestamp", "bid_price", "bid_amount", "ask_price", "ask_amount")
_REQUIRED_TRADES = ("timestamp", "side", "price", "amount")


@dataclass(frozen=True)
class L2FillConfig:
    """Configuration for the synthetic-submission fill simulation."""

    submission_grid_us: int = 30_000_000  # one submission pair every 30s
    max_lifetime_us: int = 60_000_000  # unfilled orders expire after 60s
    drift_horizon_us: int = 5_000_000  # post-fill mid drift window
    tick_size: float = 0.1  # price-level equality tolerance is tick/2


def simulate_maker_fills(
    bbo: pl.DataFrame,
    trades: pl.DataFrame,
    config: L2FillConfig,
    *,
    grid_start_us: int,
    grid_end_us: int,
) -> pl.DataFrame:
    """Simulate synthetic maker submissions on a time grid.

    Parameters
    ----------
    bbo : polars.DataFrame
        Top-of-book frame sorted by timestamp, covering the padded range.
    trades : polars.DataFrame
        Trades frame sorted by timestamp, covering the padded range.
    config : L2FillConfig
        Engine parameters.
    grid_start_us, grid_end_us : int
        Submissions are generated at grid_start_us, grid_start_us + grid, ...
        strictly below grid_end_us.

    Returns
    -------
    polars.DataFrame
        One row per submission (two per grid point: buy and sell) with
        columns timestamp, side, price, queue_at_submission,
        opp_queue_at_submission, imbalance_at_submission, filled,
        fill_time_us, fill_is_sweep, drift_bps (null when unfilled or with
        no top of book inside the horizon) and event_ret_bps (the Albers
        event-time return: signed return between the order's limit price and
        the same-side top-of-book price at the first post-fill mid change;
        null when unfilled or when no mid change occurs inside the frame).
    """
    for col in _REQUIRED_BBO:
        if col not in bbo.columns:
            raise ValueError(f"bbo missing column: {col}")
    for col in _REQUIRED_TRADES:
        if col not in trades.columns:
            raise ValueError(f"trades missing column: {col}")

    t_bbo = bbo["timestamp"].to_numpy()
    bid_p = bbo["bid_price"].to_numpy().astype(np.float64)
    ask_p = bbo["ask_price"].to_numpy().astype(np.float64)
    bid_a = bbo["bid_amount"].to_numpy().astype(np.float64)
    ask_a = bbo["ask_amount"].to_numpy().astype(np.float64)
    mid = (bid_p + ask_p) / 2.0

    t_tr = trades["timestamp"].to_numpy()
    side_tr = trades["side"].to_numpy()
    price_tr = trades["price"].to_numpy().astype(np.float64)
    amt_tr = trades["amount"].to_numpy().astype(np.float64)

    is_buy = side_tr == "buy"
    # taker sells consume resting bids; taker buys consume resting asks
    sell_idx = np.flatnonzero(~is_buy)
    buy_idx = np.flatnonzero(is_buy)
    t_sell, p_sell, a_sell = t_tr[sell_idx], price_tr[sell_idx], amt_tr[sell_idx]
    t_buy, p_buy, a_buy = t_tr[buy_idx], price_tr[buy_idx], amt_tr[buy_idx]

    half_tick = config.tick_size / 2.0

    grid = np.arange(
        grid_start_us, grid_end_us, config.submission_grid_us, dtype=np.int64
    )
    # BBO state as-of each grid point (last snapshot at or before t)
    bbo_pos = np.searchsorted(t_bbo, grid, side="right") - 1
    valid = bbo_pos >= 0
    grid = grid[valid]
    bbo_pos = bbo_pos[valid]

    g_bid_p = bid_p[bbo_pos]
    g_ask_p = ask_p[bbo_pos]
    g_bid_a = bid_a[bbo_pos]
    g_ask_a = ask_a[bbo_pos]
    book_ok = (g_bid_p > 0) & (g_ask_p > g_bid_p) & (g_bid_a > 0) & (g_ask_a > 0)
    grid = grid[book_ok]
    g_bid_p = g_bid_p[book_ok]
    g_ask_p = g_ask_p[book_ok]
    g_bid_a = g_bid_a[book_ok]
    g_ask_a = g_ask_a[book_ok]

    imb = (g_bid_a - g_ask_a) / (g_bid_a + g_ask_a)

    n = len(grid)
    rows_ts: list[int] = []
    rows_side: list[str] = []
    rows_price: list[float] = []
    rows_queue: list[float] = []
    rows_opp_queue: list[float] = []
    rows_imb: list[float] = []
    rows_filled: list[bool] = []
    rows_fill_ts: list[int | None] = []
    rows_sweep: list[bool] = []

    def resolve_fill(
        t0: int,
        price: float,
        queue: float,
        t_opp: np.ndarray,
        p_opp: np.ndarray,
        a_opp: np.ndarray,
        is_bid_side: bool,
    ) -> tuple[bool, int | None, bool]:
        """First time the queue ahead is exhausted or the level is swept."""
        i0 = int(np.searchsorted(t_opp, t0, side="right"))  # strictly after t0
        i1 = int(np.searchsorted(t_opp, t0 + config.max_lifetime_us, side="right"))
        if i1 <= i0:
            return False, None, False
        p = p_opp[i0:i1]
        a = a_opp[i0:i1]
        if is_bid_side:
            swept = p < price - half_tick
            at_level = np.abs(p - price) <= half_tick
        else:
            swept = p > price + half_tick
            at_level = np.abs(p - price) <= half_tick
        cum_at = np.cumsum(a * at_level)
        # fill when cumulative at-level volume strictly exceeds the queue
        # ahead, or at the first sweep-through trade
        exhausted = cum_at > queue
        trigger = exhausted | swept
        hit = np.flatnonzero(trigger)
        if len(hit) == 0:
            return False, None, False
        k = int(hit[0])
        return True, int(t_opp[i0 + k]), bool(swept[k] and not exhausted[k])

    for i in range(n):
        t0 = int(grid[i])
        # buy order resting at best bid
        ok, fts, sw = resolve_fill(
            t0, float(g_bid_p[i]), float(g_bid_a[i]), t_sell, p_sell, a_sell, True
        )
        rows_ts.append(t0)
        rows_side.append("buy")
        rows_price.append(float(g_bid_p[i]))
        rows_queue.append(float(g_bid_a[i]))
        rows_opp_queue.append(float(g_ask_a[i]))
        rows_imb.append(float(imb[i]))
        rows_filled.append(ok)
        rows_fill_ts.append(fts)
        rows_sweep.append(sw)
        # sell order resting at best ask
        ok, fts, sw = resolve_fill(
            t0, float(g_ask_p[i]), float(g_ask_a[i]), t_buy, p_buy, a_buy, False
        )
        rows_ts.append(t0)
        rows_side.append("sell")
        rows_price.append(float(g_ask_p[i]))
        rows_queue.append(float(g_ask_a[i]))
        rows_opp_queue.append(float(g_bid_a[i]))
        rows_imb.append(float(imb[i]))
        rows_filled.append(ok)
        rows_fill_ts.append(fts)
        rows_sweep.append(sw)

    out = pl.DataFrame(
        {
            "timestamp": pl.Series(rows_ts, dtype=pl.Int64),
            "side": rows_side,
            "price": rows_price,
            "queue_at_submission": rows_queue,
            "opp_queue_at_submission": rows_opp_queue,
            "imbalance_at_submission": rows_imb,
            "filled": rows_filled,
            "fill_time_us": pl.Series(rows_fill_ts, dtype=pl.Int64),
            "fill_is_sweep": rows_sweep,
        }
    )

    # post-fill mid drift and the reversal label, vectorized over fills
    fill_ts = out["fill_time_us"].to_numpy()
    filled_mask = out["filled"].to_numpy()
    drift = np.full(len(out), np.nan)
    event_ret = np.full(len(out), np.nan)
    if filled_mask.any():
        f_ts = fill_ts[filled_mask].astype(np.int64)
        pos_now = np.searchsorted(t_bbo, f_ts, side="right") - 1
        pos_fwd = (
            np.searchsorted(t_bbo, f_ts + config.drift_horizon_us, side="right") - 1
        )
        ok_mid = (pos_now >= 0) & (pos_fwd >= 0)
        # drift requires a BBO snapshot at/before fill+horizon that is still
        # within the provided frame; the chunking pad guarantees this except
        # at the extreme tail, where drift stays NaN
        d = np.full(int(filled_mask.sum()), np.nan)
        d[ok_mid] = (
            (mid[pos_fwd[ok_mid]] - mid[pos_now[ok_mid]]) / mid[pos_now[ok_mid]] * 1e4
        )
        drift[filled_mask] = d

        # Albers event-time return: T' = first mid change at-or-after the
        # fill (the paper's T' >= T); return between the order's limit price
        # and the SAME-SIDE top price at T', signed by order direction
        # (positive = favorable). The anchor is the last snapshot STRICTLY
        # BEFORE the fill time, so that a mid change carried by the snapshot
        # at the fill timestamp itself (e.g. the filling sweep repricing the
        # book) counts as the first post-fill change - which is exactly the
        # adverse-selection mechanism the label is meant to capture.
        change_pos = (
            np.flatnonzero(mid[1:] != mid[:-1]) + 1
        )  # snapshot idx where a new mid begins
        if len(change_pos) > 0:
            pos_prev = np.searchsorted(t_bbo, f_ts, side="left") - 1
            k = np.searchsorted(change_pos, pos_prev, side="right")
            has_chg = (k < len(change_pos)) & (pos_prev >= 0)
            j = change_pos[np.clip(k, 0, len(change_pos) - 1)]
            sides_f = np.asarray(out["side"].to_numpy())[filled_mask]
            prices_f = out["price"].to_numpy()[filled_mask]
            is_b = sides_f == "buy"
            same_side_px = np.where(is_b, bid_p[j], ask_p[j])
            sgn = np.where(is_b, 1.0, -1.0)
            r = sgn * (same_side_px / prices_f - 1.0) * 1e4
            event_ret[filled_mask] = np.where(has_chg, r, np.nan)

    return out.with_columns(
        pl.Series("drift_bps", drift, dtype=pl.Float64).fill_nan(None),
        pl.Series("event_ret_bps", event_ret, dtype=pl.Float64).fill_nan(None),
    )


def apply_albers_label(fills: pl.DataFrame, delta_bps: float) -> pl.DataFrame:
    """Apply the Albers reversal label with a materiality threshold.

    label = 1 iff the post-fill mid drift is material (|drift| >= delta_bps)
    and directed against the book imbalance at submission
    (sign(drift) != sign(imbalance)). All other filled orders with a
    computable drift get label = 0; unfilled orders, fills without drift and
    zero-imbalance submissions get a null label.

    Rationale for the threshold: Albers et al. (2025) report a reversal rate
    of 12-18% of filled orders. On large-tick assets (their setting) one tick
    is several bps, so any nonzero 5 s drift is automatically material and the
    plain sign-disagreement reading yields their rate. On small-tick
    perpetuals the 5 s drift is almost never zero, and the unconditioned
    sign-disagreement label sits near 50% (a coin flip) at any
    imbalance-conditioning level. The faithful translation is "a move against
    the imbalance large enough to matter", with delta_bps calibrated on the
    training fold by `calibrate_label_delta` and frozen for validation and
    test.
    """
    drift = pl.col("drift_bps")
    imb = pl.col("imbalance_at_submission")
    has_label = pl.col("filled") & drift.is_not_null() & (imb.sign() != 0)
    is_reversal = (
        (drift.abs() >= delta_bps) & (drift.sign() != imb.sign()) & (drift.sign() != 0)
    )
    return fills.with_columns(
        pl.when(has_label)
        .then(is_reversal.cast(pl.Int8))
        .otherwise(None)
        .alias("label")
    )


def apply_albers_label_eventtime(fills: pl.DataFrame) -> pl.DataFrame:
    """Apply the exact Albers reversal label (arXiv 2502.18625v2, section 7.1).

    phi = 1 iff the order fills and the first post-fill mid change is
    favorable to the order (event_ret_bps > 0). Everything else is 0,
    including unfilled orders: the paper counts unfilled orders in its
    modeling sample O as non-reversals. The only null case is a filled order
    whose event-time return is unobservable (no mid change inside the
    provided frame, which is rare).

    Differences from `apply_albers_label` (the materiality adaptation):
    event-time horizon instead of a fixed 5 s window; no materiality
    threshold (the first change is nonzero by construction); no explicit
    imbalance-sign comparison (the paper builds imbalance adversity into the
    sample with a fill-probability filter); unfilled orders included as 0.

    Adds the column `label_eventtime` (Int8: 0/1, null as described).
    """
    filled = pl.col("filled")
    ret = pl.col("event_ret_bps")
    return fills.with_columns(
        pl.when(~filled)
        .then(pl.lit(0, dtype=pl.Int8))
        .when(filled & ret.is_not_null())
        .then((ret > 0).cast(pl.Int8))
        .otherwise(None)
        .alias("label_eventtime")
    )


def calibrate_label_delta(
    fills: pl.DataFrame,
    *,
    target_rate: float = 0.15,
    grid_bps: tuple[float, ...] = tuple(x / 10 for x in range(1, 101)),
) -> float:
    """Choose the materiality threshold delta_bps on training data.

    The threshold makes the training reversal rate match the published Albers
    rate (default 15%, the midpoint of the 12-18% corridor of Albers et al.,
    2025). The calibration target is external (the published rate), so this is
    label replication, not outcome tuning. The returned delta is frozen for
    the fold's validation and test slices.
    """
    base = fills.filter(
        pl.col("filled")
        & pl.col("drift_bps").is_not_null()
        & (pl.col("imbalance_at_submission").sign() != 0)
    )
    if len(base) == 0:
        raise ValueError("no labelable fills to calibrate on")
    drift = base["drift_bps"].to_numpy()
    imb = base["imbalance_at_submission"].to_numpy()
    against = np.sign(drift) != np.sign(imb)
    n = len(base)
    best_delta = grid_bps[0]
    best_err = float("inf")
    for delta in grid_bps:
        rate = (
            float(np.sum(against & (np.abs(drift) >= delta) & (np.sign(drift) != 0)))
            / n
        )
        err = abs(rate - target_rate)
        if err < best_err:
            best_err = err
            best_delta = delta
    return float(best_delta)
