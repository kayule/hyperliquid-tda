"""Top-of-book subset of the Albers et al. (2025) baseline features.

The full Albers feature set (about 173 features) needs book depth and L3 queue
data. This module computes the 53 features available from the best bid and offer
and the trade tape:

- top-of-book state (7): spread, L1 imbalance, sizes, microprice offset;
- trade aggregates over {100ms, 500ms, 2s, 10s, 30s} (4 x 5 = 20): count,
  notional, signed-flow imbalance, buy share;
- BBO update statistics over the same windows (3 x 5 = 15): update count,
  mid-change count, summed |mid move|;
- volatility over {1s, 5s, 30s, 120s} (2 x 4 = 8): realized vol, range;
- mid momentum over {1s, 5s, 30s} (3).

All features use information at or before the submission timestamp (trades
printed exactly at the submission instant are included, as in `order_flow`).
Windows without enough history yield NaN; callers choose the imputation policy.
The historical Paper 1 scripts used separate train/test frame medians, without
missingness indicators. New analyses should fit medians on training data only.

Window sums use prefix sums and `searchsorted`, so each window costs
O(n_trades + n_submissions); ranges use `maximum.reduceat` on segment boundaries.
"""

from __future__ import annotations

import numpy as np
import polars as pl

_US = 1_000_000
TRADE_WINDOWS_US = (100_000, 500_000, 2 * _US, 10 * _US, 30 * _US)
VOL_WINDOWS_US = (1 * _US, 5 * _US, 30 * _US, 120 * _US)
MOM_WINDOWS_US = (1 * _US, 5 * _US, 30 * _US)

_W_TAGS = {
    100_000: "100ms",
    500_000: "500ms",
    2 * _US: "2s",
    10 * _US: "10s",
    30 * _US: "30s",
    1 * _US: "1s",
    5 * _US: "5s",
    120 * _US: "120s",
}


def _prefix(x: np.ndarray) -> np.ndarray:
    out = np.empty(len(x) + 1, dtype=np.float64)
    out[0] = 0.0
    np.cumsum(x, out=out[1:])
    return out


def _window_sum(cum: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return cum[hi] - cum[lo]


def _segment_max(a: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Max of a[lo_i:hi_i] per segment; NaN for empty segments.

    Implemented with maximum.reduceat over interleaved [lo_i, hi_i)
    boundaries; even result positions are the wanted segments, odd ones
    are discarded. `a` is padded with one -inf so a boundary equal to
    len(a) stays legal; the pad never lands inside a [lo, hi) segment
    because hi <= len(a).
    """
    out = np.full(len(lo), np.nan)
    nonempty = hi > lo
    if not nonempty.any():
        return out
    a_pad = np.append(a, -np.inf)
    idx = np.column_stack([lo[nonempty], hi[nonempty]]).ravel()
    red = np.maximum.reduceat(a_pad, idx)
    out[nonempty] = red[::2]
    return out


def _segment_min(a: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return -_segment_max(-a, lo, hi)


def compute_albers_l1_features(
    bbo: pl.DataFrame,
    trades: pl.DataFrame,
    submission_times: pl.DataFrame,
) -> pl.DataFrame:
    """Compute the 53 top-of-book features per submission.

    Parameters
    ----------
    bbo : pl.DataFrame
        Columns ``timestamp``, ``bid_price``, ``bid_amount``, ``ask_price`` and
        ``ask_amount``, sorted by timestamp and starting at least 120 s before
        the first submission.
    trades : pl.DataFrame
        Columns ``timestamp``, ``side``, ``price`` and ``amount``, sorted.
    submission_times : pl.DataFrame
        At least a ``timestamp`` column; all columns are kept in the output.

    Returns
    -------
    pl.DataFrame
        `submission_times` plus the 53 float feature columns.
    """
    for col in ("timestamp", "bid_price", "bid_amount", "ask_price", "ask_amount"):
        if col not in bbo.columns:
            raise ValueError(f"bbo missing column: {col}")
    for col in ("timestamp", "side", "price", "amount"):
        if col not in trades.columns:
            raise ValueError(f"trades missing column: {col}")
    if "timestamp" not in submission_times.columns:
        raise ValueError("submission_times must have a `timestamp` column")

    t_sub = submission_times["timestamp"].to_numpy()
    n = len(t_sub)
    feats: dict[str, np.ndarray] = {}

    # ---------- top-of-book state ----------
    t_bbo = bbo["timestamp"].to_numpy()
    bid_p = bbo["bid_price"].to_numpy().astype(np.float64)
    ask_p = bbo["ask_price"].to_numpy().astype(np.float64)
    bid_a = bbo["bid_amount"].to_numpy().astype(np.float64)
    ask_a = bbo["ask_amount"].to_numpy().astype(np.float64)
    mid = (bid_p + ask_p) / 2.0

    pos = np.searchsorted(t_bbo, t_sub, side="right") - 1
    ok = pos >= 0
    posc = np.clip(pos, 0, None)

    s_bid_p, s_ask_p = bid_p[posc], ask_p[posc]
    s_bid_a, s_ask_a = bid_a[posc], ask_a[posc]
    s_mid = mid[posc]
    with np.errstate(divide="ignore", invalid="ignore"):
        spread_bps = (s_ask_p - s_bid_p) / s_mid * 1e4
        imb = (s_bid_a - s_ask_a) / (s_bid_a + s_ask_a)
        micro = (s_bid_p * s_ask_a + s_ask_p * s_bid_a) / (s_bid_a + s_ask_a)
        micro_dev_bps = (micro - s_mid) / s_mid * 1e4
        size_ratio = np.log(s_bid_a / s_ask_a)

    def _masked(x: np.ndarray) -> np.ndarray:
        return np.where(ok, x, np.nan)

    feats["spread_bps"] = _masked(spread_bps)
    feats["imbalance_l1"] = _masked(imb)
    feats["log1p_bid_amount"] = _masked(np.log1p(s_bid_a))
    feats["log1p_ask_amount"] = _masked(np.log1p(s_ask_a))
    feats["log_l1_size_ratio"] = _masked(size_ratio)
    feats["microprice_dev_bps"] = _masked(micro_dev_bps)
    feats["log1p_l1_total_size"] = _masked(np.log1p(s_bid_a + s_ask_a))

    # ---------- trade aggregates ----------
    t_tr = trades["timestamp"].to_numpy()
    side_tr = trades["side"].to_numpy()
    price_tr = trades["price"].to_numpy().astype(np.float64)
    amt_tr = trades["amount"].to_numpy().astype(np.float64)
    notional = price_tr * amt_tr
    sign_tr = np.where(side_tr == "buy", 1.0, -1.0)

    cum_cnt = _prefix(np.ones(len(t_tr)))
    cum_notional = _prefix(notional)
    cum_signed = _prefix(sign_tr * notional)
    cum_buys = _prefix((sign_tr > 0).astype(np.float64))

    hi_tr = np.searchsorted(t_tr, t_sub, side="right")
    for w in TRADE_WINDOWS_US:
        tag = _W_TAGS[w]
        lo = np.searchsorted(t_tr, t_sub - w, side="right")
        cnt = _window_sum(cum_cnt, lo, hi_tr)
        ntl = _window_sum(cum_notional, lo, hi_tr)
        sgn = _window_sum(cum_signed, lo, hi_tr)
        buys = _window_sum(cum_buys, lo, hi_tr)
        with np.errstate(divide="ignore", invalid="ignore"):
            flow_imb = np.where(ntl > 0, sgn / ntl, np.nan)
            buy_share = np.where(cnt > 0, buys / cnt, np.nan)
        feats[f"log1p_trade_count_{tag}"] = np.log1p(cnt)
        feats[f"log1p_trade_notional_{tag}"] = np.log1p(ntl)
        feats[f"flow_imbalance_{tag}"] = flow_imb
        feats[f"buy_share_{tag}"] = buy_share

    # ---------- BBO update statistics ----------
    mid_changed = np.zeros(len(mid))
    mid_changed[1:] = (np.diff(mid) != 0).astype(np.float64)
    abs_move_bps = np.zeros(len(mid))
    abs_move_bps[1:] = np.abs(np.diff(mid)) / mid[:-1] * 1e4

    cum_upd = _prefix(np.ones(len(t_bbo)))
    cum_chg = _prefix(mid_changed)
    cum_mv = _prefix(abs_move_bps)

    hi_b = np.searchsorted(t_bbo, t_sub, side="right")
    for w in TRADE_WINDOWS_US:
        tag = _W_TAGS[w]
        lo = np.searchsorted(t_bbo, t_sub - w, side="right")
        feats[f"log1p_bbo_updates_{tag}"] = np.log1p(_window_sum(cum_upd, lo, hi_b))
        feats[f"log1p_mid_changes_{tag}"] = np.log1p(_window_sum(cum_chg, lo, hi_b))
        feats[f"abs_mid_move_bps_{tag}"] = _window_sum(cum_mv, lo, hi_b)

    # ---------- volatility ----------
    with np.errstate(divide="ignore", invalid="ignore"):
        log_mid = np.log(mid)
    r2 = np.zeros(len(mid))
    r2[1:] = np.diff(log_mid) ** 2
    cum_r2 = _prefix(r2)
    for w in VOL_WINDOWS_US:
        tag = _W_TAGS[w]
        lo = np.searchsorted(t_bbo, t_sub - w, side="right")
        rv = np.sqrt(_window_sum(cum_r2, lo, hi_b)) * 1e4
        seg_max = _segment_max(mid, lo, hi_b)
        seg_min = _segment_min(mid, lo, hi_b)
        with np.errstate(divide="ignore", invalid="ignore"):
            rng = (seg_max - seg_min) / s_mid * 1e4
        feats[f"rv_bps_{tag}"] = np.where(hi_b > lo, rv, np.nan)
        feats[f"range_bps_{tag}"] = np.where(ok, rng, np.nan)

    # ---------- momentum ----------
    for w in MOM_WINDOWS_US:
        tag = _W_TAGS[w]
        pos_past = np.searchsorted(t_bbo, t_sub - w, side="right") - 1
        ok_m = ok & (pos_past >= 0)
        past_mid = mid[np.clip(pos_past, 0, None)]
        with np.errstate(divide="ignore", invalid="ignore"):
            mom = (s_mid - past_mid) / past_mid * 1e4
        feats[f"mid_momentum_bps_{tag}"] = np.where(ok_m, mom, np.nan)

    assert all(len(v) == n for v in feats.values())
    return submission_times.with_columns(
        [pl.Series(name, vals, dtype=pl.Float64) for name, vals in feats.items()]
    )


ALBERS_L1_FEATURE_COUNT = 7 + 4 * 5 + 3 * 5 + 2 * 4 + 3  # = 53
