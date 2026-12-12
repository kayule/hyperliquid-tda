"""Order-flow long-memory features.

For each submission time t the features use the trades in (-inf, t]; a trade
printed exactly at t counts as already seen.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def compute_order_flow_features(
    trades: pl.DataFrame,
    submission_times: pl.DataFrame,
) -> pl.DataFrame:
    """Compute six order-flow long-memory features per submission.

    Parameters
    ----------
    trades : pl.DataFrame
        Columns ``timestamp``, ``side``, ``price`` and ``amount``, sorted by
        timestamp.
    submission_times : pl.DataFrame
        At least a ``timestamp`` column (microseconds, UTC); all columns are kept
        in the output.

    Returns
    -------
    pl.DataFrame
        `submission_times` plus:

        - ``sign_autocorr_{10,50,200}_trades``: lag-1 autocorrelation of the
          trade sign over the last 10, 50 and 200 trades (0 for a constant sign,
          NaN when fewer trades than the window are available);
        - ``current_run_length``: length of the current run of same-sign trades;
        - ``current_run_volume``: signed notional of that run;
        - ``time_since_last_sign_flip_us``: time since the run began, or since
          the first trade if the sign never flipped.

        With fewer than two earlier trades the autocorrelations are NaN, the run
        features are 0 and the flip time is -1.
    """
    for col in ("timestamp", "side", "price", "amount"):
        if col not in trades.columns:
            raise ValueError(f"trades missing column: {col}")
    if "timestamp" not in submission_times.columns:
        raise ValueError("submission_times must have a `timestamp` column")

    t_trades = trades["timestamp"].to_numpy()
    side_arr = trades["side"].to_numpy()
    price_arr = trades["price"].to_numpy().astype(np.float64)
    amt_arr = trades["amount"].to_numpy().astype(np.float64)
    notional = price_arr * amt_arr
    sign = np.where(side_arr == "buy", 1, -1).astype(np.int8)

    t_sub = submission_times["timestamp"].to_numpy()
    n_sub = len(t_sub)

    # number of trades with ts <= t_sub; a trade printed exactly at the
    # submission time counts as already seen
    idx_le = np.searchsorted(t_trades, t_sub, side="right")

    autocorr_10 = np.full(n_sub, np.nan, dtype=np.float64)
    autocorr_50 = np.full(n_sub, np.nan, dtype=np.float64)
    autocorr_200 = np.full(n_sub, np.nan, dtype=np.float64)
    run_length = np.full(n_sub, 0, dtype=np.int32)
    run_volume = np.full(n_sub, 0.0, dtype=np.float64)
    time_since_flip = np.full(n_sub, -1, dtype=np.int64)

    for i in range(n_sub):
        n_avail = int(idx_le[i])
        if n_avail < 2:
            continue
        # rolling autocorr (lag 1) of sign sequence over last K trades
        for window, out_arr in (
            (10, autocorr_10),
            (50, autocorr_50),
            (200, autocorr_200),
        ):
            if n_avail >= window:
                s = sign[n_avail - window : n_avail].astype(np.float64)
                if s.std() > 0:
                    out_arr[i] = float(np.corrcoef(s[:-1], s[1:])[0, 1])
                else:
                    out_arr[i] = 0.0  # constant series, autocorr undefined; report 0

        # current run length and volume — walk backwards
        cur_sign = sign[n_avail - 1]
        run_len = 1
        run_vol = float(cur_sign * notional[n_avail - 1])
        k = n_avail - 2
        while k >= 0 and sign[k] == cur_sign:
            run_len += 1
            run_vol += float(cur_sign * notional[k])
            k -= 1
        run_length[i] = run_len
        run_volume[i] = run_vol

        # time since last sign flip
        if k >= 0:
            # k is the index of the last opposite-sign trade
            time_since_flip[i] = int(t_sub[i] - t_trades[k + 1])
        else:
            # no flip in entire history; report the full elapsed time since first trade
            time_since_flip[i] = int(t_sub[i] - t_trades[0])

    return submission_times.with_columns(
        [
            pl.Series("sign_autocorr_10_trades", autocorr_10),
            pl.Series("sign_autocorr_50_trades", autocorr_50),
            pl.Series("sign_autocorr_200_trades", autocorr_200),
            pl.Series("current_run_length", run_length),
            pl.Series("current_run_volume", run_volume),
            pl.Series("time_since_last_sign_flip_us", time_since_flip),
        ]
    )
