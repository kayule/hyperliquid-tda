"""Tests for paper2.tail_label — tail mid-move onset labeling."""

from __future__ import annotations

import numpy as np
import pytest

from tda_reversals.data.aegis_loader import BookSnapshots
from tda_reversals.paper2.tail_label import (
    TailLabelConfig,
    build_uniform_mid_grid,
    forward_log_return,
    label_decision_points,
    label_lookahead_us,
    make_tail_labels,
    tail_events_and_onsets,
    tail_threshold,
)

US = 1_000_000


def _book_from_mid(mids, ts) -> BookSnapshots:
    """Book with best bid/ask straddling each mid by +-0.5 (one level)."""
    n = len(mids)
    mids = np.asarray(mids, dtype=np.float64)
    z = np.full((n, 1), np.nan)
    return BookSnapshots(
        ts=np.asarray(ts, dtype=np.int64),
        bid_px=(mids - 0.5).reshape(n, 1),
        bid_sz=np.ones((n, 1)),
        bid_n=z,
        ask_px=(mids + 0.5).reshape(n, 1),
        ask_sz=np.ones((n, 1)),
        ask_n=z,
    )


def test_uniform_grid_as_of_no_lookahead() -> None:
    # snapshots at t=1,3,5 with mids 100,200,300; grid step 1 over [1,6)
    book = _book_from_mid([100, 200, 300], [1, 3, 5])
    ts, mid = build_uniform_mid_grid(book, 1, 6, step_us=1)
    assert ts.tolist() == [1, 2, 3, 4, 5]
    # as-of: t=2 sees snapshot@1 (100); t=4 sees snapshot@3 (200)
    assert mid.tolist() == [100, 100, 200, 200, 300]


def test_forward_return_basic() -> None:
    mid = np.array([100.0, 110.0, 121.0, np.nan])
    r = forward_log_return(mid, horizon_steps=1)
    assert np.isclose(r[0], np.log(110 / 100))
    assert np.isclose(r[1], np.log(121 / 110))
    assert np.isnan(r[2])  # mid[3] is NaN
    assert np.isnan(r[3])  # out of range


def test_threshold_is_train_only_quantile() -> None:
    r = np.array([0.001, -0.002, 0.05, -0.06, 0.0007])
    train = np.array([True, True, False, False, True])  # only small moves in train
    theta = tail_threshold(r, train, quantile=0.5)
    # median of |{0.001,0.002,0.0007}| = 0.001
    assert np.isclose(theta, 0.001)


def test_onset_requires_quiet_preceding_window() -> None:
    # r_H large at indices 3 and 4 (a 2-step move); horizon_steps=2
    r = np.array([0.0, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0], dtype=float)
    event, onset = tail_events_and_onsets(r, theta=0.05, horizon_steps=2)
    assert event.tolist() == [False, False, False, True, True, False, False]
    # onset at 3: event[3] True and event[1] False -> onset
    # at 4: event[4] True but event[2] False -> also onset (preceding window quiet)
    assert onset.tolist() == [False, False, False, True, True, False, False]


def test_onset_suppressed_when_already_in_move() -> None:
    # sustained tail across indices 2..5; horizon_steps=2
    r = np.array([0.0, 0.0, 0.1, 0.1, 0.1, 0.1], dtype=float)
    _, onset = tail_events_and_onsets(r, theta=0.05, horizon_steps=2)
    # index 2: preceding event[0] False -> onset; index 3: event[1] False -> onset
    # index 4: event[2] True -> suppressed; index 5: event[3] True -> suppressed
    assert onset.tolist() == [False, False, True, True, False, False]


def test_label_decision_window_and_embargo() -> None:
    ts = np.arange(10, dtype=np.int64)
    onset = np.zeros(10, dtype=bool)
    onset[5] = True
    cfg = TailLabelConfig(grid_step_us=1, horizon_us=2, embargo_us=1, pred_window_us=2)
    y = label_decision_points(ts, onset, cfg)
    # decision t: window (t+1, t+3]; onset at 5 caught when 5 in {t+2,t+3}
    # -> t in {2,3}. t=4 window (5,7] excludes 5 (exclusive lower);
    # t=3 window (4,6] includes 5.
    assert y[2] == 1.0 and y[3] == 1.0
    assert y[4] == 0.0
    # tail NaNs where window runs past data: t with t+3 >= 10 -> t>=7
    assert np.isnan(y[7]) and np.isnan(y[8]) and np.isnan(y[9])


def test_label_decision_points_nan_past_reliable_onset() -> None:
    # Regression check: onset[s] is only reliable for s <= n-1-h, so decision
    # points whose window reaches past that must be NaN, not a hard 0.
    n = 20
    ts = np.arange(n, dtype=np.int64)
    onset = np.zeros(n, dtype=bool)  # no onsets -> determinable points are all 0
    cfg = TailLabelConfig(grid_step_us=1, horizon_us=3, embargo_us=3, pred_window_us=3)
    y = label_decision_points(ts, onset, cfg)
    # h=3, delta=3, W=3 -> hi=i+6; reliable iff hi <= n-1-h = 16 -> i <= 10
    assert y[10] == 0.0  # last determinable
    assert np.isnan(y[11]) and np.isnan(y[12]) and np.isnan(y[13])  # were wrongly 0
    assert np.isnan(y[19])


def test_make_tail_labels_rejects_embargo_below_horizon() -> None:
    # Regression check: delta < H would let the feature window see the labelling move
    book = _book_from_mid([100.0] * 50, np.arange(1, 51) * US)
    cfg = TailLabelConfig(grid_step_us=US, horizon_us=5 * US, embargo_us=2 * US)
    with pytest.raises(ValueError, match="embargo"):
        make_tail_labels(book, US, 50 * US, cfg, theta=1e-3)


def test_make_tail_labels_rejects_non_multiple_horizon() -> None:
    book = _book_from_mid([100.0] * 20, np.arange(1, 21) * US)
    cfg = TailLabelConfig(grid_step_us=US, horizon_us=US + 1, embargo_us=2 * US)
    with pytest.raises(ValueError, match="multiple"):
        make_tail_labels(book, US, 20 * US, cfg, theta=1e-3)


def test_label_lookahead_includes_horizon() -> None:
    # Regression check: the label's forward reach is delta + W + H, not delta + W
    cfg = TailLabelConfig(
        grid_step_us=US, horizon_us=30 * US, embargo_us=30 * US, pred_window_us=30 * US
    )
    assert label_lookahead_us(cfg) == 90 * US  # 30 + 30 + 30


def test_make_tail_labels_end_to_end_train_mask() -> None:
    # 100 snapshots, one sharp jump; ensure pipeline runs and yields some onsets
    n = 200
    ts = np.arange(1, n + 1, dtype=np.int64) * US
    mid = np.full(n, 100.0)
    mid[100:] = 105.0  # +5% jump at t=100
    book = _book_from_mid(mid, ts)
    cfg = TailLabelConfig(
        grid_step_us=US,
        horizon_us=5 * US,
        quantile=0.99,
        embargo_us=5 * US,
        pred_window_us=5 * US,
    )
    # build labels with a train mask covering the first 60% of the grid
    ts_grid, _ = build_uniform_mid_grid(book, US, n * US, US)
    train_mask = np.zeros(len(ts_grid), dtype=bool)
    train_mask[: int(0.6 * len(ts_grid))] = True
    out = make_tail_labels(book, US, n * US, cfg, train_mask=train_mask)
    assert out.theta > 0
    assert out.onset.any()  # the jump produces at least one onset
    assert np.nanmax(out.y) == 1.0  # at least one positive decision label
    assert np.isnan(out.y[-1])  # last points lack a full prediction window
