"""Checks for historical and train-fitted Paper 1 imputation."""

import numpy as np
import polars as pl
import pytest

from tda_reversals.features.preprocessing import encode, train_test_matrices


def test_test_values_cannot_change_training_medians():
    train = pl.DataFrame(
        {"x": [1.0, 3.0, None], "empty": [None, None, None]},
        schema={"x": pl.Float64, "empty": pl.Float64},
    )
    test = pl.DataFrame({"x": [100.0, None], "empty": [9.0, None]})
    with pytest.warns(RuntimeWarning, match="All-NaN"):
        a, b = train_test_matrices(train, test, ["x", "empty"])
    np.testing.assert_array_equal(a, [[1, 0], [3, 0], [2, 0]])
    np.testing.assert_array_equal(b, [[100, 9], [2, 0]])
    with pytest.warns(RuntimeWarning, match="All-NaN"):
        _, historical = train_test_matrices(
            train, test, ["x", "empty"], mode="historical"
        )
    np.testing.assert_array_equal(historical, [[100, 9], [100, 9]])


def test_encoding_excludes_outcomes_and_keeps_stable_feature_order():
    frame = pl.DataFrame(
        {
            "hour_of_day_utc": [0, 6],
            "is_weekend": [False, True],
            "time_since_last_sign_flip_us": [0, 1],
            "queue_at_submission": [0.0, 2.0],
            "opp_queue_at_submission": [3.0, 0.0],
            "session": ["asia", "europe"],
            "label_eventtime": [0, 1],
            "fill_time_us": [10, 20],
            "day_tag": ["a", "b"],
            "signal": [1.0, 2.0],
        }
    )
    encoded, cols = encode(frame)
    assert cols == sorted(cols)
    assert not {"label_eventtime", "fill_time_us", "day_tag", "hour_of_day_utc"} & set(
        cols
    )
    np.testing.assert_allclose(encoded["hour_sin"], [0, 1])
    assert {"session_asia", "session_europe", "signal"} <= set(cols)


def test_invalid_imputation_mode_fails():
    frame = pl.DataFrame({"x": [1.0]})
    with pytest.raises(ValueError, match="Unknown imputation"):
        train_test_matrices(frame, frame, ["x"], mode="typo")
