"""
test_forecast_baselines.py

Unit tests for the three naive baseline forecasters in forecast.py, on a
small, fully hand-computable toy series - not the real SKU 85123A data.
Holt-Winters (the model, not a baseline) is deliberately excluded here: its
output comes from an iterative optimizer, not a closed-form rule, so there
is no "expected value" to hand-check the way there is for these three.
"""

import numpy as np
import pandas as pd

from forecast import (
    SEASONAL_PERIOD,
    forecast_moving_average,
    forecast_naive,
    forecast_seasonal_naive,
)

# Two clean, distinct "weeks" so week-1 vs. week-2 values can never be
# confused with each other by accident, and SEASONAL_PERIOD (7) divides
# evenly into the series length.
TRAIN = pd.Series(
    [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0,   # week 1
     11.0, 21.0, 31.0, 41.0, 51.0, 61.0, 71.0],  # week 2 (last 7 values)
    index=pd.date_range("2024-01-01", periods=14, freq="D"),
)


def test_seasonal_period_is_seven():
    # Sanity check on the fixture's own assumption - if this ever changes,
    # every expected value below needs rederiving, so fail loudly here
    # first rather than in a confusing way further down.
    assert SEASONAL_PERIOD == 7


def test_forecast_naive_repeats_the_last_training_value():
    result = forecast_naive(TRAIN, horizon=7)

    assert np.array_equal(result, np.full(7, 71.0))


def test_forecast_naive_holds_flat_for_a_longer_horizon():
    result = forecast_naive(TRAIN, horizon=3)

    assert np.array_equal(result, np.array([71.0, 71.0, 71.0]))


def test_forecast_seasonal_naive_repeats_the_last_observed_week():
    result = forecast_seasonal_naive(TRAIN, horizon=7)

    expected = np.array([11.0, 21.0, 31.0, 41.0, 51.0, 61.0, 71.0])
    assert np.array_equal(result, expected)


def test_forecast_seasonal_naive_tiles_the_last_week_past_one_period():
    # horizon=10 spans more than one SEASONAL_PERIOD, so the last observed
    # week's pattern must repeat (tile), then get truncated to the horizon.
    result = forecast_seasonal_naive(TRAIN, horizon=10)

    expected = np.array([11.0, 21.0, 31.0, 41.0, 51.0, 61.0, 71.0,  # full week, tiled once
                          11.0, 21.0, 31.0])                          # then truncated at day 10
    assert np.array_equal(result, expected)


def test_forecast_moving_average_uses_default_seven_day_window():
    result = forecast_moving_average(TRAIN, horizon=7)

    # mean of the last 7 training values: (11+21+31+41+51+61+71) / 7 = 287/7 = 41.0
    expected_avg = 41.0
    assert np.allclose(result, np.full(7, expected_avg))


def test_forecast_moving_average_respects_a_custom_window():
    result = forecast_moving_average(TRAIN, horizon=4, window=3)

    # mean of just the last 3 training values: (51+61+71) / 3 = 183/3 = 61.0
    expected_avg = 61.0
    assert np.allclose(result, np.full(4, expected_avg))
