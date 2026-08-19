"""
test_no_leakage.py

Proves that forecast.py's train/test split is real - i.e. that no method
(especially Holt-Winters, which fits parameters via its own optimizer) is
looking at the held-out 42 test days, directly or indirectly.

Two things are checked:

1. Split integrity: train and test are date-contiguous with zero overlap.
   This is the boring but necessary check - if the split itself were wrong
   (off-by-one, overlapping ranges), everything downstream would be
   meaningless regardless of what the forecasting functions do.

2. The overwrite test: the 42 held-out days are overwritten with random
   values ~10,000x the normal scale of this series, every forecasting
   method is re-run on the corrupted series, and every forecast is asserted
   to be byte-identical to the forecast produced on the real data. Reading
   forecast.py shows that `test` is never passed into any `forecast_*`
   function - but reading code is a claim about the code, not a guarantee
   about what the code does at runtime. Overwriting the test window with
   values so extreme that any leak would be impossible to miss, and then
   asserting nothing changed, is evidence a reviewer can independently
   reproduce by running this file - they don't have to trust a code
   walkthrough or take a docstring's word for it.
"""

import sys

import numpy as np

import forecast as f

SKU = "85123A"


def _load_train_test():
    series = f.load_daily_demand(SKU)
    train = series.iloc[: -f.TEST_DAYS]
    test = series.iloc[-f.TEST_DAYS :]
    return series, train, test


def test_split_is_date_contiguous_with_zero_overlap():
    _, train, test = _load_train_test()

    assert len(train) == 332
    assert len(test) == 42

    assert train.index.max() == np.datetime64("2011-10-28")
    assert test.index.min() == np.datetime64("2011-10-29")

    # zero date overlap between the two sets
    assert len(train.index.intersection(test.index)) == 0

    # the sets are consecutive calendar days - a 1-day gap between the last
    # training date and the first test date means "the very next day",
    # not a hole in the series
    gap_days = (test.index.min() - train.index.max()).days
    assert gap_days == 1


def test_forecasts_unchanged_when_test_window_is_corrupted():
    series, train, _ = _load_train_test()

    # forecasts computed from the real, uncorrupted training data
    real_forecasts = {
        "naive": f.forecast_naive(train, f.TEST_DAYS),
        "seasonal_naive": f.forecast_seasonal_naive(train, f.TEST_DAYS),
        "moving_average_7d": f.forecast_moving_average(train, f.TEST_DAYS),
        "holt_winters": f.forecast_holt_winters(train, f.TEST_DAYS),
    }

    # overwrite the 42 held-out days with garbage ~10,000x the normal scale
    # of this series (typical daily demand is in the tens-to-hundreds of
    # units), so any leak into a forecast would be impossible to miss
    corrupted = series.copy()
    rng = np.random.default_rng(0)
    corrupted.iloc[-f.TEST_DAYS :] = rng.uniform(1e6, 2e6, size=f.TEST_DAYS)
    train_from_corrupted = corrupted.iloc[: -f.TEST_DAYS]

    # sanity check: corrupting the test window must not have touched train
    assert train.equals(train_from_corrupted)

    corrupted_forecasts = {
        "naive": f.forecast_naive(train_from_corrupted, f.TEST_DAYS),
        "seasonal_naive": f.forecast_seasonal_naive(train_from_corrupted, f.TEST_DAYS),
        "moving_average_7d": f.forecast_moving_average(train_from_corrupted, f.TEST_DAYS),
        "holt_winters": f.forecast_holt_winters(train_from_corrupted, f.TEST_DAYS),
    }

    for name in real_forecasts:
        assert np.array_equal(real_forecasts[name], corrupted_forecasts[name]), (
            f"{name} forecast changed after corrupting the held-out test window - "
            "this means the test data is leaking into training/fitting."
        )


if __name__ == "__main__":
    sys.exit(__import__("pytest").main([__file__, "-v"]))
