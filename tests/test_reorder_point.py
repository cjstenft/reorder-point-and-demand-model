"""
test_reorder_point.py

Unit tests for the reorder point formula in reorder_point.py:
  1. Safety stock (and the reorder point it feeds into) must increase as
     the target service level increases - that's the whole point of the
     formula, and a regression here would silently produce nonsense
     recommendations.
  2. compute_reorder_point() is checked against an independently
     hand-derived value on a tiny, fully worked-out fixture series, so a
     bug in the formula's arithmetic (wrong operator, swapped term, wrong
     ddof) would be caught even if every other test still passed.
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from reorder_point import compute_empirical_reorder_point, compute_reorder_point


def test_safety_stock_increases_monotonically_with_service_level():
    # A generic, non-trivial demand series (not the real SKU 85123A data) -
    # this property must hold for ANY series with positive variance, so a
    # toy series is the right thing to test it against.
    demand = pd.Series([40.0, 55.0, 30.0, 70.0, 45.0, 60.0, 35.0, 50.0, 65.0, 42.0])
    lead_time_days = 7
    service_levels = [0.50, 0.80, 0.90, 0.95, 0.97, 0.99, 0.999]

    safety_stocks = [
        compute_reorder_point(demand, lead_time_days, sl)["safety_stock"]
        for sl in service_levels
    ]
    reorder_points = [
        compute_reorder_point(demand, lead_time_days, sl)["reorder_point"]
        for sl in service_levels
    ]

    # Strictly increasing: every step up in service level must raise both
    # numbers, since std_daily_demand > 0 for this series and z is a
    # strictly increasing function of the target probability.
    assert all(b > a for a, b in zip(safety_stocks, safety_stocks[1:]))
    assert all(b > a for a, b in zip(reorder_points, reorder_points[1:]))


def test_empirical_reorder_point_is_non_decreasing_with_service_level():
    """The empirical (bootstrap) method's reorder point is a percentile of
    a fixed resampled distribution - percentiles are mathematically
    guaranteed to be non-decreasing in the target quantile, though (unlike
    the normal method) not necessarily STRICTLY increasing, since a small
    or clumpy underlying sample can produce ties/flat stretches at the top
    (this is exactly what's documented as a real finding for the actual
    SKU in README.md - the 97%/99% steps barely move the number)."""
    demand = pd.Series([40.0, 55.0, 30.0, 70.0, 45.0, 60.0, 35.0, 50.0, 65.0, 42.0])
    lead_time_days = 7
    lead_time_demand = demand.mean() * lead_time_days
    service_levels = [0.50, 0.80, 0.90, 0.95, 0.97, 0.99]

    empirical_reorder_points = [
        compute_empirical_reorder_point(demand, lead_time_days, sl, lead_time_demand)["empirical_reorder_point"]
        for sl in service_levels
    ]

    assert all(b >= a for a, b in zip(empirical_reorder_points, empirical_reorder_points[1:]))


def test_reorder_point_matches_hand_computed_value_on_tiny_fixture():
    """Every expected value here is derived independently of
    compute_reorder_point() - plain arithmetic on a 5-point series with
    round numbers, so the mean and the sum-of-squared-deviations behind the
    standard deviation can be checked by hand, and the z-score is looked up
    from scipy directly (the same library reorder_point.py itself uses for
    that specific piece - this test isn't re-testing scipy's own quantile
    function, it's testing that compute_reorder_point() combines mean, std,
    z, and lead time correctly)."""
    demand = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    lead_time_days = 4
    service_level = 0.95

    # mean = (10+20+30+40+50) / 5 = 30
    expected_mean = 30.0
    # deviations from the mean: -20, -10, 0, 10, 20
    # sum of squared deviations = 400+100+0+100+400 = 1000
    # sample variance (ddof=1) = 1000 / (5-1) = 250
    # sample std = sqrt(250)
    expected_std = math.sqrt(1000 / 4)
    expected_z = norm.ppf(0.95)
    expected_lead_time_demand = expected_mean * lead_time_days  # 30 * 4 = 120
    expected_safety_stock = expected_z * expected_std * math.sqrt(lead_time_days)
    expected_reorder_point = expected_lead_time_demand + expected_safety_stock

    result = compute_reorder_point(demand, lead_time_days, service_level)

    assert result["mean_daily_demand"] == pytest.approx(expected_mean)
    assert result["std_daily_demand"] == pytest.approx(expected_std)
    assert result["z_score"] == pytest.approx(expected_z)
    assert result["lead_time_demand"] == pytest.approx(expected_lead_time_demand)
    assert result["safety_stock"] == pytest.approx(expected_safety_stock)
    assert result["reorder_point"] == pytest.approx(expected_reorder_point)

    # And a fully literal sanity check with no shared code path at all:
    # mean=30, std=15.8113883..., z(0.95)=1.6448536..., sqrt(4)=2
    # reorder_point = 120 + 1.6448536269514722 * 15.811388300841896 * 2
    assert result["reorder_point"] == pytest.approx(
        120.0 + 1.6448536269514722 * 15.811388300841896 * 2, rel=1e-9
    )


def test_reorder_point_zero_variance_series_has_zero_safety_stock():
    """A demand series with no day-to-day variation at all should need no
    safety cushion, at any service level - the formula's safety_stock term
    is entirely driven by std_daily_demand, so std=0 must give
    safety_stock=0 exactly, and reorder_point == lead_time_demand exactly."""
    demand = pd.Series([25.0] * 10)

    result = compute_reorder_point(demand, lead_time_days=7, service_level=0.99)

    assert result["std_daily_demand"] == 0.0
    assert result["safety_stock"] == 0.0
    assert result["reorder_point"] == pytest.approx(25.0 * 7)


def test_baseline_plus_safety_stock_equals_reorder_point_for_both_methods():
    """Regression test for a real presentation bug: a table once displayed
    the bootstrap's own mean (a different, unrelated number) in the "lead
    time demand baseline" row for the empirical method, instead of the
    shared baseline its safety stock was actually computed against - so the
    displayed baseline + safety stock silently didn't add up to the
    displayed reorder point.

    The baseline used here is computed independently (mean * lead_time,
    not read back from either function's return value) so this test would
    still catch a regression where compute_empirical_reorder_point started
    sizing its safety stock against some OTHER baseline (e.g. the
    bootstrap's own mean) without the shared-baseline design being updated
    to match - exactly the class of mismatch the original bug was."""
    demand = pd.Series([40.0, 55.0, 30.0, 70.0, 45.0, 60.0, 35.0, 50.0, 65.0, 42.0])
    lead_time_days = 7
    service_level = 0.95
    independent_baseline = demand.mean() * lead_time_days

    normal_result = compute_reorder_point(demand, lead_time_days, service_level)
    assert independent_baseline + normal_result["safety_stock"] == pytest.approx(
        normal_result["reorder_point"], rel=1e-9
    )

    empirical_result = compute_empirical_reorder_point(
        demand, lead_time_days, service_level, normal_result["lead_time_demand"]
    )
    assert independent_baseline + empirical_result["empirical_safety_stock"] == pytest.approx(
        empirical_result["empirical_reorder_point"], rel=1e-9
    )
