"""
test_prepare_data.py

Unit tests for the two cleaning/aggregation steps in prepare_data.py, using
small synthetic transaction tables rather than the real dataset - each test
targets one specific rule from the module's docstring in isolation, with
inputs deliberately built so the expected output can be checked by hand.
"""

import pandas as pd

from prepare_data import build_daily_demand, clean_transactions


def _transaction_row(invoice_no, sku="85123A", quantity=1, unit_price=1.0,
                      date="2024-01-01 10:00:00", customer_id="1001"):
    """One synthetic transaction row, with sensible defaults so each test
    only has to override the field(s) it actually cares about."""
    return {
        "InvoiceNo": invoice_no,
        "StockCode": sku,
        "Description": "TEST ITEM",
        "Quantity": quantity,
        "InvoiceDate": pd.Timestamp(date),
        "UnitPrice": unit_price,
        "CustomerID": customer_id,
        "Country": "United Kingdom",
    }


def test_clean_transactions_drops_cancellations():
    df = pd.DataFrame([
        _transaction_row("536365", quantity=5, unit_price=2.0),   # real sale - kept
        _transaction_row("C536366", quantity=5, unit_price=2.0),  # cancellation - dropped
    ])

    cleaned = clean_transactions(df)

    assert len(cleaned) == 1
    assert cleaned.iloc[0]["InvoiceNo"] == "536365"


def test_clean_transactions_drops_non_positive_quantity_and_price():
    df = pd.DataFrame([
        _transaction_row("536365", quantity=5, unit_price=2.0),    # real sale - kept
        _transaction_row("536367", quantity=0, unit_price=2.0),    # zero quantity - dropped
        _transaction_row("536368", quantity=-3, unit_price=2.0),   # negative quantity - dropped
        _transaction_row("536369", quantity=5, unit_price=0.0),    # zero price - dropped
        _transaction_row("536370", quantity=5, unit_price=-1.0),   # negative price - dropped
    ])

    cleaned = clean_transactions(df)

    assert len(cleaned) == 1
    assert cleaned.iloc[0]["InvoiceNo"] == "536365"


def test_clean_transactions_keeps_everything_when_nothing_is_bad():
    df = pd.DataFrame([
        _transaction_row("536365", quantity=5, unit_price=2.0),
        _transaction_row("536366", quantity=1, unit_price=0.01),
    ])

    cleaned = clean_transactions(df)

    assert len(cleaned) == 2


def test_build_daily_demand_zero_fills_missing_days_with_continuous_index():
    # Sales on Jan 1 and Jan 4 only - Jan 2 and Jan 3 have no transactions
    # at all and must still appear in the output, as 0.
    df = pd.DataFrame([
        _transaction_row("536365", quantity=10, date="2024-01-01 09:00:00"),
        _transaction_row("536366", quantity=7, date="2024-01-01 15:00:00"),  # same day, second order
        _transaction_row("536370", quantity=4, date="2024-01-04 11:00:00"),
    ])

    daily = build_daily_demand(df, sku="85123A")

    # Continuous date index: every calendar day from min to max is present,
    # with no gaps, regardless of whether it had any transactions.
    expected_dates = pd.date_range("2024-01-01", "2024-01-04", freq="D")
    assert list(daily["date"]) == list(expected_dates)
    assert len(daily) == 4

    by_date = daily.set_index("date")["units_sold"]
    assert by_date[pd.Timestamp("2024-01-01")] == 17  # 10 + 7, same-day orders summed
    assert by_date[pd.Timestamp("2024-01-02")] == 0    # zero-filled, not dropped
    assert by_date[pd.Timestamp("2024-01-03")] == 0    # zero-filled, not dropped
    assert by_date[pd.Timestamp("2024-01-04")] == 4


def test_build_daily_demand_only_includes_the_requested_sku():
    df = pd.DataFrame([
        _transaction_row("536365", sku="85123A", quantity=10, date="2024-01-01"),
        _transaction_row("536366", sku="OTHERSKU", quantity=999, date="2024-01-01"),
    ])

    daily = build_daily_demand(df, sku="85123A")

    assert daily["units_sold"].sum() == 10
