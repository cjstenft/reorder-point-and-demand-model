"""
prepare_data.py

Turns the raw UCI "Online Retail" transaction log into a clean daily demand
series for a single product (SKU), which is the input every other script in
this project needs.

Why a single SKU? Reorder points are calculated per-item in real warehouses -
you don't set one reorder point for an entire catalog. This script picks one
representative, fast-moving SKU (85123A, "WHITE HANGING HEART T-LIGHT
HOLDER") by default, but any SKU code in the dataset can be passed in.

What "cleaning" means here, and why:
  - Drop cancelled orders (InvoiceNo starting with "C"). A cancellation is a
    customer taking an order back, not new demand - counting it would either
    double-count or wrongly subtract from a day's real sales.
  - Drop rows with Quantity <= 0 or UnitPrice <= 0. These are almost always
    data-entry artifacts, adjustments, or free/testing line items, not
    genuine customer demand.
  - Keep every calendar day in range, including days with zero sales, and
    fill missing days with 0 units sold. A day with no sales is a real,
    informative data point for a demand model - dropping it would make the
    series look busier than it actually is and would corrupt any
    day-of-week seasonality pattern.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

RAW_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "online_retail.csv"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data"


def load_raw_transactions(path: Path) -> pd.DataFrame:
    """Read the raw UCI Online Retail CSV into a DataFrame."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data file not found at {path}.\n"
            "Download it first with:\n"
            '  curl -sL "https://raw.githubusercontent.com/databricks/'
            'Spark-The-Definitive-Guide/master/data/retail-data/all/'
            'online-retail-dataset.csv" -o data/online_retail.csv'
        )
    df = pd.read_csv(
        path,
        dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": str},
        parse_dates=["InvoiceDate"],
    )
    return df


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cancellation / bad-row filters described in the module docstring."""
    before = len(df)

    is_cancellation = df["InvoiceNo"].str.startswith("C", na=False)
    df = df[~is_cancellation]

    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    after = len(df)
    print(f"Cleaning: kept {after:,} of {before:,} rows "
          f"({before - after:,} dropped as cancellations or invalid rows)")
    return df


def build_daily_demand(df: pd.DataFrame, sku: str) -> pd.DataFrame:
    """
    Aggregate cleaned transactions for one SKU into a daily demand series,
    reindexed over the full date range so non-selling days show up as 0
    instead of simply being absent.
    """
    sku_df = df[df["StockCode"] == sku].copy()
    if sku_df.empty:
        raise ValueError(
            f"No transactions found for SKU '{sku}' after cleaning. "
            "Check the StockCode value and try again."
        )

    sku_df["Date"] = sku_df["InvoiceDate"].dt.normalize()
    daily = sku_df.groupby("Date")["Quantity"].sum().rename("units_sold")

    full_range = pd.date_range(start=daily.index.min(), end=daily.index.max(), freq="D")
    daily = daily.reindex(full_range, fill_value=0)
    daily.index.name = "date"

    daily = daily.reset_index()
    daily["units_sold"] = daily["units_sold"].astype(int)
    return daily


def main():
    parser = argparse.ArgumentParser(description="Build a daily demand series for one SKU.")
    parser.add_argument("--sku", default="85123A", help="StockCode to build the series for (default: 85123A)")
    args = parser.parse_args()

    print(f"Loading raw transactions from {RAW_DATA_PATH} ...")
    raw = load_raw_transactions(RAW_DATA_PATH)
    print(f"Loaded {len(raw):,} raw rows.")

    cleaned = clean_transactions(raw)

    print(f"Building daily demand series for SKU {args.sku} ...")
    daily = build_daily_demand(cleaned, args.sku)

    zero_days = (daily["units_sold"] == 0).sum()
    print(f"Series spans {daily['date'].min().date()} to {daily['date'].max().date()} "
          f"({len(daily)} days, {zero_days} of them zero-sales days).")
    print(f"Total units sold: {daily['units_sold'].sum():,}")
    print(f"Mean daily demand: {daily['units_sold'].mean():.2f} units/day")

    out_path = OUTPUT_DIR / f"daily_demand_{args.sku}.csv"
    daily.to_csv(out_path, index=False)
    print(f"Saved processed daily demand series to {out_path}")


if __name__ == "__main__":
    sys.exit(main())
