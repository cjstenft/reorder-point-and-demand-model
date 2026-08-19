"""
verify_claims.py

Re-derives every numeric claim made in memo.md directly from
data/online_retail.csv and checks it against the value memo.md actually
states, printing PASS/FAIL for each. This exists so the memo's numbers are
not just "trust me" - anyone can run this script and get the same answer
independently.

This intentionally recomputes things from the raw data rather than reading
outputs/reorder_point.csv or outputs/forecast_comparison.csv, so a bug that
corrupted one of those output files (or a stale file left over from a
previous run) wouldn't silently pass as "verified."

Claims checked:
  1. Orders >= 200 units: count, % of orders, % of volume
  2. Customer 17450's bulk-order pattern: order count, order sizes, % of volume
  3. All-orders reorder point, normal-approximation method (90-day lookback,
     7-day lead time, 95% service level)
  4. Retail-only reorder point (same parameters, excluding orders >= 200 units)
     and the % reduction vs. the all-orders normal-approximation number
  5. All-orders reorder point, EMPIRICAL (block bootstrap) method - same
     underlying demand data as claim 3, no distributional assumption
  6. Service-level sensitivity (empirical method): reorder point at 90%,
     95%, 97%, and 99% target service levels
  7. Retail-only reorder point, EMPIRICAL (block bootstrap) method - same
     retail-only demand data as claim 4, no distributional assumption. This
     is the fourth cell of the {normal, empirical} x {all orders, retail
     only} 2x2 - see memo.md for why it's the one actually recommended.

Claim 5 independently re-implements the bootstrap here (rather than
importing bootstrap_lead_time_demand from reorder_point.py) for the same
reason every other claim in this file recomputes from raw data instead of
reading reorder_point.py's output: importing the function under test would
only prove the function agrees with itself, not that it's correct. Using
the exact same random seed as reorder_point.py makes this a reproducibility
check as much as a correctness check - a real bootstrap bug (bad window
bounds, a percentile computed on the wrong axis) would very likely change
the result even with a matching seed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "online_retail.csv"
SKU = "85123A"
BULK_ORDER_THRESHOLD = 200  # units per invoice, used to separate "retail" from "bulk/wholesale"
LOOKBACK_DAYS = 90
LEAD_TIME_DAYS = 7
SERVICE_LEVEL = 0.95
N_BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_RANDOM_SEED = 42
SENSITIVITY_SERVICE_LEVELS = [0.90, 0.95, 0.97, 0.99]

# tolerance for floating point / rounding differences vs. the values written in memo.md
ABS_TOL = 0.05
PCT_TOL = 0.05  # percentage points


def check(label: str, computed: float, expected: float, tol: float, unit: str = "") -> bool:
    passed = abs(computed - expected) <= tol
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {label}: computed={computed:.4f}{unit}  memo claims={expected:.4f}{unit}  "
          f"(diff={computed - expected:+.4f}, tolerance=+/-{tol})")
    return passed


def load_cleaned_sku_transactions(sku: str) -> pd.DataFrame:
    """Same cleaning rules as prepare_data.py: drop cancellations and
    non-positive quantity/price rows, then filter to one SKU."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Download it first - see README.md."
        )
    df = pd.read_csv(
        DATA_PATH,
        dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": str},
        parse_dates=["InvoiceDate"],
    )
    df = df[~df["InvoiceNo"].str.startswith("C", na=False)]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    return df[df["StockCode"] == sku].copy()


def daily_series_from_transactions(transactions: pd.DataFrame, full_range: pd.DatetimeIndex) -> pd.Series:
    daily = transactions.groupby("Date")["Quantity"].sum()
    return daily.reindex(full_range, fill_value=0)


def reorder_point_stats(daily_series: pd.Series, lookback_days: int, lead_time_days: float,
                         service_level: float) -> dict:
    recent = daily_series.iloc[-lookback_days:]
    mean_d = recent.mean()
    std_d = recent.std(ddof=1)
    z = norm.ppf(service_level)
    safety_stock = z * std_d * np.sqrt(lead_time_days)
    lead_time_demand = mean_d * lead_time_days
    reorder_point = lead_time_demand + safety_stock
    return {
        "mean_daily_demand": mean_d,
        "std_daily_demand": std_d,
        "safety_stock": safety_stock,
        "reorder_point": reorder_point,
    }


def empirical_reorder_point(daily_series: pd.Series, lookback_days: int, lead_time_days: float,
                             service_level: float, n_samples: int, seed: int) -> float:
    """Same block-bootstrap algorithm as reorder_point.py's
    bootstrap_lead_time_demand() + compute_empirical_reorder_point(),
    reimplemented independently here - see module docstring for why."""
    recent = daily_series.iloc[-lookback_days:].to_numpy()
    window_days = int(round(lead_time_days))
    n = len(recent)
    max_start = n - window_days

    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max_start + 1, size=n_samples)
    cumsum = np.concatenate(([0.0], np.cumsum(recent)))
    window_sums = cumsum[starts + window_days] - cumsum[starts]

    return float(np.percentile(window_sums, service_level * 100))


def main():
    sku_tx = load_cleaned_sku_transactions(SKU)
    sku_tx["Date"] = sku_tx["InvoiceDate"].dt.normalize()
    full_range = pd.date_range(sku_tx["Date"].min(), sku_tx["Date"].max(), freq="D")

    results = []

    # --- Claim set 1: bulk orders (>= 200 units) as a share of orders/volume ---
    print("=" * 78)
    print("Claim: 16 of 2,198 invoices (0.73%) are >=200 units, 27.23% of volume")
    print("=" * 78)
    order_totals = sku_tx.groupby("InvoiceNo")["Quantity"].sum()
    bulk_orders = order_totals[order_totals >= BULK_ORDER_THRESHOLD]

    results.append(check("total order count", len(order_totals), 2198, tol=0))
    results.append(check("bulk order count (>=200 units)", len(bulk_orders), 16, tol=0))
    results.append(check("bulk orders as % of all orders",
                          len(bulk_orders) / len(order_totals) * 100, 0.73, tol=PCT_TOL, unit="%"))
    results.append(check("bulk orders as % of total volume",
                          bulk_orders.sum() / order_totals.sum() * 100, 27.23, tol=PCT_TOL, unit="%"))
    print()

    # --- Claim set 2: customer 17450's order pattern ---
    print("=" * 78)
    print("Claim: customer 17450 placed 9 orders (128-1,010 units each), 10.92% of volume")
    print("=" * 78)
    cust = sku_tx[sku_tx["CustomerID"] == "17450"]
    cust_orders = cust.groupby("InvoiceNo")["Quantity"].sum().sort_values(ascending=False)

    results.append(check("customer 17450 order count", len(cust_orders), 9, tol=0))
    results.append(check("customer 17450 smallest order size", cust_orders.min(), 128, tol=0))
    results.append(check("customer 17450 largest order size", cust_orders.max(), 1010, tol=0))
    results.append(check("customer 17450 % of total SKU volume",
                          cust["Quantity"].sum() / sku_tx["Quantity"].sum() * 100, 10.92, tol=PCT_TOL, unit="%"))
    print()

    # --- Claim set 3: all-orders reorder point ---
    print("=" * 78)
    print("Claim: all-orders reorder point - mean 102.74, std 154.61, safety 672.86, ROP 1392.07")
    print("=" * 78)
    all_daily = daily_series_from_transactions(sku_tx, full_range)
    all_stats = reorder_point_stats(all_daily, LOOKBACK_DAYS, LEAD_TIME_DAYS, SERVICE_LEVEL)

    results.append(check("all-orders mean daily demand", all_stats["mean_daily_demand"], 102.74, tol=ABS_TOL))
    results.append(check("all-orders std daily demand", all_stats["std_daily_demand"], 154.61, tol=ABS_TOL))
    results.append(check("all-orders safety stock", all_stats["safety_stock"], 672.86, tol=ABS_TOL))
    results.append(check("all-orders reorder point", all_stats["reorder_point"], 1392.07, tol=ABS_TOL))
    print()

    # --- Claim set 4: retail-only reorder point + % reduction ---
    print("=" * 78)
    print("Claim: retail-only ROP - mean 79.86, std 71.32, safety 310.40, ROP 869.38 (37.5% reduction)")
    print("=" * 78)
    invoice_totals = sku_tx.groupby("InvoiceNo")["Quantity"].transform("sum")
    retail_tx = sku_tx[invoice_totals < BULK_ORDER_THRESHOLD]
    retail_daily = daily_series_from_transactions(retail_tx, full_range)
    retail_stats = reorder_point_stats(retail_daily, LOOKBACK_DAYS, LEAD_TIME_DAYS, SERVICE_LEVEL)

    results.append(check("retail-only mean daily demand", retail_stats["mean_daily_demand"], 79.86, tol=ABS_TOL))
    results.append(check("retail-only std daily demand", retail_stats["std_daily_demand"], 71.32, tol=ABS_TOL))
    results.append(check("retail-only safety stock", retail_stats["safety_stock"], 310.40, tol=ABS_TOL))
    results.append(check("retail-only reorder point", retail_stats["reorder_point"], 869.38, tol=ABS_TOL))

    pct_reduction = (all_stats["reorder_point"] - retail_stats["reorder_point"]) / all_stats["reorder_point"] * 100
    results.append(check("reorder point % reduction (all -> retail-only)", pct_reduction, 37.5, tol=PCT_TOL, unit="%"))
    print()

    # --- Claim set 5: empirical (block bootstrap) reorder point ---
    print("=" * 78)
    print("Claim: empirical bootstrap reorder point (all-orders demand) = 1,708.0 units")
    print("=" * 78)
    empirical_rop = empirical_reorder_point(
        all_daily, LOOKBACK_DAYS, LEAD_TIME_DAYS, SERVICE_LEVEL, N_BOOTSTRAP_SAMPLES, BOOTSTRAP_RANDOM_SEED
    )
    results.append(check("empirical (bootstrap) reorder point", empirical_rop, 1708.0, tol=ABS_TOL))
    print()

    # --- Claim set 6: service-level sensitivity (empirical method) ---
    print("=" * 78)
    print("Claim: empirical ROP at 90/95/97/99% = 1295.0 / 1708.0 / 1746.0 / 1751.0 units")
    print("=" * 78)
    expected_by_level = {0.90: 1295.0, 0.95: 1708.0, 0.97: 1746.0, 0.99: 1751.0}
    for level in SENSITIVITY_SERVICE_LEVELS:
        rop_at_level = empirical_reorder_point(
            all_daily, LOOKBACK_DAYS, LEAD_TIME_DAYS, level, N_BOOTSTRAP_SAMPLES, BOOTSTRAP_RANDOM_SEED
        )
        results.append(check(f"empirical ROP at {level:.0%} service level",
                              rop_at_level, expected_by_level[level], tol=ABS_TOL))
    print()

    # --- Claim set 7: empirical (block bootstrap) reorder point, retail-only ---
    print("=" * 78)
    print("Claim: empirical bootstrap reorder point (retail-only demand) = 898.0 units")
    print("=" * 78)
    empirical_retail_rop = empirical_reorder_point(
        retail_daily, LOOKBACK_DAYS, LEAD_TIME_DAYS, SERVICE_LEVEL, N_BOOTSTRAP_SAMPLES, BOOTSTRAP_RANDOM_SEED
    )
    results.append(check("empirical (bootstrap) reorder point, retail-only", empirical_retail_rop, 898.0, tol=ABS_TOL))
    print()

    total = len(results)
    passed = sum(results)
    print("=" * 78)
    print(f"{passed}/{total} claims verified against memo.md")
    print("=" * 78)

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
