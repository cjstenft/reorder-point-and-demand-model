"""
reorder_point.py

Turns a demand series into an operational trigger: the inventory level at
which a purchase order should be placed. Computes TWO independent methods
side by side, because one of them rests on an assumption this dataset
actually violates.

METHOD 1 - the normal approximation (standard in inventory management):

    reorder_point = (mean_daily_demand * lead_time) + safety_stock
    safety_stock   = z * std_daily_demand * sqrt(lead_time)

Reading it in plain terms:
  - mean_daily_demand * lead_time is how many units you expect to sell
    while you wait for a new order to arrive (the "lead time demand").
  - safety_stock is an extra cushion on top of that, sized to how
    unpredictable daily demand actually is (std_daily_demand) and how long
    you're exposed to that unpredictability (sqrt(lead_time)).
  - z is a multiplier that comes from your target service level - e.g. a
    95% service level (the odds you don't stock out before the next
    delivery arrives) corresponds to z = 1.645 under a normal-demand
    assumption. Chase a higher service level and z climbs, which pushes
    safety stock up.

This formula assumes demand is approximately normally distributed. On this
SKU it isn't: the bulk-order finding elsewhere in this project (see
memo.md / README.md) shows a handful of large wholesale-scale orders create
a fat right tail, and the standard deviation of daily demand (154.61)
actually EXCEEDS the mean (102.74) - a symmetric bell curve cannot produce
that. Feeding a skewed reality into a symmetric-distribution formula risks
systematically mis-sizing the safety stock, in either direction.

METHOD 2 - empirical (block bootstrap), which makes no distributional
assumption at all: repeatedly draw a random REAL `lead_time`-day window
from the historical demand series (with replacement - the same historical
stretch can be drawn more than once), sum each draw into a synthetic
lead-time-demand sample, and take the target service level's percentile
(95th, by default) directly off that empirical distribution. Sampling real
contiguous windows - rather than resampling individual days independently -
preserves whatever day-to-day autocorrelation and bulk-order clustering
actually exists in the data, instead of assuming a shape for it.

Both methods use the SAME underlying recent-demand window
(--lookback-days), so the comparison in the CSV output isolates the effect
of the distributional assumption, not a difference in what data was used.

Neither method uses the Holt-Winters forecast from forecast.py - see
memo.md for why.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

# Bootstrap settings. 10,000 resamples is far more than the number of
# genuinely distinct windows available (see bootstrap_n_available_windows in
# the output) - the resampling smooths the percentile estimate, but it
# cannot manufacture information beyond what those real windows contain.
# That's a real limitation of this method with only ~90 days of lookback,
# and it's called out explicitly in README.md.
N_BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_RANDOM_SEED = 42

# Service levels for the sensitivity table/chart. This isn't a modeling
# choice - it's the business tradeoff a warehouse manager actually owns
# (how often a stockout is acceptable), so the project shows the cost of
# each option rather than picking one. See memo.md.
SENSITIVITY_SERVICE_LEVELS = [0.90, 0.95, 0.97, 0.99]


def load_daily_demand(sku: str) -> pd.Series:
    path = DATA_DIR / f"daily_demand_{sku}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run prepare_data.py --sku {sku} first."
        )
    df = pd.read_csv(path, parse_dates=["date"])
    return df.set_index("date")["units_sold"].astype(float)


def compute_reorder_point(
    recent_demand: pd.Series,
    lead_time_days: float,
    service_level: float,
) -> dict:
    mean_daily_demand = recent_demand.mean()
    std_daily_demand = recent_demand.std(ddof=1)
    z = norm.ppf(service_level)

    safety_stock = z * std_daily_demand * np.sqrt(lead_time_days)
    lead_time_demand = mean_daily_demand * lead_time_days
    reorder_point = lead_time_demand + safety_stock

    return {
        "mean_daily_demand": mean_daily_demand,
        "std_daily_demand": std_daily_demand,
        "z_score": z,
        "lead_time_days": lead_time_days,
        "service_level": service_level,
        "lead_time_demand": lead_time_demand,
        "safety_stock": safety_stock,
        "reorder_point": reorder_point,
    }


def bootstrap_lead_time_demand(
    recent_demand: pd.Series, window_days: int, n_samples: int, seed: int
) -> np.ndarray:
    """
    Block-bootstrap `n_samples` synthetic lead-time-demand totals: each one
    is the sum of a real, contiguous `window_days`-day stretch drawn at
    random (with replacement) from `recent_demand`. Vectorized via a
    cumulative sum so summing an arbitrary window is O(1) per sample.
    """
    values = recent_demand.to_numpy()
    n = len(values)
    if n < window_days:
        raise ValueError(
            f"Only {n} days of demand history available - too short to build a "
            f"{window_days}-day bootstrap window."
        )

    max_start = n - window_days
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max_start + 1, size=n_samples)

    cumsum = np.concatenate(([0.0], np.cumsum(values)))
    window_sums = cumsum[starts + window_days] - cumsum[starts]
    return window_sums


def compute_empirical_reorder_point(
    recent_demand: pd.Series,
    lead_time_days: float,
    service_level: float,
    lead_time_demand: float,
    n_samples: int = N_BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_RANDOM_SEED,
) -> dict:
    """
    Empirical counterpart to compute_reorder_point(): no assumption about
    the shape of the demand distribution, just a direct percentile of
    resampled real history. `lead_time_demand` is passed in from the normal
    method so both methods report a safety-stock figure built on the exact
    same "expected demand" baseline - only the cushion on top differs.
    """
    window_days = int(round(lead_time_days))
    n_available_windows = len(recent_demand) - window_days + 1

    bootstrap_samples = bootstrap_lead_time_demand(recent_demand, window_days, n_samples, seed)
    percentile = service_level * 100
    empirical_reorder_point = float(np.percentile(bootstrap_samples, percentile))
    empirical_safety_stock = empirical_reorder_point - lead_time_demand

    return {
        "bootstrap_window_days": window_days,
        "bootstrap_n_samples": n_samples,
        "bootstrap_n_available_windows": n_available_windows,
        "bootstrap_percentile": percentile,
        "bootstrap_mean": float(bootstrap_samples.mean()),
        "bootstrap_std": float(bootstrap_samples.std(ddof=1)),
        "empirical_safety_stock": empirical_safety_stock,
        "empirical_reorder_point": empirical_reorder_point,
    }


def service_level_sensitivity(
    recent_demand: pd.Series,
    lead_time_days: float,
    service_levels: list,
    n_samples: int = N_BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_RANDOM_SEED,
) -> pd.DataFrame:
    """
    Recompute both reorder point methods across a range of target service
    levels, holding the lookback data and lead time fixed. Service level
    is a business choice, not something this project can pick "correctly"
    for someone else - this table exists to make its cost visible instead
    of burying it inside one default (95%) number.

    The bootstrap is run ONCE (not once per service level): the resampled
    window sums don't depend on the target service level, only which
    percentile gets read off them does, so re-bootstrapping per row would
    just waste computation without changing anything material.
    """
    mean_daily_demand = recent_demand.mean()
    std_daily_demand = recent_demand.std(ddof=1)
    lead_time_demand = mean_daily_demand * lead_time_days

    window_days = int(round(lead_time_days))
    bootstrap_samples = bootstrap_lead_time_demand(recent_demand, window_days, n_samples, seed)

    rows = []
    for service_level in service_levels:
        z = norm.ppf(service_level)
        safety_stock_normal = z * std_daily_demand * np.sqrt(lead_time_days)
        reorder_point_normal = lead_time_demand + safety_stock_normal

        reorder_point_empirical = float(np.percentile(bootstrap_samples, service_level * 100))
        safety_stock_empirical = reorder_point_empirical - lead_time_demand

        rows.append({
            "service_level": service_level,
            "z_score": z,
            "safety_stock_normal": safety_stock_normal,
            "reorder_point_normal": reorder_point_normal,
            "safety_stock_empirical": safety_stock_empirical,
            "reorder_point_empirical": reorder_point_empirical,
        })

    df = pd.DataFrame(rows)
    df["marginal_units_normal"] = df["reorder_point_normal"].diff()
    df["marginal_units_empirical"] = df["reorder_point_empirical"].diff()
    return df


def plot_service_level_tradeoff(sensitivity_df: pd.DataFrame, path: Path):
    """Line chart: reorder point (empirical/recommended method) vs. target
    service level, with each point direct-labeled and the marginal cost of
    each step annotated - the visual for "each additional 9 of service
    level costs this many units of held inventory." """
    ink = "#0b0b0b"
    secondary_ink = "#52514e"
    muted = "#898781"
    gridline = "#e1e0d9"
    surface = "#fcfcfb"
    blue = "#2a78d6"

    x = sensitivity_df["service_level"].to_numpy() * 100
    y = sensitivity_df["reorder_point_empirical"].to_numpy()

    fig, ax = plt.subplots(figsize=(7.5, 5))
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)

    ax.plot(x, y, color=blue, linewidth=2, marker="o", markersize=8, zorder=3)

    for xi, yi in zip(x, y):
        ax.annotate(f"{yi:,.0f}", xy=(xi, yi), xytext=(0, 12), textcoords="offset points",
                    ha="center", fontsize=10, color=ink, fontweight="bold")

    for i in range(1, len(x)):
        mid_x = (x[i - 1] + x[i]) / 2
        mid_y = (y[i - 1] + y[i]) / 2
        delta = y[i] - y[i - 1]
        ax.annotate(f"+{delta:,.0f}", xy=(mid_x, mid_y), xytext=(0, -18), textcoords="offset points",
                    ha="center", fontsize=9, color=secondary_ink, style="italic")

    ax.set_xlabel("target service level", color=secondary_ink)
    ax.set_ylabel("reorder point, units (empirical method)", color=secondary_ink)
    ax.set_title("The cost of a higher service level", color=ink, fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.0f}%" for v in x], color=ink)
    ax.tick_params(axis="y", colors=secondary_ink)
    ax.grid(axis="y", color=gridline, linewidth=1, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(muted)
    ax.margins(x=0.12, y=0.18)

    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compute a reorder point and safety stock for one SKU.")
    parser.add_argument("--sku", default="85123A", help="StockCode to compute for (default: 85123A)")
    parser.add_argument("--lead-time-days", type=float, default=7, help="Supplier lead time in days (default: 7)")
    parser.add_argument("--service-level", type=float, default=0.95,
                         help="Target probability of not stocking out during lead time (default: 0.95)")
    parser.add_argument("--lookback-days", type=int, default=90,
                         help="Number of most recent days of demand history to use (default: 90)")
    args = parser.parse_args()

    if not (0 < args.service_level < 1):
        raise ValueError("--service-level must be between 0 and 1 (exclusive)")

    series = load_daily_demand(args.sku)
    if args.lookback_days > len(series):
        raise ValueError(
            f"--lookback-days ({args.lookback_days}) is larger than the available "
            f"history ({len(series)} days) for SKU {args.sku}."
        )

    recent_demand = series.iloc[-args.lookback_days:]
    print(f"SKU {args.sku}: using the most recent {args.lookback_days} days of demand history "
          f"({recent_demand.index.min().date()} to {recent_demand.index.max().date()})")

    result = compute_reorder_point(recent_demand, args.lead_time_days, args.service_level)
    empirical_result = compute_empirical_reorder_point(
        recent_demand, args.lead_time_days, args.service_level, result["lead_time_demand"]
    )

    print("\n--- Method 1: normal approximation ---")
    print(f"Mean daily demand:    {result['mean_daily_demand']:.2f} units/day")
    print(f"Std dev daily demand: {result['std_daily_demand']:.2f} units/day")
    print(f"Z-score ({args.service_level:.0%} service level): {result['z_score']:.3f}")
    print(f"Lead time:            {result['lead_time_days']:.1f} days")
    print(f"Lead time demand:     {result['lead_time_demand']:.1f} units")
    print(f"Safety stock:         {result['safety_stock']:.1f} units")
    print(f"REORDER POINT:        {result['reorder_point']:.0f} units")

    print("\n--- Method 2: empirical (block bootstrap) ---")
    print(f"Bootstrap: {empirical_result['bootstrap_n_samples']:,} resampled "
          f"{empirical_result['bootstrap_window_days']}-day windows, drawn from just "
          f"{empirical_result['bootstrap_n_available_windows']} distinct real windows "
          f"available in the {args.lookback_days}-day lookback")
    print(f"Empirical mean {empirical_result['bootstrap_window_days']}-day demand: "
          f"{empirical_result['bootstrap_mean']:.1f} units "
          f"(vs. {result['lead_time_demand']:.1f} under the normal method's mean x lead_time)")
    print(f"Empirical std {empirical_result['bootstrap_window_days']}-day demand:  "
          f"{empirical_result['bootstrap_std']:.1f} units")
    print(f"{empirical_result['bootstrap_percentile']:.0f}th percentile of resampled "
          f"{empirical_result['bootstrap_window_days']}-day demand: "
          f"{empirical_result['empirical_reorder_point']:.1f} units")
    print(f"Implied safety stock: {empirical_result['empirical_safety_stock']:.1f} units "
          f"(percentile minus the same lead-time-demand baseline as Method 1)")
    print(f"EMPIRICAL REORDER POINT: {empirical_result['empirical_reorder_point']:.0f} units")

    diff = empirical_result["empirical_reorder_point"] - result["reorder_point"]
    diff_pct = diff / result["reorder_point"] * 100
    print("\n--- Comparison ---")
    print(f"Normal approximation:  {result['reorder_point']:.0f} units")
    print(f"Empirical bootstrap:   {empirical_result['empirical_reorder_point']:.0f} units")
    print(f"Difference:            {diff:+.0f} units ({diff_pct:+.1f}%)")

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / "reorder_point.csv"
    row = {"sku": args.sku, **result, **empirical_result}
    pd.DataFrame([row]).to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")

    # --- Service-level sensitivity: the tradeoff a warehouse manager owns,
    # not something this project can choose "correctly" on someone else's
    # behalf. Shows the reorder point (both methods) at 90/95/97/99%, and
    # the marginal unit cost of each step up. ---
    sensitivity_df = service_level_sensitivity(recent_demand, args.lead_time_days, SENSITIVITY_SERVICE_LEVELS)

    print("\n--- Service-level sensitivity ---")
    print_df = sensitivity_df.copy()
    print_df["service_level"] = (print_df["service_level"] * 100).map(lambda v: f"{v:.0f}%")
    print(print_df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    print("\nMarginal cost of each step up, empirical (recommended) method:")
    for i in range(1, len(sensitivity_df)):
        prev_sl = sensitivity_df["service_level"].iloc[i - 1] * 100
        curr_sl = sensitivity_df["service_level"].iloc[i] * 100
        marginal = sensitivity_df["marginal_units_empirical"].iloc[i]
        print(f"  {prev_sl:.0f}% -> {curr_sl:.0f}%: +{marginal:.0f} units")

    sensitivity_csv_path = OUTPUT_DIR / "service_level_sensitivity.csv"
    sensitivity_df.to_csv(sensitivity_csv_path, index=False)
    print(f"\nSaved service-level sensitivity table to {sensitivity_csv_path}")

    tradeoff_plot_path = OUTPUT_DIR / "service_level_tradeoff.png"
    plot_service_level_tradeoff(sensitivity_df, tradeoff_plot_path)
    print(f"Saved service-level tradeoff chart to {tradeoff_plot_path}")


if __name__ == "__main__":
    sys.exit(main())
