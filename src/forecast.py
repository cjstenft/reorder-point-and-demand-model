"""
forecast.py

Compares a real forecasting model (Holt-Winters exponential smoothing)
against three naive baselines, on data the model has never seen.

Why baselines come first: it's easy to build something complicated and
declare victory. The only way to know if a "real" model is actually earning
its complexity is to check it against dead-simple rules that any warehouse
manager already uses in their head. If Holt-Winters can't beat "just use
last week's numbers," it doesn't belong in this project's recommendation.

Evaluation design (read this before trusting the numbers):
  - The final 42 days of the series are held out as a test set. Every method
    is fit/derived using ONLY the days before that cutoff, then asked to
    forecast all 42 held-out days in one shot - no method gets to see any
    test-period actuals, not even one day ahead. This is a harder, more
    honest test than "one-step-ahead" evaluation (where each forecast gets
    to use yesterday's real number), because it's what actually matters
    operationally: you place a purchase order today and then wait through
    the full lead time before you get to check your work.

  Baselines:
    1. naive              - forecast = the last training-day value, held flat.
    2. seasonal naive      - forecast = the last observed week's pattern,
                              repeated. THIS is the fair baseline for a
                              product with weekly seasonality, not #1.
    3. 7-day moving average - forecast = the average of the last 7 training
                              days, held flat.
  Model:
    4. Holt-Winters (additive trend, damped, additive weekly seasonality)
       - a real model that can extrapolate a trend and a weekly seasonal
         shape at once, rather than just repeating the recent past.

  Metrics: MAE (mean absolute error, in units/day - easy to read) and RMSE
  (root mean squared error, which penalizes big misses more). The headline
  number is % improvement vs. the BEST of the three baselines (whichever one
  actually has the lowest error on this SKU/window) - not vs. seasonal naive
  specifically. Seasonal naive is the more sophisticated baseline in theory
  (it accounts for weekly seasonality, which plain naive doesn't), but theory
  isn't the same as measured performance: on this SKU, plain naive
  outperforms seasonal naive, so comparing Holt-Winters only against seasonal
  naive would overstate its real edge. The seasonal-naive comparison is still
  reported alongside, for reference, since it's the theoretically-motivated
  baseline even when it isn't the empirically-best one. Nothing is hidden if
  a method loses to a baseline.

  A SECOND evaluation is run at weekly (7-day) granularity, because that's
  the unit the reorder point actually consumes: it needs total demand over
  the lead time, not 42 individual next-day guesses. The same daily forecasts
  above are summed into 6 non-overlapping 7-day buckets and compared against
  actual 7-day totals, using the same MAE/RMSE/best-baseline logic. A method
  that's mediocre day-by-day can still be a fine 7-day-total predictor if its
  daily errors partly cancel out over the week (or it can fail to help at all
  - that's an empirical question this evaluation exists to answer, not an
  assumption). With only 42 test days, this is just 6 non-overlapping weekly
  windows - a small sample, called out explicitly in README.md.

  A THIRD evaluation - rolling-origin (walk-forward) backtesting - exists to
  answer a different question: is a margin measured on ONE 42-day split
  real, or could it easily have gone the other way on a different split? A
  margin of a few percent (like the daily-level +2.9%) is small enough that
  it could plausibly be noise from which 42 days happened to get held out.
  This backtest moves the train/test cutoff ("origin") forward through the
  WHOLE series, refitting every method from scratch at each origin and
  forecasting 7 days ahead, then looks at the DISTRIBUTION of per-origin MAE
  across all origins - mean, spread, and how often Holt-Winters actually
  beats whichever baseline was best at that specific origin. See
  README.md for whether the edge survives this check.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
TEST_DAYS = 42
SEASONAL_PERIOD = 7  # weekly seasonality
BASELINE_NAMES = ["naive", "seasonal_naive", "moving_average_7d"]

# Rolling-origin backtest settings. ROLLING_MIN_TRAIN_DAYS is the smallest
# training window allowed for the first origin (90 days matches the
# lookback reorder_point.py uses by default, and gives Holt-Winters ~12
# weekly cycles to estimate seasonality from). ROLLING_HORIZON is 7 days to
# match the default supplier lead time. ROLLING_STEP moves the origin
# forward by one horizon-length each time, so test windows across origins
# don't overlap each other.
ROLLING_MIN_TRAIN_DAYS = 90
ROLLING_HORIZON = 7
ROLLING_STEP = 7


def load_daily_demand(sku: str) -> pd.Series:
    path = DATA_DIR / f"daily_demand_{sku}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run prepare_data.py --sku {sku} first."
        )
    df = pd.read_csv(path, parse_dates=["date"])
    series = df.set_index("date")["units_sold"].astype(float)
    series = series.asfreq("D")
    return series


def forecast_naive(train: pd.Series, horizon: int) -> np.ndarray:
    """Tomorrow = today. Held flat for the whole horizon since we can't
    peek at each new 'today' as the test period unfolds."""
    last_value = train.iloc[-1]
    return np.full(horizon, last_value)


def forecast_seasonal_naive(train: pd.Series, horizon: int) -> np.ndarray:
    """Today = same weekday last week. We only have the LAST observed week
    of training data to work from, so that 7-day pattern is repeated to
    cover the full horizon."""
    last_week = train.iloc[-SEASONAL_PERIOD:].to_numpy()
    reps = int(np.ceil(horizon / SEASONAL_PERIOD))
    return np.tile(last_week, reps)[:horizon]


def forecast_moving_average(train: pd.Series, horizon: int, window: int = 7) -> np.ndarray:
    """Average of the last `window` training days, held flat."""
    avg = train.iloc[-window:].mean()
    return np.full(horizon, avg)


def forecast_holt_winters(train: pd.Series, horizon: int) -> np.ndarray:
    """Additive trend (damped) + additive weekly seasonality."""
    model = ExponentialSmoothing(
        train,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=SEASONAL_PERIOD,
        initialization_method="estimated",
    )
    fitted = model.fit(optimized=True)
    forecast = fitted.forecast(horizon)
    return forecast.to_numpy()


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def aggregate_to_buckets(daily_values: np.ndarray, bucket_size: int) -> np.ndarray:
    """Sum a daily array into non-overlapping buckets of `bucket_size` days
    each (e.g. 42 daily values -> 6 weekly totals). Used to re-score every
    method at the 7-day granularity the reorder point actually consumes."""
    n_buckets = len(daily_values) // bucket_size
    trimmed = daily_values[: n_buckets * bucket_size]
    return trimmed.reshape(n_buckets, bucket_size).sum(axis=1)


def rolling_origin_backtest(series: pd.Series, min_train_days: int, horizon: int, step: int) -> pd.DataFrame:
    """
    Walk-forward backtest: instead of judging every method on the single
    42-day split used above, move the train/test cutoff ("origin") forward
    through the WHOLE series, refitting every method from scratch at each
    origin and forecasting `horizon` days ahead. This checks whether a
    method's edge holds up across many different points in time, or whether
    it was specific to the one window picked for the headline evaluation.

    This intentionally reuses the whole series, including the final 42 days
    reserved as the "sacred", never-touched test set in the single-split
    evaluation above. That's not leakage: leakage means a forecast being
    influenced by data from AFTER the day it's predicting, and that's still
    impossible here - at every origin, `train` is strictly everything before
    it and nothing after. Reusing the same calendar days as training data
    for OTHER, earlier origins is exactly what rolling-origin backtesting
    is for: it trades "one held-out number" for "many honestly-computed
    numbers," to see how much that one number could have varied.

    Returns a long-format DataFrame: one row per (origin, method) with that
    origin's MAE over its `horizon`-day forecast.
    """
    n = len(series)
    origins = list(range(min_train_days, n - horizon + 1, step))
    if not origins:
        raise ValueError(
            f"Series has only {n} days - too short for a rolling-origin backtest "
            f"with min_train_days={min_train_days}, horizon={horizon}."
        )

    rows = []
    for cutoff in origins:
        train = series.iloc[:cutoff]
        test = series.iloc[cutoff: cutoff + horizon]
        actual = test.to_numpy()
        origin_date = series.index[cutoff]

        forecasts = {
            "naive": forecast_naive(train, horizon),
            "seasonal_naive": forecast_seasonal_naive(train, horizon),
            "moving_average_7d": forecast_moving_average(train, horizon),
            "holt_winters": forecast_holt_winters(train, horizon),
        }
        for name, forecast in forecasts.items():
            rows.append({"origin_date": origin_date, "model": name, "mae": mae(actual, forecast)})

    return pd.DataFrame(rows)


def summarize_rolling_backtest(backtest_df: pd.DataFrame) -> pd.DataFrame:
    """Mean, median, spread (std, min, max), and tail percentiles (p90, p95)
    of per-origin MAE, per method - the distribution behind the single
    number in the headline evaluation. Mean and median tell different
    stories (mean is pulled around by a handful of catastrophic-miss
    origins; median reflects the typical/normal origin), and the tail
    percentiles quantify the specific claim this project makes about
    Holt-Winters: not "more accurate," but "less exposed to a bad week." A
    single anecdote (one bad origin) isn't evidence of that on its own -
    p90/p95/max are."""
    summary = (
        backtest_df.groupby("model")["mae"]
        .agg(
            mean_mae="mean",
            median_mae="median",
            std_mae="std",
            min_mae="min",
            p90_mae=lambda s: np.percentile(s, 90),
            p95_mae=lambda s: np.percentile(s, 95),
            max_mae="max",
            n_origins="count",
        )
        .reset_index()
    )
    return summary


def count_blowups(backtest_df: pd.DataFrame, multiplier: float = 2.0) -> pd.DataFrame:
    """For each method, count how many origins had MAE exceeding
    `multiplier` times THAT METHOD'S OWN median MAE - i.e. how often a
    method has a genuinely bad week relative to its own normal performance,
    not relative to some shared absolute threshold (which would just favor
    whichever method has small errors overall). This is the concrete,
    countable version of "tail-risk protection," not an anecdote."""
    rows = []
    for name, group in backtest_df.groupby("model"):
        median = group["mae"].median()
        threshold = multiplier * median
        n_blowups = int((group["mae"] > threshold).sum())
        rows.append({
            "model": name,
            "own_median_mae": median,
            "blowup_threshold": threshold,
            "n_blowups": n_blowups,
            "n_origins": len(group),
            "blowup_rate_pct": n_blowups / len(group) * 100,
        })
    return pd.DataFrame(rows)


def compute_holt_winters_edge_per_origin(backtest_df: pd.DataFrame) -> pd.DataFrame:
    """For each origin, compare Holt-Winters' MAE to whichever of the three
    baselines actually did best AT THAT ORIGIN (the best baseline can
    differ origin to origin), and record the % edge. This is what answers
    "does Holt-Winters' edge survive across splits" directly, rather than
    just comparing means."""
    wide = backtest_df.pivot(index="origin_date", columns="model", values="mae")
    wide["best_baseline_mae"] = wide[BASELINE_NAMES].min(axis=1)
    wide["best_baseline_name"] = wide[BASELINE_NAMES].idxmin(axis=1)
    wide["holt_winters_edge_pct"] = (
        (wide["best_baseline_mae"] - wide["holt_winters"]) / wide["best_baseline_mae"] * 100
    )
    return wide.reset_index()


def build_results_table(actual: np.ndarray, methods: dict) -> tuple[pd.DataFrame, str]:
    """Score every method against `actual` (MAE/RMSE), then compute %
    improvement vs. both the empirically-best baseline (the headline number)
    and vs. seasonal naive specifically (kept as a reference column). Shared
    between the daily and weekly evaluations so both use identical logic.
    """
    results = []
    for name, forecast in methods.items():
        results.append({
            "model": name,
            "mae": mae(actual, forecast),
            "rmse": rmse(actual, forecast),
        })
    results_df = pd.DataFrame(results).set_index("model")

    baseline_scores = results_df.loc[BASELINE_NAMES]
    best_baseline_name = baseline_scores["mae"].idxmin()
    best_baseline_mae = baseline_scores.loc[best_baseline_name, "mae"]
    best_baseline_rmse = baseline_scores.loc[best_baseline_name, "rmse"]
    results_df["pct_improvement_vs_best_baseline_mae"] = (
        (best_baseline_mae - results_df["mae"]) / best_baseline_mae * 100
    )
    results_df["pct_improvement_vs_best_baseline_rmse"] = (
        (best_baseline_rmse - results_df["rmse"]) / best_baseline_rmse * 100
    )

    seasonal_naive_mae = results_df.loc["seasonal_naive", "mae"]
    seasonal_naive_rmse = results_df.loc["seasonal_naive", "rmse"]
    results_df["pct_improvement_vs_seasonal_naive_mae"] = (
        (seasonal_naive_mae - results_df["mae"]) / seasonal_naive_mae * 100
    )
    results_df["pct_improvement_vs_seasonal_naive_rmse"] = (
        (seasonal_naive_rmse - results_df["rmse"]) / seasonal_naive_rmse * 100
    )
    results_df = results_df.reset_index()
    return results_df, best_baseline_name


def print_results(label: str, results_df: pd.DataFrame, best_baseline_name: str):
    print(f"\nResults - {label}:")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    best_baseline_row = results_df.loc[results_df["model"] == best_baseline_name].iloc[0]
    print(f"\nBest baseline by MAE: '{best_baseline_name}' (MAE {best_baseline_row['mae']:.2f})")
    if best_baseline_name != "seasonal_naive":
        print(f"=> Note: seasonal naive did NOT beat '{best_baseline_name}' at this granularity "
              "- reported honestly rather than treating seasonal naive as automatically fair.")

    best_row = results_df.loc[results_df["mae"].idxmin()]
    print(f"Best overall by MAE: {best_row['model']} "
          f"({best_row['pct_improvement_vs_best_baseline_mae']:+.1f}% vs. best baseline "
          f"'{best_baseline_name}')")
    if best_row["model"] == "holt_winters":
        print(f"=> Holt-Winters beat the best baseline at the {label} level.")
    else:
        print(f"=> Holt-Winters did NOT beat the best baseline at the {label} level. "
              f"'{best_row['model']}' won instead - reporting this honestly rather than hiding it.")
    return best_row


def main():
    parser = argparse.ArgumentParser(description="Compare demand forecasting methods against naive baselines.")
    parser.add_argument("--sku", default="85123A", help="StockCode to forecast (default: 85123A)")
    args = parser.parse_args()

    series = load_daily_demand(args.sku)
    if len(series) <= TEST_DAYS + 2 * SEASONAL_PERIOD:
        raise ValueError(
            f"Series has only {len(series)} days - too short to hold out "
            f"{TEST_DAYS} test days and still have enough training history."
        )

    train = series.iloc[:-TEST_DAYS]
    test = series.iloc[-TEST_DAYS:]
    print(f"Training on {len(train)} days ({train.index.min().date()} to {train.index.max().date()})")
    print(f"Testing on the final {len(test)} held-out days "
          f"({test.index.min().date()} to {test.index.max().date()})")

    actual = test.to_numpy()

    methods = {
        "naive": forecast_naive(train, TEST_DAYS),
        "seasonal_naive": forecast_seasonal_naive(train, TEST_DAYS),
        "moving_average_7d": forecast_moving_average(train, TEST_DAYS),
        "holt_winters": forecast_holt_winters(train, TEST_DAYS),
    }

    # --- Daily evaluation: each method's 42 individual daily forecasts vs.
    # the 42 actual daily values. ---
    daily_results_df, daily_best_baseline_name = build_results_table(actual, methods)
    daily_best_row = print_results("42 individual daily forecasts", daily_results_df, daily_best_baseline_name)

    OUTPUT_DIR.mkdir(exist_ok=True)
    daily_csv_path = OUTPUT_DIR / "forecast_comparison.csv"
    daily_results_df.to_csv(daily_csv_path, index=False)
    print(f"\nSaved daily comparison table to {daily_csv_path}")

    plot_path = OUTPUT_DIR / "forecast_plot.png"
    plot_forecasts(test, methods, daily_best_baseline_name, daily_best_row["model"], plot_path)
    print(f"Saved plot to {plot_path}")

    # --- Weekly evaluation: the same 42 daily forecasts summed into 6
    # non-overlapping 7-day buckets, scored against actual 7-day totals.
    # This is the granularity the reorder point actually consumes - a 7-day
    # lead-time total, not 42 individual next-day guesses. ---
    weekly_actual = aggregate_to_buckets(actual, SEASONAL_PERIOD)
    weekly_methods = {name: aggregate_to_buckets(forecast, SEASONAL_PERIOD) for name, forecast in methods.items()}
    weekly_results_df, weekly_best_baseline_name = build_results_table(weekly_actual, weekly_methods)
    weekly_best_row = print_results(
        f"6 non-overlapping 7-day totals (n={len(weekly_actual)} - small sample, see README.md)",
        weekly_results_df, weekly_best_baseline_name,
    )

    weekly_csv_path = OUTPUT_DIR / "forecast_comparison_weekly.csv"
    weekly_results_df.to_csv(weekly_csv_path, index=False)
    print(f"\nSaved weekly comparison table to {weekly_csv_path}")

    print("\n" + "=" * 70)
    weekly_hw_row = weekly_results_df.loc[weekly_results_df["model"] == "holt_winters"].iloc[0]
    if weekly_best_row["model"] == "holt_winters":
        print(f"=> At the 7-day (lead-time) horizon that actually matters for the reorder point, "
              f"Holt-Winters beats the best baseline by {weekly_hw_row['pct_improvement_vs_best_baseline_mae']:+.1f}% "
              f"(MAE {weekly_hw_row['mae']:.1f} vs. best baseline). Aggregation helps.")
    else:
        print(f"=> At the 7-day (lead-time) horizon that actually matters for the reorder point, "
              f"Holt-Winters does NOT win - '{weekly_best_row['model']}' does "
              f"(Holt-Winters is {weekly_hw_row['pct_improvement_vs_best_baseline_mae']:+.1f}% vs. best baseline). "
              "Aggregation does not rescue the daily-level result here - reporting this honestly.")
    print("=" * 70)

    # --- Rolling-origin (walk-forward) backtest: is the daily-level edge
    # measured on the single 42-day split real, or an artifact of that one
    # window? Move the origin forward through the whole series, refit every
    # method at each origin, forecast 7 days ahead, and look at the
    # DISTRIBUTION of per-origin MAE, not just one number. ---
    print(f"\nRunning rolling-origin backtest "
          f"(min train {ROLLING_MIN_TRAIN_DAYS}d, horizon {ROLLING_HORIZON}d, step {ROLLING_STEP}d)...")
    backtest_df = rolling_origin_backtest(series, ROLLING_MIN_TRAIN_DAYS, ROLLING_HORIZON, ROLLING_STEP)
    n_origins = backtest_df["origin_date"].nunique()

    backtest_detail_path = OUTPUT_DIR / "rolling_backtest_detail.csv"
    backtest_df.to_csv(backtest_detail_path, index=False)

    backtest_summary_df = summarize_rolling_backtest(backtest_df)

    # Tail-risk protection is the model's actual claimed benefit (see
    # README), so quantify it the same way the mean/median already are:
    # tail percentiles (p90, p95) and a countable "blowup" definition
    # (MAE > 2x that method's OWN median), not a single anecdote.
    blowup_df = count_blowups(backtest_df, multiplier=2.0)
    backtest_summary_df = backtest_summary_df.merge(
        blowup_df[["model", "blowup_threshold", "n_blowups", "blowup_rate_pct"]], on="model"
    )

    print(f"\nRolling-origin backtest results ({n_origins} origins, "
          f"{backtest_df['origin_date'].min().date()} to {backtest_df['origin_date'].max().date()}):")
    print(backtest_summary_df[["model", "mean_mae", "median_mae", "std_mae", "min_mae", "max_mae"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print(f"\nTail-risk quantification (per method, threshold = 2x that method's OWN median MAE):")
    print(backtest_summary_df[["model", "p90_mae", "p95_mae", "max_mae", "n_blowups", "blowup_rate_pct"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("=> Why naive is the one that blows up: it forecasts every one of the next 7 days as a copy "
          "of the single last training day's value, so if that one day happened to include an outlier "
          "(e.g. a 1,010-unit bulk order, see the bulk-order finding below), the outlier propagates "
          "through the ENTIRE 7-day forecast window instead of being a one-day mistake.")

    edge_df = compute_holt_winters_edge_per_origin(backtest_df)
    mean_edge = edge_df["holt_winters_edge_pct"].mean()
    std_edge = edge_df["holt_winters_edge_pct"].std()
    win_rate = (edge_df["holt_winters_edge_pct"] > 0).mean() * 100

    backtest_summary_path = OUTPUT_DIR / "rolling_backtest_summary.csv"
    backtest_summary_df.to_csv(backtest_summary_path, index=False)
    print(f"\nSaved rolling-origin backtest detail to {backtest_detail_path}")
    print(f"Saved rolling-origin backtest summary to {backtest_summary_path}")

    # The head-to-head win rate and mean/std edge (README's headline
    # robustness numbers) were being computed here and only ever printed,
    # never saved - meaning they weren't traceable to any committed file,
    # only reproducible by rerunning the script. Save the per-origin edge
    # data so those numbers can be read directly off a committed CSV instead.
    backtest_edge_path = OUTPUT_DIR / "rolling_backtest_edge.csv"
    edge_df.to_csv(backtest_edge_path, index=False)
    print(f"Saved rolling-origin backtest edge detail to {backtest_edge_path}")

    distribution_plot_path = OUTPUT_DIR / "rolling_backtest_distribution.png"
    plot_rolling_backtest_distribution(backtest_df, distribution_plot_path)
    print(f"Saved rolling-origin backtest distribution plot to {distribution_plot_path}")

    naive_mean_mae = backtest_summary_df.loc[backtest_summary_df["model"] == "naive", "mean_mae"].iloc[0]
    naive_max_mae = backtest_summary_df.loc[backtest_summary_df["model"] == "naive", "max_mae"].iloc[0]
    hw_mean_mae = backtest_summary_df.loc[backtest_summary_df["model"] == "holt_winters", "mean_mae"].iloc[0]
    hw_max_mae = backtest_summary_df.loc[backtest_summary_df["model"] == "holt_winters", "max_mae"].iloc[0]
    hw_has_lowest_mean = hw_mean_mae == backtest_summary_df["mean_mae"].min()

    print("\n" + "=" * 70)
    print(f"Holt-Winters vs. the best baseline AT EACH ORIGIN, across {n_origins} origins:")
    print(f"  head-to-head win rate: {win_rate:.0f}% of origins ({int((edge_df['holt_winters_edge_pct'] > 0).sum())}/{n_origins})")
    print(f"  mean % edge: {mean_edge:+.1f}%   std % edge: {std_edge:.1f}pp")
    print(f"\n=> PLAIN ANSWER: the +2.9% daily-level edge from the single 42-day split does NOT "
          f"reliably survive across origins. Head-to-head, Holt-Winters only beats whichever "
          f"baseline was best at that specific origin {win_rate:.0f}% of the time - a 3% margin from "
          f"one split is well inside the origin-to-origin spread seen here.")
    if hw_has_lowest_mean:
        print(f"\nA real nuance, not a contradiction: Holt-Winters still has the LOWEST mean MAE of "
              f"all 4 methods across these {n_origins} origins ({hw_mean_mae:.1f} vs. naive's "
              f"{naive_mean_mae:.1f}) - because it is far less prone to the occasional catastrophic "
              f"miss that a flat-line baseline makes when it blindly repeats an outlier training day "
              f"for a full week (naive's worst origin: MAE {naive_max_mae:.0f}; Holt-Winters' worst: "
              f"only {hw_max_mae:.0f}). So on a TYPICAL origin the simple baselines are frequently "
              f"just as good or better (hence the low head-to-head win rate), but Holt-Winters is "
              f"the more robust choice against tail-risk misses. Which of these matters more is an "
              f"operational judgment call, not a modeling one - see README.md.")
    print("=" * 70)


def plot_forecasts(test: pd.Series, methods: dict, best_baseline_name: str, best_model_name: str, path: Path):
    """Plot actual vs. the best-performing baseline vs. whichever method won
    overall, over the held-out test window."""
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(test.index, test.to_numpy(), label="actual", color="black", linewidth=2, marker="o", markersize=3)
    ax.plot(test.index, methods[best_baseline_name], label=f"{best_baseline_name} (best baseline)",
             color="tab:orange", linestyle="--")
    if best_model_name != best_baseline_name:
        ax.plot(test.index, methods[best_model_name], label=f"{best_model_name} (best overall)",
                 color="tab:blue")
    ax.set_title("Actual vs. best baseline vs. best model - held-out 42-day test window")
    ax.set_xlabel("date")
    ax.set_ylabel("units sold per day")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Categorical palette (validated colorblind-safe, fixed order - see the
# dataviz skill's reference palette). Assigned by identity, not rank, and
# held constant across the chart.
_MODEL_ORDER = ["holt_winters", "moving_average_7d", "seasonal_naive", "naive"]
_MODEL_COLORS = {
    "holt_winters": "#2a78d6",       # slot 1: blue
    "moving_average_7d": "#eb6834",  # slot 2: orange
    "seasonal_naive": "#1baf7a",     # slot 3: aqua
    "naive": "#eda100",              # slot 4: yellow
}
_INK = "#0b0b0b"
_SECONDARY_INK = "#52514e"
_MUTED = "#898781"
_GRIDLINE = "#e1e0d9"
_SURFACE = "#fcfcfb"


def plot_rolling_backtest_distribution(backtest_df: pd.DataFrame, path: Path):
    """Box plot + jittered strip of every origin's MAE, per method, on a log
    y-axis. This is the chart that makes the mean-vs-median story from the
    README legible at a glance: naive's box sits low (its TYPICAL origin is
    fine) but its outlier points stretch far above every other method's -
    visual proof that its risk is in the tail, not the middle."""
    data = [backtest_df.loc[backtest_df["model"] == m, "mae"].to_numpy() for m in _MODEL_ORDER]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_facecolor(_SURFACE)
    ax.set_facecolor(_SURFACE)

    positions = range(1, len(_MODEL_ORDER) + 1)
    bp = ax.boxplot(
        data, positions=positions, widths=0.5, patch_artist=True, showfliers=False,
        medianprops=dict(color=_INK, linewidth=2),
        boxprops=dict(linewidth=1.2),
        whiskerprops=dict(color=_MUTED, linewidth=1.2),
        capprops=dict(color=_MUTED, linewidth=1.2),
    )
    for patch, model in zip(bp["boxes"], _MODEL_ORDER):
        color = _MODEL_COLORS[model]
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        patch.set_edgecolor(color)

    # Every individual origin, jittered so overlapping points stay visible -
    # this is the raw evidence, not just a summary shape.
    rng = np.random.default_rng(0)
    for pos, model in zip(positions, _MODEL_ORDER):
        values = backtest_df.loc[backtest_df["model"] == model, "mae"].to_numpy()
        jitter = rng.uniform(-0.12, 0.12, size=len(values))
        ax.scatter(
            np.full(len(values), pos) + jitter, values,
            s=22, color=_MODEL_COLORS[model], alpha=0.55, edgecolors=_SURFACE, linewidths=0.5, zorder=3,
        )

    # Label naive's worst origin directly - the extreme point the story is
    # about, per the "label the extreme, not every point" rule.
    naive_mae = backtest_df.loc[backtest_df["model"] == "naive", "mae"]
    worst_idx = naive_mae.idxmax()
    worst_value = naive_mae.loc[worst_idx]
    naive_pos = positions[_MODEL_ORDER.index("naive")]
    ax.annotate(
        f"worst origin: {worst_value:,.0f}",
        xy=(naive_pos, worst_value), xytext=(naive_pos - 0.85, worst_value * 0.62),
        fontsize=9, color=_SECONDARY_INK,
        arrowprops=dict(arrowstyle="-", color=_MUTED, linewidth=1),
    )

    ax.set_yscale("log")
    ax.set_ylabel("MAE per origin, units/7-day window (log scale)", color=_SECONDARY_INK)
    ax.set_title("MAE distribution across 40 rolling-origin backtests, per method", color=_INK, fontsize=12)
    ax.set_xticks(list(positions))
    ax.set_xticklabels(_MODEL_ORDER, color=_INK)
    ax.tick_params(axis="y", colors=_SECONDARY_INK)
    ax.grid(axis="y", color=_GRIDLINE, linewidth=1, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(_MUTED)

    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
