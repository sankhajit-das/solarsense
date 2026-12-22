"""Leakage-safe rolling forecast evaluation for simulated Bhadla data."""

from pathlib import Path

import numpy as np
import pandas as pd

from solarsense.forecasting.analogues import (
    ForecastConfig,
    forecast_scenarios,
)

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "bhadla_optimized_2024.parquet"
OUTPUT_PATH = ROOT / "data" / "processed" / "bhadla_forecast_backtest_2024.csv"

YEAR = 2024
TIMEZONE = "Asia/Kolkata"
FEATURE_COLUMNS = [
    "clean_energy_kwh",
    "deposition_g_m2",
    "rainfall_mm",
]


def load_backtest_data() -> pd.DataFrame:
    """Load and validate the hourly inputs needed by the forecaster."""
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Backtest input not found: {INPUT_PATH}")

    source = pd.read_parquet(INPUT_PATH)

    if not isinstance(source.index, pd.DatetimeIndex):
        raise ValueError("Expected the Parquet data to have a DatetimeIndex.")

    if source.index.tz is None or str(source.index.tz) != TIMEZONE:
        raise ValueError(f"Expected timestamps in the {TIMEZONE} timezone.")

    if not source.index.is_monotonic_increasing:
        raise ValueError("Input timestamps must be in chronological order.")

    if not source.index.is_unique:
        raise ValueError("Input contains duplicate timestamps.")

    missing = sorted(set(FEATURE_COLUMNS) - set(source.columns))
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    data = source.loc[:, FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")

    expected_index = pd.date_range(
        start=pd.Timestamp(f"{YEAR}-01-01 00:00", tz=TIMEZONE),
        end=pd.Timestamp(f"{YEAR}-12-31 23:00", tz=TIMEZONE),
        freq="h",
    )

    if not data.index.as_unit("ns").equals(expected_index.as_unit("ns")):
        raise ValueError(
            f"Expected a complete hourly dataset for {YEAR} in {TIMEZONE}."
        )

    values = data.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Forecast input contains missing or non-finite values.")

    if (values < 0).any():
        raise ValueError("Forecast input contains negative values.")

    return data


def run_backtest(data: pd.DataFrame) -> pd.DataFrame:
    """Forecast the next 24 hours at each 05:00 decision time."""
    config = ForecastConfig(
        horizon_days=14,
        lookback_days=3,
        neighbours=8,
    )

    first_issue = pd.Timestamp(f"{YEAR}-01-02 05:00", tz=TIMEZONE)
    last_issue = pd.Timestamp(f"{YEAR}-12-30 05:00", tz=TIMEZONE)
    issue_times = pd.date_range(first_issue, last_issue, freq="24h")

    records = []

    for issue_time in issue_times:
        # Strictly exclude the issue time and all later observations.
        history = data.loc[data.index < issue_time, FEATURE_COLUMNS]
        history_values = history.to_numpy(dtype=float)

        if len(history_values) < 24:
            raise ValueError(f"Insufficient 24-hour history at {issue_time}.")

        scenarios = forecast_scenarios(history_values, config)

        if (
            scenarios.ndim != 3
            or scenarios.shape[1] < 24
            or scenarios.shape[2] != len(FEATURE_COLUMNS)
        ):
            raise ValueError(f"Unexpected forecast scenario shape: {scenarios.shape}")

        # Aggregate the first 24 hours of each analogue scenario, then average.
        scenario_daily_energy = scenarios[:, :24, 0].sum(axis=1)
        analogue_forecast = float(scenario_daily_energy.mean())

        # Baseline: repeat the immediately preceding 24-hour generation.
        persistence_forecast = float(history_values[-24:, 0].sum())

        target_end = issue_time + pd.Timedelta(hours=24)
        target_mask = (data.index >= issue_time) & (data.index < target_end)
        target = data.loc[target_mask, "clean_energy_kwh"]

        if len(target) != 24:
            raise ValueError(
                f"Expected 24 target hours for {issue_time}; found {len(target)}."
            )

        actual = float(target.sum())
        complete_history_days = len(history_values) // 24
        fallback_threshold = config.lookback_days + config.horizon_days + 1
        mode = (
            "historical_analogue"
            if complete_history_days >= fallback_threshold
            else "persistence_fallback"
        )

        records.append(
            {
                "issue_timestamp": issue_time.isoformat(),
                "actual_generation_kwh": actual,
                "analogue_forecast_kwh": analogue_forecast,
                "persistence_forecast_kwh": persistence_forecast,
                "analogue_error_kwh": analogue_forecast - actual,
                "persistence_error_kwh": persistence_forecast - actual,
                "forecast_mode": mode,
                "scenario_count": int(scenarios.shape[0]),
                "complete_history_days": complete_history_days,
            }
        )

    if not records:
        raise ValueError("No forecast dates were evaluated.")

    return pd.DataFrame(records)


def forecast_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    """Return standard error metrics for daily energy forecasts."""
    errors = predicted - actual
    total_actual = float(np.abs(actual).sum())

    if total_actual <= 0:
        raise ValueError("Cannot calculate WAPE with zero total generation.")

    return {
        "MAE_kWh": float(np.abs(errors).mean()),
        "RMSE_kWh": float(np.sqrt(np.square(errors).mean())),
        "WAPE_pct": float(np.abs(errors).sum() / total_actual * 100),
        "mean_bias_kWh": float(errors.mean()),
    }


def main() -> None:
    data = load_backtest_data()
    results = run_backtest(data)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    actual = results["actual_generation_kwh"].to_numpy(dtype=float)
    analogue = results["analogue_forecast_kwh"].to_numpy(dtype=float)
    persistence = results["persistence_forecast_kwh"].to_numpy(dtype=float)

    summary = pd.DataFrame(
        [
            {
                "forecast": "Historical analogue (with fallback)",
                **forecast_metrics(actual, analogue),
            },
            {
                "forecast": "24-hour persistence",
                **forecast_metrics(actual, persistence),
            },
        ]
    )

    mode_counts = results["forecast_mode"].value_counts()
    analogue_days = int(mode_counts.get("historical_analogue", 0))
    fallback_days = int(mode_counts.get("persistence_fallback", 0))

    print("Rolling 24-hour-ahead forecast evaluation")
    print(f"Forecasts evaluated: {len(results):,}")
    print(f"Historical-analogue mode: {analogue_days:,}")
    print(f"Persistence cold-start fallback: {fallback_days:,}")
    print("\nError metrics (kWh per 24-hour forecast):")
    print(
        summary.to_string(
            index=False,
            formatters={
                "MAE_kWh": lambda value: f"{value:,.1f}",
                "RMSE_kWh": lambda value: f"{value:,.1f}",
                "WAPE_pct": lambda value: f"{value:.2f}%",
                "mean_bias_kWh": lambda value: f"{value:+,.1f}",
            },
        )
    )

    baseline_mae = float(
        summary.loc[summary["forecast"] == "24-hour persistence", "MAE_kWh"].iloc[0]
    )
    analogue_mae = float(
        summary.loc[
            summary["forecast"] == "Historical analogue (with fallback)",
            "MAE_kWh",
        ].iloc[0]
    )

    if baseline_mae > 0:
        mae_reduction = (baseline_mae - analogue_mae) / baseline_mae * 100
        print(
            "\nAnalogue MAE reduction vs persistence: "
            f"{mae_reduction:+.2f}% "
            "(positive means lower error)."
        )

    print(f"\nDetailed forecasts saved to: {OUTPUT_PATH.relative_to(ROOT)}")
    print(
        "Each forecast uses only observations before its 05:00 issue time. "
        "The data and results are simulated/modelled, not field measurements."
    )


if __name__ == "__main__":
    main()
