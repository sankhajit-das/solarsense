"""Exploratory weather analysis for Bhadla during 2024."""

from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from solarsense.config.locations import get_location
from solarsense.energy import calculate_clean_generation
from solarsense.ingestion.weather import fetch_hourly_weather
from solarsense.processing.aggregation import calculate_daily_metrics

DATA_DIR = Path("data/raw")
FIGURE_DIR = Path("reports/figures")

DATA_FILE = DATA_DIR / "bhadla_2024_eda.csv"

START_DATE = date(2024, 1, 1)
END_DATE = date(2025, 1, 1)

CAPACITY_MW = 10.0
PERFORMANCE_RATIO = 0.80

BHADLA = get_location("bhadla")


def load_weather_data() -> pd.DataFrame:
    """Load cached weather observations or fetch them from Open-Meteo."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if DATA_FILE.exists():
        print("Loading cached weather dataset...")

        df = pd.read_csv(
            DATA_FILE,
            index_col="timestamp",
            parse_dates=["timestamp"],
        )

    else:
        print("Downloading historical weather data...")

        df = fetch_hourly_weather(
            location=BHADLA,
            start_date=START_DATE,
            end_date=END_DATE,
        )

        df.to_csv(DATA_FILE)

        print(f"Dataset saved to: {DATA_FILE}")

    if df.index.tz is None:
        df.index = df.index.tz_localize(BHADLA.timezone)
    else:
        df.index = df.index.tz_convert(BHADLA.timezone)

    return df.sort_index()


def inspect_dataset(df: pd.DataFrame) -> None:
    """Print structural and statistical information about the dataset."""

    print("\n" + "=" * 70)
    print("DATASET OVERVIEW")
    print("=" * 70)

    print(f"Total observations : {len(df):,}")
    print(f"Total variables    : {df.shape[1]}")
    print(f"First timestamp    : {df.index.min()}")
    print(f"Last timestamp     : {df.index.max()}")

    memory_mb = df.memory_usage(deep=True).sum() / (1024**2)

    print(f"Memory consumption : {memory_mb:.3f} MiB")

    print("\nCOLUMN DATA TYPES")
    print("-" * 70)
    print(df.dtypes.to_string())

    print("\nMISSING VALUES")
    print("-" * 70)
    print(df.isna().sum().to_string())

    print("\nDUPLICATE TIMESTAMPS")
    print("-" * 70)
    print(df.index.duplicated().sum())

    print("\nSTATISTICAL SUMMARY")
    print("-" * 70)
    print(df.describe().T.round(2).to_string())


def estimate_daily_generation(daily: pd.DataFrame) -> pd.DataFrame:
    """Estimate preliminary daily generation using horizontal irradiation."""

    daily = daily.copy()

    if daily["ghi_kwh_m2"].isna().any():
        raise ValueError(
            "Incomplete irradiation data. Cannot estimate all daily generation."
        )

    daily["estimated_clean_kwh"] = daily["ghi_kwh_m2"].apply(
        lambda irradiation: calculate_clean_generation(
            capacity_mw=CAPACITY_MW,
            peak_sun_hours=irradiation,
            performance_ratio=PERFORMANCE_RATIO,
        )
    )

    return daily


def print_annual_summary(daily: pd.DataFrame) -> None:
    """Print annual solar resource and generation statistics."""

    irradiation = daily["ghi_kwh_m2"].to_numpy()

    annual_irradiation = np.sum(irradiation)
    average_daily_irradiation = np.mean(irradiation)
    irradiation_std = np.std(irradiation)

    annual_energy_kwh = daily["estimated_clean_kwh"].sum()
    annual_energy_gwh = annual_energy_kwh / 1_000_000

    annual_rainfall = daily["precipitation_mm"].sum(min_count=len(daily))

    capacity_factor = annual_energy_kwh / (CAPACITY_MW * 1000 * 24 * len(daily))

    best_day = daily["ghi_kwh_m2"].idxmax()
    worst_day = daily["ghi_kwh_m2"].idxmin()

    print("\n" + "=" * 70)
    print("SOLARSENSE - BHADLA ANNUAL ANALYSIS 2024")
    print("=" * 70)

    print(f"Days analyzed            : {len(daily)}")
    print(f"Annual GHI               : {annual_irradiation:,.2f} kWh/m²")
    print(f"Average daily GHI        : {average_daily_irradiation:.2f} kWh/m²")
    print(f"Daily irradiation std    : {irradiation_std:.2f} kWh/m²")
    print(f"Annual precipitation     : {annual_rainfall:,.2f} mm")

    print(f"Maximum temperature      : {daily['max_temperature_c'].max():.2f} °C")

    print(f"Best solar day           : {best_day.date()}")
    print(f"Worst solar day          : {worst_day.date()}")

    print("\nPRELIMINARY GENERATION ESTIMATE")
    print("-" * 70)

    print(f"Installed capacity       : {CAPACITY_MW:.2f} MW")
    print(f"Clean performance ratio  : {PERFORMANCE_RATIO:.2%}")
    print(f"Estimated annual energy  : {annual_energy_gwh:.3f} GWh")
    print(f"Estimated capacity factor: {capacity_factor:.2%}")

    print("\nFirst five daily observations:")
    print(daily.head().round(2).to_string())

    print("=" * 70)


def generate_visualizations(
    df: pd.DataFrame,
    daily: pd.DataFrame,
) -> None:
    """Generate exploratory solar and weather visualizations."""

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")

    radiation = df.loc[
        (df.index > "2024-01-01 00:00") & (df.index <= "2025-01-01 00:00"),
        ["ghi_wm2", "dni_wm2", "dhi_wm2"],
    ].copy()

    # Shift hourly interval-ending timestamps to interval midpoints.
    radiation.index = radiation.index - pd.Timedelta(minutes=30)

    hourly_profile = radiation.groupby(radiation.index.hour).mean()

    monthly_generation = daily["estimated_clean_kwh"].resample("MS").sum() / 1_000_000

    monthly_rainfall = daily["precipitation_mm"].resample("MS").sum(min_count=1)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    fig.suptitle(
        "SolarSense | Bhadla Solar Resource Analysis - 2024",
        fontsize=18,
        fontweight="bold",
    )

    # 1. Average hourly irradiance profile
    ax = axes[0, 0]

    for column, label, color in [
        ("ghi_wm2", "GHI", "#F59E0B"),
        ("dni_wm2", "DNI", "#DC2626"),
        ("dhi_wm2", "DHI", "#2563EB"),
    ]:
        ax.plot(
            hourly_profile.index + 0.5,
            hourly_profile[column],
            label=label,
            color=color,
            linewidth=2.2,
        )

    ax.set_title("Average Hourly Irradiance")
    ax.set_xlabel("Local Time (IST)")
    ax.set_ylabel("Irradiance (W/m²)")
    ax.set_xticks(range(0, 25, 3))
    ax.legend()

    # 2. Daily irradiation
    ax = axes[0, 1]

    ax.plot(
        daily.index,
        daily["ghi_kwh_m2"],
        color="#F59E0B",
        alpha=0.45,
        linewidth=1,
        label="Daily GHI",
    )

    rolling_average = (
        daily["ghi_kwh_m2"]
        .rolling(
            window=14,
            min_periods=14,
        )
        .mean()
    )

    ax.plot(
        daily.index,
        rolling_average,
        color="#DC2626",
        linewidth=2,
        label="14-day moving average",
    )

    ax.set_title("Daily Solar Irradiation")
    ax.set_ylabel("Irradiation (kWh/m²/day)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()

    # 3. Monthly generation
    ax = axes[1, 0]

    ax.bar(
        monthly_generation.index.strftime("%b"),
        monthly_generation.values,
        color="#059669",
    )

    ax.set_title("Estimated Monthly Clean Generation")
    ax.set_ylabel("Energy (GWh)")
    ax.set_xlabel("Month")

    # 4. Monthly precipitation
    ax = axes[1, 1]

    ax.bar(
        monthly_rainfall.index.strftime("%b"),
        monthly_rainfall.values,
        color="#2563EB",
    )

    ax.set_title("Monthly Precipitation")
    ax.set_ylabel("Precipitation (mm)")
    ax.set_xlabel("Month")

    fig.tight_layout(rect=(0, 0, 1, 0.95))

    output_path = FIGURE_DIR / "bhadla_2024_analysis.png"

    fig.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.close(fig)

    print(f"\nVisualization saved to: {output_path}")


def main() -> None:
    """Run the Bhadla 2024 exploratory weather analysis."""
    df = load_weather_data()

    year_2024 = df.loc["2024"]

    inspect_dataset(year_2024)

    daily = calculate_daily_metrics(
        df=df,
        start_date=date(2024, 1, 1),
        end_date=date(2024, 12, 31),
    )

    print("\n" + "=" * 70)
    print("DAILY AGGREGATION VALIDATION")
    print("=" * 70)

    print(f"Total days          : {len(daily):,}")
    print(f"First date          : {daily.index.min().date()}")
    print(f"Last date           : {daily.index.max().date()}")
    print(f"Timezone            : {daily.index.tz}")
    print(f"Missing GHI days    : {daily['ghi_kwh_m2'].isna().sum()}")
    print(f"Missing rain days   : {daily['precipitation_mm'].isna().sum()}")
    print(f"Duplicate dates     : {daily.index.duplicated().sum()}")

    daily = estimate_daily_generation(daily)

    print_annual_summary(daily)

    generate_visualizations(df, daily)


if __name__ == "__main__":
    main()
