"""Historical photovoltaic soiling simulation for Bhadla 2024."""

from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from rich.console import Console
from rich.table import Table

from solarsense.config.locations import get_location
from solarsense.ingestion.air_quality import load_air_quality
from solarsense.ingestion.pipeline import load_weather
from solarsense.simulation.plant import SolarPlant
from solarsense.simulation.soiling import (
    SoilingConfig,
    simulate_soiling,
)

console = Console()

START_DATE = date(2024, 1, 1)
END_DATE = date(2024, 12, 31)

TARIFF = 3.0

DATA_DIR = Path("data/processed")
FIGURE_DIR = Path("reports/figures")


def plot_results(result: pd.DataFrame) -> None:
    """Visualize simulated soiling and photovoltaic losses."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    daily = result.resample("D").agg(
        {
            "pm25_ug_m3": "mean",
            "pm10_ug_m3": "mean",
            "rainfall_mm": "sum",
            "dust_g_m2": "last",
            "soiling_loss": "mean",
            "clean_energy_kwh": "sum",
            "dirty_energy_kwh": "sum",
            "energy_loss_kwh": "sum",
        }
    )

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(17, 13),
        constrained_layout=True,
    )

    axes[0, 0].plot(
        daily.index,
        daily["pm10_ug_m3"],
        label="PM10",
        color="#DC2626",
        linewidth=1.2,
    )

    axes[0, 0].plot(
        daily.index,
        daily["pm25_ug_m3"],
        label="PM2.5",
        color="#2563EB",
        linewidth=1.2,
    )

    axes[0, 0].set_title("Atmospheric Particulate Concentrations")
    axes[0, 0].set_ylabel("Concentration (µg/m³)")
    axes[0, 0].legend()

    axes[0, 1].bar(
        daily.index,
        daily["rainfall_mm"],
        color="#0284C7",
        width=1.5,
    )

    axes[0, 1].set_title("Daily Rainfall")
    axes[0, 1].set_ylabel("Rainfall (mm)")

    axes[1, 0].plot(
        daily.index,
        daily["dust_g_m2"],
        color="#92400E",
        linewidth=1.6,
    )

    axes[1, 0].set_title("Simulated Accumulated Panel Dust")
    axes[1, 0].set_ylabel("Dust loading (g/m²)")

    axes[1, 1].plot(
        daily.index,
        daily["soiling_loss"] * 100,
        color="#DC2626",
        linewidth=1.6,
    )

    axes[1, 1].set_title("Simulated Optical Soiling Loss")
    axes[1, 1].set_ylabel("Loss (%)")

    axes[2, 0].plot(
        daily.index,
        daily["clean_energy_kwh"] / 1000,
        label="Clean",
        color="#16A34A",
        linewidth=1.2,
    )

    axes[2, 0].plot(
        daily.index,
        daily["dirty_energy_kwh"] / 1000,
        label="Soiled",
        color="#EA580C",
        linewidth=1.2,
    )

    axes[2, 0].set_title("Clean vs Soiled Electricity Generation")
    axes[2, 0].set_ylabel("Daily energy (MWh)")
    axes[2, 0].legend()

    cumulative_revenue_loss = daily["energy_loss_kwh"].cumsum() * TARIFF

    axes[2, 1].plot(
        daily.index,
        cumulative_revenue_loss / 100000,
        color="#7C3AED",
        linewidth=2.0,
    )

    axes[2, 1].set_title("Cumulative Simulated Revenue Loss")
    axes[2, 1].set_ylabel("Revenue loss (INR lakh)")

    fig.suptitle(
        "SolarSense | Bhadla 2024 | Simulated Soiling Without Manual Cleaning",
        fontsize=17,
        fontweight="bold",
    )

    output = FIGURE_DIR / "bhadla_soiling_simulation.png"

    fig.savefig(output, dpi=160, bbox_inches="tight")

    plt.close(fig)

    console.print(f"\nFigure saved: {output}")


def main() -> None:
    location = get_location("bhadla")

    plant = SolarPlant()

    config = SoilingConfig()

    console.print("\n[bold green]SOLARSENSE — SOILING SIMULATION[/bold green]\n")

    # Load previously generated PV digital twin output.
    pv_path = DATA_DIR / "bhadla_clean_pv_2022_2024.parquet"

    if not pv_path.exists():
        raise FileNotFoundError("Run experiments/03_pv_digital_twin.py first.")

    clean_pv = pd.read_parquet(pv_path).loc["2024"].copy()

    clean_pv.index = clean_pv.index.as_unit("ms")

    # Reuse the existing three-year weather cache.
    weather = load_weather(
        location,
        date(2022, 1, 1),
        date(2024, 12, 31),
    )

    boundary = load_weather(
        location,
        date(2025, 1, 1),
        date(2025, 1, 1),
    )

    weather = pd.concat([weather, boundary.iloc[:1]])

    # Precipitation represents an interval ending at its timestamp.
    rainfall = weather["precip_mm"].copy()

    rainfall.index = rainfall.index - pd.Timedelta(hours=1)

    rainfall = rainfall.reindex(clean_pv.index)

    if rainfall.isna().any():
        raise ValueError("Incomplete aligned rainfall observations.")

    # Load modelled atmospheric particulate concentrations.
    air_quality = load_air_quality(
        location,
        START_DATE,
        END_DATE,
    )

    if len(clean_pv) != 8784:
        raise ValueError("Expected 8,784 PV intervals for 2024.")

    console.print("\nSimulating hourly particulate deposition...")

    result = simulate_soiling(
        clean_pv=clean_pv,
        air_quality=air_quality,
        rainfall_mm=rainfall,
        plant=plant,
        config=config,
    )

    clean_energy = float(result["clean_energy_kwh"].sum())

    dirty_energy = float(result["dirty_energy_kwh"].sum())

    lost_energy = float(result["energy_loss_kwh"].sum())

    revenue_loss = lost_energy * TARIFF

    weighted_loss = lost_energy / clean_energy

    table = Table(title="Bhadla 2024 — Simulated Soiling Performance")

    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Simulation mode", "Uncalibrated physical model")
    table.add_row("Manual cleaning", "None")
    table.add_row("Hourly intervals", f"{len(result):,}")

    table.add_row(
        "Mean PM2.5",
        f"{result['pm25_ug_m3'].mean():.2f} µg/m³",
    )

    table.add_row(
        "Mean PM10",
        f"{result['pm10_ug_m3'].mean():.2f} µg/m³",
    )

    table.add_row(
        "Total rainfall",
        f"{result['rainfall_mm'].sum():.2f} mm",
    )

    table.add_row(
        "Rain cleaning hours",
        f"{result['rain_cleaning'].sum():,}",
    )

    table.add_row(
        "Maximum deposited dust",
        f"{result['dust_g_m2'].max():.3f} g/m²",
    )

    table.add_row(
        "Maximum optical loss",
        f"{result['soiling_loss'].max():.2%}",
    )

    table.add_row(
        "Average optical loss",
        f"{result['soiling_loss'].mean():.2%}",
    )

    table.add_row(
        "Clean generation",
        f"{clean_energy / 1e6:.3f} GWh",
    )

    table.add_row(
        "Soiled generation",
        f"{dirty_energy / 1e6:.3f} GWh",
    )

    table.add_row(
        "Energy lost",
        f"{lost_energy / 1000:,.2f} MWh",
    )

    table.add_row(
        "Energy-weighted loss",
        f"{weighted_loss:.2%}",
    )

    table.add_row(
        "Assumed electricity tariff",
        f"₹{TARIFF:.2f}/kWh",
    )

    table.add_row(
        "Simulated revenue loss",
        f"₹{revenue_loss:,.2f}",
    )

    console.print()
    console.print(table)

    output = DATA_DIR / "bhadla_soiling_2024.parquet"

    result.to_parquet(output, compression="zstd")

    plot_results(result)

    console.print(f"Dataset saved: {output}")

    console.print("\n[bold green]Soiling simulation completed.[/bold green]")


if __name__ == "__main__":
    main()
