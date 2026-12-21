"""Simulate a hypothetical 10 MWp photovoltaic plant at Bhadla."""

from datetime import date, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from rich.console import Console
from rich.table import Table

from solarsense.config.locations import get_location
from solarsense.ingestion.pipeline import load_weather
from solarsense.simulation.plant import SolarPlant
from solarsense.simulation.pv import simulate_clean_pv, summarize_pv

START_DATE = date(2022, 1, 1)
END_DATE = date(2024, 12, 31)

OUTPUT_DIR = Path("data/processed")
FIGURE_DIR = Path("reports/figures")

console = Console()


def generate_visualizations(simulation: pd.DataFrame) -> None:
    """Generate photovoltaic performance visualizations."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 10),
        constrained_layout=True,
    )

    monthly = simulation["clean_energy_kwh"].resample("MS").sum()

    axes[0, 0].bar(
        monthly.index,
        monthly / 1_000_000,
        width=22,
        color="#0F766E",
    )

    axes[0, 0].set_title("Monthly Clean Electricity Generation")
    axes[0, 0].set_ylabel("Energy (GWh)")

    hourly = simulation.groupby(simulation.index.hour).mean()

    hours = hourly.index.to_numpy() + 0.5

    axes[0, 1].plot(
        hours,
        hourly["dc_net_kw"] / 1000,
        label="DC power",
        linewidth=2.5,
        color="#2563EB",
    )

    axes[0, 1].plot(
        hours,
        hourly["ac_power_kw"] / 1000,
        label="AC power",
        linewidth=2.5,
        color="#F59E0B",
    )

    axes[0, 1].set_title("Average Daily Power Profile")
    axes[0, 1].set_xlabel("Local hour")
    axes[0, 1].set_ylabel("Power (MW)")
    axes[0, 1].legend()

    axes[1, 0].plot(
        hours,
        hourly["ambient_temp_c"],
        label="Ambient temperature",
        linewidth=2.5,
        color="#0891B2",
    )

    axes[1, 0].plot(
        hours,
        hourly["cell_temp_c"],
        label="Cell temperature",
        linewidth=2.5,
        color="#DC2626",
    )

    axes[1, 0].set_title("Module Thermal Behaviour")
    axes[1, 0].set_xlabel("Local hour")
    axes[1, 0].set_ylabel("Temperature (°C)")
    axes[1, 0].legend()

    axes[1, 1].plot(
        hours,
        hourly["ghi_wm2"],
        label="Horizontal irradiance",
        linewidth=2.5,
        color="#64748B",
    )

    axes[1, 1].plot(
        hours,
        hourly["poa_global_wm2"],
        label="Plane-of-array irradiance",
        linewidth=2.5,
        color="#16A34A",
    )

    axes[1, 1].set_title("Horizontal vs Tilted Irradiance")
    axes[1, 1].set_xlabel("Local hour")
    axes[1, 1].set_ylabel("Irradiance (W/m²)")
    axes[1, 1].legend()

    fig.suptitle(
        "SolarSense | Bhadla PV Digital Twin | 2022–2024\n"
        "Hypothetical 10 MWp Plant — Simulated Clean Generation",
        fontsize=17,
        fontweight="bold",
    )

    output = FIGURE_DIR / "bhadla_pv_digital_twin.png"

    fig.savefig(output, dpi=160, bbox_inches="tight")

    plt.close(fig)

    console.print(f"\nFigure saved: {output}")


def main() -> None:
    """Run the three-year photovoltaic simulation."""
    location = get_location("bhadla")
    plant = SolarPlant()

    console.print("\n[bold green]SOLARSENSE — PV DIGITAL TWIN[/bold green]\n")

    console.print(f"Location: {location.name}")
    console.print(f"DC capacity: {plant.capacity_dc_mw:.2f} MWp")
    console.print(f"AC capacity: {plant.capacity_ac_mw:.3f} MW")
    console.print(f"Panel tilt: {plant.surface_tilt:.1f}°")
    console.print(f"Panel azimuth: {plant.surface_azimuth:.1f}°")
    console.print(f"Period: {START_DATE} to {END_DATE}\n")

    # Reuse the existing three-year Parquet cache.
    weather = load_weather(
        location=location,
        start_date=START_DATE,
        end_date=END_DATE,
    )

    # Retrieve the final interval-ending midnight separately.
    boundary_date = END_DATE + timedelta(days=1)

    boundary = load_weather(
        location=location,
        start_date=boundary_date,
        end_date=boundary_date,
    )

    weather = pd.concat([weather, boundary.iloc[:1]])

    console.print("\nRunning photovoltaic simulation...")

    simulation = simulate_clean_pv(
        weather=weather,
        location=location,
        plant=plant,
    )

    expected_hours = ((END_DATE - START_DATE).days + 1) * 24

    if len(simulation) != expected_hours:
        raise ValueError("Unexpected number of simulated intervals.")

    console.print(f"Simulated hourly intervals: {len(simulation):,}")

    table = Table(title="Annual Simulated Photovoltaic Performance")

    table.add_column("Year", style="cyan")
    table.add_column("Energy GWh", justify="right")
    table.add_column("Yield kWh/kWp", justify="right")
    table.add_column("PR", justify="right")
    table.add_column("DC CF", justify="right")
    table.add_column("Peak MW", justify="right")
    table.add_column("Max Cell °C", justify="right")

    annual_results = []

    for year, year_data in simulation.groupby(simulation.index.year):
        metrics = summarize_pv(year_data, plant)

        annual_results.append(
            {
                "year": year,
                **metrics,
            }
        )

        table.add_row(
            str(year),
            f"{metrics['energy_gwh']:.3f}",
            f"{metrics['specific_yield_kwh_kwp']:,.1f}",
            f"{metrics['performance_ratio']:.2%}",
            f"{metrics['dc_capacity_factor']:.2%}",
            f"{metrics['peak_ac_mw']:.3f}",
            f"{metrics['max_cell_temp_c']:.2f}",
        )

    console.print()
    console.print(table)

    overall = summarize_pv(simulation, plant)

    summary_table = Table(title="Three-Year Simulation Summary")

    summary_table.add_column("Metric", style="cyan")
    summary_table.add_column("Value", justify="right")

    summary_table.add_row(
        "Total clean electricity",
        f"{overall['energy_gwh']:.3f} GWh",
    )

    summary_table.add_row(
        "Mean annual electricity",
        f"{overall['energy_gwh'] / 3:.3f} GWh",
    )

    summary_table.add_row(
        "Performance ratio",
        f"{overall['performance_ratio']:.2%}",
    )

    summary_table.add_row(
        "DC capacity factor",
        f"{overall['dc_capacity_factor']:.2%}",
    )

    summary_table.add_row(
        "AC capacity factor",
        f"{overall['ac_capacity_factor']:.2%}",
    )

    summary_table.add_row(
        "Maximum cell temperature",
        f"{overall['max_cell_temp_c']:.2f} °C",
    )

    summary_table.add_row(
        "Peak AC power",
        f"{overall['peak_ac_mw']:.3f} MW",
    )

    summary_table.add_row(
        "Illustrative revenue at ₹3/kWh",
        f"₹{overall['energy_kwh'] * 3:,.0f}",
    )

    console.print()
    console.print(summary_table)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    simulation.to_parquet(
        OUTPUT_DIR / "bhadla_clean_pv_2022_2024.parquet",
        compression="zstd",
    )

    pd.DataFrame(annual_results).to_csv(
        OUTPUT_DIR / "bhadla_annual_pv_summary.csv",
        index=False,
    )

    generate_visualizations(simulation)

    console.print("\n[bold green]Simulation completed successfully.[/bold green]")


if __name__ == "__main__":
    main()
