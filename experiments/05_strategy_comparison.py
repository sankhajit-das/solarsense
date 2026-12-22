"""Compare photovoltaic maintenance strategies for Bhadla 2024."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from rich.console import Console
from rich.table import Table

from solarsense.economics.model import (
    EconomicConfig,
    calculate_panel_area,
    cost_per_cleaning,
    evaluate_economics,
    water_per_cleaning,
)
from solarsense.economics.strategies import (
    DEFAULT_STRATEGIES,
    build_cleaning_schedule,
)
from solarsense.simulation.plant import SolarPlant
from solarsense.simulation.soiling import (
    SoilingConfig,
    simulate_soiling,
)

DATA_DIR = Path("data/processed")
FIGURE_DIR = Path("reports/figures")

console = Console()


def plot_comparison(comparison, histories):
    """Visualize maintenance cost, water and generation trade-offs."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(18, 15),
        constrained_layout=True,
    )

    names = comparison["strategy"]

    benefits = comparison["benefit_inr"] / 100000

    colors = ["#059669" if benefit >= 0 else "#DC2626" for benefit in benefits]

    axes[0, 0].barh(names, benefits, color=colors)
    axes[0, 0].axvline(0, color="black", linewidth=0.8)
    axes[0, 0].set_title("Incremental Net Revenue vs No Cleaning")
    axes[0, 0].set_xlabel("INR lakh")

    axes[0, 1].barh(
        names,
        comparison["water_m3"],
        color="#0284C7",
    )

    axes[0, 1].set_title("Annual Cleaning Water Consumption")
    axes[0, 1].set_xlabel("Water (m³)")

    axes[1, 0].barh(
        names,
        comparison["cleaning_events"],
        color="#7C3AED",
    )

    axes[1, 0].set_title("Manual Cleaning Operations")
    axes[1, 0].set_xlabel("Number of cleaning events")

    axes[1, 1].barh(
        names,
        comparison["energy_loss_pct"],
        color="#EA580C",
    )

    axes[1, 1].set_title("Residual Soiling Energy Loss")
    axes[1, 1].set_xlabel("Energy loss (%)")

    for name, history in histories.items():
        daily = history.resample("D").agg(
            {
                "soiling_loss": "mean",
                "dirty_energy_kwh": "sum",
            }
        )

        axes[2, 0].plot(
            daily.index,
            daily["soiling_loss"] * 100,
            linewidth=1.0,
            label=name,
        )

    axes[2, 0].set_title("Simulated Soiling Over Time")
    axes[2, 0].set_ylabel("Optical loss (%)")
    axes[2, 0].legend(fontsize=8)

    for _, row in comparison.iterrows():
        axes[2, 1].scatter(
            row["water_m3"],
            row["benefit_inr"] / 100000,
            s=100,
        )

        axes[2, 1].annotate(
            row["strategy"],
            (
                row["water_m3"],
                row["benefit_inr"] / 100000,
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )

    axes[2, 1].axhline(0, color="black", linewidth=0.8)
    axes[2, 1].set_title("Water–Revenue Trade-off")
    axes[2, 1].set_xlabel("Annual cleaning water (m³)")
    axes[2, 1].set_ylabel("Incremental net revenue (INR lakh)")

    fig.suptitle(
        "SolarSense | Maintenance Strategy Benchmark | Bhadla 2024\n"
        "Simulated 10 MWp Installation",
        fontsize=18,
        fontweight="bold",
    )

    output = FIGURE_DIR / "bhadla_strategy_comparison.png"

    fig.savefig(output, dpi=160, bbox_inches="tight")

    plt.close(fig)

    console.print(f"\nFigure saved: {output}")


def main():
    plant = SolarPlant()
    economics = EconomicConfig()
    soiling = SoilingConfig()

    clean_path = DATA_DIR / "bhadla_clean_pv_2022_2024.parquet"
    environment_path = DATA_DIR / "bhadla_soiling_2024.parquet"

    clean = pd.read_parquet(clean_path).loc["2024"].copy()
    environment = pd.read_parquet(environment_path)

    clean.index = clean.index.as_unit("ms")
    environment.index = environment.index.as_unit("ms")

    if not clean.index.equals(environment.index):
        raise ValueError("PV and environmental timestamps differ.")

    air = environment[["pm25_ug_m3", "pm10_ug_m3"]]

    rain = environment["rainfall_mm"]

    console.print("\n[bold green]SOLARSENSE — MAINTENANCE BENCHMARK[/bold green]")

    console.print("\nLocation: Bhadla")
    console.print("Simulation year: 2024")
    console.print(f"Plant capacity: {plant.capacity_dc_mw} MWp")

    console.print(
        f"Estimated panel area: {calculate_panel_area(plant, economics):,.2f} m²"
    )

    console.print(f"Water per cleaning: {water_per_cleaning(plant, economics):,.2f} L")

    console.print(f"Cost per cleaning: ₹{cost_per_cleaning(plant, economics):,.2f}")

    console.print(f"Electricity tariff: ₹{economics.tariff_inr_kwh}/kWh\n")

    output_dir = DATA_DIR / "strategies"
    output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    histories = {}

    for strategy in DEFAULT_STRATEGIES:
        console.print(f"Simulating: {strategy.name}")

        schedule = build_cleaning_schedule(
            environment,
            strategy,
            soiling,
            economics,
        )

        result = simulate_soiling(
            clean_pv=clean,
            air_quality=air,
            rainfall_mm=rain,
            plant=plant,
            config=soiling,
            cleaning_schedule=schedule,
        )

        metrics = evaluate_economics(
            result,
            plant,
            economics,
        )

        records.append(
            {
                "strategy": strategy.name,
                **metrics,
            }
        )

        histories[strategy.name] = result

        filename = strategy.name.lower().replace(" ", "_").replace("%", "pct")

        result.to_parquet(
            output_dir / f"{filename}.parquet",
            compression="zstd",
        )

    comparison = pd.DataFrame(records)

    baseline = comparison.loc[comparison["strategy"] == "No cleaning"].iloc[0]

    comparison["recovered_kwh"] = (
        comparison["generated_kwh"] - baseline["generated_kwh"]
    )

    comparison["benefit_inr"] = (
        comparison["net_revenue_inr"] - baseline["net_revenue_inr"]
    )

    comparison["recovered_mwh"] = comparison["recovered_kwh"] / 1000

    comparison = comparison.sort_values(
        "net_revenue_inr",
        ascending=False,
    ).reset_index(drop=True)

    table = Table(title="Annual Maintenance Strategy Comparison")

    table.add_column("Strategy", style="cyan")
    table.add_column("Cleans", justify="right")
    table.add_column("Water m³", justify="right")
    table.add_column("GWh", justify="right")
    table.add_column("Loss %", justify="right")
    table.add_column("Cost ₹L", justify="right")
    table.add_column("Benefit ₹L", justify="right")

    for _, row in comparison.iterrows():
        benefit = row["benefit_inr"]

        color = "green" if benefit >= 0 else "red"

        table.add_row(
            row["strategy"],
            str(int(row["cleaning_events"])),
            f"{row['water_m3']:,.1f}",
            f"{row['generated_gwh']:.3f}",
            f"{row['energy_loss_pct']:.2f}",
            f"{row['cleaning_cost_inr'] / 100000:.2f}",
            f"[{color}]{benefit / 100000:.2f}[/{color}]",
        )

    console.print()
    console.print(table)

    best = comparison.iloc[0]

    summary = Table(title="Best Tested Strategy")

    summary.add_column("Metric", style="cyan")
    summary.add_column("Value", justify="right")

    summary.add_row("Strategy", best["strategy"])

    summary.add_row(
        "Cleaning operations",
        str(int(best["cleaning_events"])),
    )

    summary.add_row(
        "Water consumption",
        f"{best['water_m3']:,.2f} m³",
    )

    summary.add_row(
        "Recovered electricity",
        f"{best['recovered_mwh']:,.2f} MWh",
    )

    summary.add_row(
        "Cleaning expenditure",
        f"₹{best['cleaning_cost_inr']:,.2f}",
    )

    summary.add_row(
        "Gross electricity revenue",
        f"₹{best['gross_revenue_inr']:,.2f}",
    )

    summary.add_row(
        "Net operating revenue",
        f"₹{best['net_revenue_inr']:,.2f}",
    )

    summary.add_row(
        "Benefit vs no cleaning",
        f"₹{best['benefit_inr']:,.2f}",
    )

    weekly = comparison.loc[comparison["strategy"] == "Weekly"].iloc[0]

    summary.add_row(
        "Revenue difference vs weekly",
        f"₹{best['net_revenue_inr'] - weekly['net_revenue_inr']:,.2f}",
    )

    summary.add_row(
        "Water saved vs weekly",
        f"{weekly['water_m3'] - best['water_m3']:,.2f} m³",
    )

    console.print()
    console.print(summary)

    comparison.to_csv(
        DATA_DIR / "bhadla_strategy_comparison.csv",
        index=False,
    )

    plot_comparison(comparison, histories)

    console.print("\n[bold green]Strategy benchmarking completed.[/bold green]")


if __name__ == "__main__":
    main()
