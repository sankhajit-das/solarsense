"""Backtest the forecast-aware SolarSense maintenance controller."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from rich.console import Console
from rich.table import Table

from solarsense.economics.model import (
    EconomicConfig,
    evaluate_economics,
)
from solarsense.forecasting.analogues import ForecastConfig
from solarsense.optimization.controller import (
    ControllerConfig,
    optimize_cleaning_schedule,
)
from solarsense.simulation.plant import SolarPlant
from solarsense.simulation.soiling import (
    SoilingConfig,
    simulate_soiling,
)

DATA_DIR = Path("data/processed")
FIGURE_DIR = Path("reports/figures")

console = Console()


def plot_results(comparison, decisions, result):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(17, 12),
        constrained_layout=True,
    )

    colors = [
        "#7C3AED" if name == "SolarSense" else "#0F766E"
        for name in comparison["strategy"]
    ]

    axes[0, 0].barh(
        comparison["strategy"],
        comparison["benefit_inr"] / 100000,
        color=colors,
    )

    axes[0, 0].set_title("Annual Net Benefit vs No Cleaning")
    axes[0, 0].set_xlabel("INR lakh")

    axes[0, 1].barh(
        comparison["strategy"],
        comparison["water_m3"],
        color=colors,
    )

    axes[0, 1].set_title("Annual Cleaning Water Consumption")
    axes[0, 1].set_xlabel("Water (m³)")

    daily = result.resample("D").agg(
        {
            "soiling_loss": "mean",
            "manual_cleaning": "max",
        }
    )

    axes[1, 0].plot(
        daily.index,
        daily["soiling_loss"] * 100,
        color="#DC2626",
        linewidth=1.3,
    )

    cleaned = decisions[decisions["clean"]]

    for timestamp in cleaned.index:
        axes[1, 0].axvline(
            timestamp,
            color="#059669",
            alpha=0.4,
            linewidth=1,
        )

    axes[1, 0].set_title("Optical Loss and Cleaning Decisions")
    axes[1, 0].set_ylabel("Soiling loss (%)")

    axes[1, 1].plot(
        decisions.index,
        decisions["remaining_water_m3"],
        color="#0284C7",
        linewidth=2,
        drawstyle="steps-post",
    )

    axes[1, 1].set_title("Remaining Cleaning Water Budget")
    axes[1, 1].set_ylabel("Water (m³)")

    fig.suptitle(
        "SolarSense | Forecast-Aware Maintenance Controller\n"
        "Bhadla 2024 — Historical Simulation",
        fontsize=18,
        fontweight="bold",
    )

    output = FIGURE_DIR / "bhadla_intelligent_optimizer.png"

    fig.savefig(output, dpi=160, bbox_inches="tight")

    plt.close(fig)

    console.print(f"\nFigure saved: {output}")


def main():
    plant = SolarPlant()
    economics = EconomicConfig()
    soiling = SoilingConfig()

    forecast = ForecastConfig(
        horizon_days=14,
        lookback_days=3,
        neighbours=8,
    )

    controller = ControllerConfig(
        water_budget_m3=650.0,
        water_penalty_inr_m3=0.0,
        minimum_expected_profit_inr=0.0,
    )

    environment = pd.read_parquet(DATA_DIR / "bhadla_soiling_2024.parquet")

    clean_pv = (
        pd.read_parquet(DATA_DIR / "bhadla_clean_pv_2022_2024.parquet")
        .loc["2024"]
        .copy()
    )

    environment.index = environment.index.as_unit("ms")
    clean_pv.index = clean_pv.index.as_unit("ms")

    if not environment.index.equals(clean_pv.index):
        raise ValueError("Input timestamps do not match.")

    baselines = pd.read_csv(DATA_DIR / "bhadla_strategy_comparison.csv")

    console.print("\n[bold green]SOLARSENSE — INTELLIGENT MAINTENANCE[/bold green]")

    console.print("\nLocation: Bhadla")
    console.print("Year: 2024")
    console.print("Forecast model: Historical analogue KNN")
    console.print(f"Forecast horizon: {forecast.horizon_days} days")
    console.print(f"Maximum scenarios: {forecast.neighbours}")
    console.print(f"Water budget: {controller.water_budget_m3} m³")

    console.print("\nRunning sequential historical backtest...")

    schedule, decisions = optimize_cleaning_schedule(
        environment,
        plant,
        soiling,
        economics,
        forecast,
        controller,
    )

    result = simulate_soiling(
        clean_pv=clean_pv,
        air_quality=environment[["pm25_ug_m3", "pm10_ug_m3"]],
        rainfall_mm=environment["rainfall_mm"],
        plant=plant,
        config=soiling,
        cleaning_schedule=schedule,
    )

    metrics = evaluate_economics(
        result,
        plant,
        economics,
    )

    baseline = baselines.loc[baselines["strategy"] == "No cleaning"].iloc[0]

    weekly = baselines.loc[baselines["strategy"] == "Weekly"].iloc[0]

    threshold = baselines.loc[baselines["strategy"] == "Threshold 2%"].iloc[0]

    metrics["benefit_inr"] = metrics["net_revenue_inr"] - baseline["net_revenue_inr"]

    metrics["recovered_kwh"] = metrics["generated_kwh"] - baseline["generated_kwh"]

    metrics["recovered_mwh"] = metrics["recovered_kwh"] / 1000

    comparison = pd.concat(
        [
            baselines,
            pd.DataFrame(
                [
                    {
                        "strategy": "SolarSense",
                        **metrics,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    comparison["within_water_budget"] = (
        comparison["water_m3"] <= controller.water_budget_m3 + 1e-9
    )

    comparison = comparison.sort_values(
        "net_revenue_inr",
        ascending=False,
    ).reset_index(drop=True)

    table = Table(title="Maintenance Policy Backtest")

    table.add_column("Strategy", style="cyan")
    table.add_column("Cleans", justify="right")
    table.add_column("Water m³", justify="right")
    table.add_column("GWh", justify="right")
    table.add_column("Loss %", justify="right")
    table.add_column("Benefit ₹L", justify="right")
    table.add_column("Budget", justify="center")

    for _, row in comparison.iterrows():
        name = row["strategy"]

        if name == "SolarSense":
            name = "[bold magenta]SolarSense[/bold magenta]"

        feasible = (
            "[green]Yes[/green]" if row["within_water_budget"] else "[red]No[/red]"
        )

        table.add_row(
            name,
            str(int(row["cleaning_events"])),
            f"{row['water_m3']:,.1f}",
            f"{row['generated_gwh']:.3f}",
            f"{row['energy_loss_pct']:.2f}",
            f"{row['benefit_inr'] / 1e5:.2f}",
            feasible,
        )

    console.print()
    console.print(table)

    summary = Table(title="SolarSense Controller Performance")

    summary.add_column("Metric", style="cyan")
    summary.add_column("Value", justify="right")

    summary.add_row(
        "Cleaning events",
        str(metrics["cleaning_events"]),
    )

    summary.add_row(
        "Electricity generated",
        f"{metrics['generated_gwh']:.3f} GWh",
    )

    summary.add_row(
        "Electricity recovered",
        f"{metrics['recovered_mwh']:,.2f} MWh",
    )

    summary.add_row(
        "Remaining energy loss",
        f"{metrics['energy_loss_pct']:.2f}%",
    )

    summary.add_row(
        "Water consumption",
        f"{metrics['water_m3']:,.2f} m³",
    )

    summary.add_row(
        "Water budget remaining",
        f"{controller.water_budget_m3 - metrics['water_m3']:,.2f} m³",
    )

    summary.add_row(
        "Cleaning expenditure",
        f"₹{metrics['cleaning_cost_inr']:,.2f}",
    )

    summary.add_row(
        "Net operating revenue",
        f"₹{metrics['net_revenue_inr']:,.2f}",
    )

    summary.add_row(
        "Benefit vs no cleaning",
        f"₹{metrics['benefit_inr']:,.2f}",
    )

    summary.add_row(
        "Difference vs weekly",
        f"₹{metrics['net_revenue_inr'] - weekly['net_revenue_inr']:,.2f}",
    )

    summary.add_row(
        "Difference vs threshold 2%",
        f"₹{metrics['net_revenue_inr'] - threshold['net_revenue_inr']:,.2f}",
    )

    water_saved = weekly["water_m3"] - metrics["water_m3"]

    summary.add_row(
        "Water saved vs weekly",
        f"{water_saved:,.2f} m³",
    )

    console.print()
    console.print(summary)

    console.print("\n[bold]Decision statistics[/bold]")

    console.print(decisions["reason"].value_counts().to_string())

    # Ex-post forecast evaluation, separate from decision generation.
    errors = []

    for timestamp, decision in decisions.iterrows():
        predicted = decision["forecast_generation_kwh"]

        if pd.isna(predicted):
            continue

        future = environment.loc[
            (environment.index >= timestamp)
            & (environment.index < timestamp + pd.Timedelta(hours=24))
        ]

        if len(future) != 24:
            continue

        actual = future["clean_energy_kwh"].sum()

        errors.append(abs(actual - predicted))

    if errors:
        mean_error = sum(errors) / len(errors)

        console.print(f"\nNext-24-hour generation forecast MAE: {mean_error:,.2f} kWh")

        console.print(f"Evaluated forecasts: {len(errors)}")

    decisions.to_csv(DATA_DIR / "bhadla_optimizer_decisions.csv")

    result.to_parquet(
        DATA_DIR / "bhadla_optimized_2024.parquet",
        compression="zstd",
    )

    comparison.to_csv(
        DATA_DIR / "bhadla_optimizer_comparison.csv",
        index=False,
    )

    plot_results(comparison, decisions, result)

    console.print("\n[bold green]Optimizer backtest completed.[/bold green]")


if __name__ == "__main__":
    main()
