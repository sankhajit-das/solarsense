"""SolarSense command-line interface."""

from datetime import date
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from solarsense.config.locations import (
    get_location,
    load_location_registry,
)
from solarsense.energy import (
    calculate_clean_generation,
    calculate_energy_loss,
    calculate_revenue_loss,
)
from solarsense.ingestion.pipeline import load_weather

app = typer.Typer(
    help="SolarSense — Intelligent photovoltaic maintenance platform.",
    no_args_is_help=False,
)

console = Console()


def run_demo() -> None:
    """Run a simplified energy loss demonstration."""
    clean_energy = calculate_clean_generation(
        capacity_mw=10.0,
        peak_sun_hours=5.5,
        performance_ratio=0.8,
    )

    energy_loss = calculate_energy_loss(clean_energy, 0.08)

    revenue_loss = calculate_revenue_loss(energy_loss, 3.0)

    table = Table(title="SolarSense — Illustrative Energy Loss")

    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Plant capacity", "10 MW")
    table.add_row("Clean generation", f"{clean_energy:,.2f} kWh")
    table.add_row(
        "Generation after soiling",
        f"{clean_energy - energy_loss:,.2f} kWh",
    )
    table.add_row("Daily energy loss", f"{energy_loss:,.2f} kWh")
    table.add_row("Daily revenue loss", f"₹{revenue_loss:,.2f}")
    table.add_row("30-day revenue loss", f"₹{revenue_loss * 30:,.2f}")
    table.add_row("365-day revenue loss", f"₹{revenue_loss * 365:,.2f}")

    console.print(table)


@app.callback(invoke_without_command=True)
def root(ctx: typer.Context) -> None:
    """Run SolarSense."""
    if ctx.invoked_subcommand is None:
        run_demo()


@app.command()
def demo() -> None:
    """Run the illustrative energy calculation."""
    run_demo()


@app.command()
def locations() -> None:
    """List configured study locations."""
    registry = load_location_registry()

    table = Table(title="SolarSense Study Locations")

    table.add_column("Key", style="cyan")
    table.add_column("Location", style="green")
    table.add_column("State")
    table.add_column("Latitude", justify="right")
    table.add_column("Longitude", justify="right")

    for key, location in registry.items():
        table.add_row(
            key,
            location.name,
            location.state,
            f"{location.latitude:.2f}",
            f"{location.longitude:.2f}",
        )

    console.print(table)


@app.command()
def weather(
    location: Annotated[str, typer.Option("--location", "-l")],
    start: Annotated[str, typer.Option("--start")],
    end: Annotated[str, typer.Option("--end")],
    refresh: Annotated[bool, typer.Option("--refresh")] = False,
) -> None:
    """Download and validate hourly historical weather."""
    try:
        site = get_location(location)

        start_date = date.fromisoformat(start)
        end_date = date.fromisoformat(end)

    except (ValueError, KeyError) as error:
        raise typer.BadParameter(str(error)) from error

    console.print(
        f"\n[bold green]SolarSense Weather Pipeline[/bold green]\n"
        f"Location: {site.name}\n"
        f"Period: {start_date} to {end_date}\n"
    )

    try:
        df = load_weather(
            location=site,
            start_date=start_date,
            end_date=end_date,
            refresh=refresh,
        )

    except (ValueError, RuntimeError, OSError) as error:
        console.print(f"[bold red]Weather ingestion failed:[/bold red] {error}")
        raise typer.Exit(code=1) from error

    table = Table(title="Weather Dataset Summary")

    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Location", site.name)
    table.add_row("Observations", f"{len(df):,}")
    table.add_row("Environmental variables", str(len(df.columns)))
    table.add_row("Timezone", str(df.index.tz))
    table.add_row("First timestamp", str(df.index.min()))
    table.add_row("Last timestamp", str(df.index.max()))

    table.add_row(
        "Memory consumption",
        f"{df.memory_usage(deep=True).sum() / 1024**2:.3f} MiB",
    )

    table.add_row("Missing measurements", str(df.isna().sum().sum()))
    table.add_row("Duplicate timestamps", str(df.index.duplicated().sum()))
    table.add_row("Validation", "[bold green]PASSED[/bold green]")

    console.print(table)


def main() -> None:
    """CLI entry point."""
    app()


if __name__ == "__main__":
    main()
