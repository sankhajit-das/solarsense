"""Economic and water accounting for photovoltaic maintenance."""

from dataclasses import dataclass
from math import isfinite

import pandas as pd

from solarsense.simulation.plant import SolarPlant


@dataclass(frozen=True)
class EconomicConfig:
    """Configurable maintenance economics."""

    tariff_inr_kwh: float = 3.0
    module_efficiency: float = 0.21

    water_litres_m2: float = 0.5
    water_cost_inr_litre: float = 0.20

    cleaning_fixed_cost_inr: float = 15000.0

    min_cleaning_interval_days: int = 3
    cleaning_hour: int = 5

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if not 0 < self.module_efficiency <= 1:
            raise ValueError("Invalid module efficiency.")

        if self.tariff_inr_kwh < 0:
            raise ValueError("Tariff cannot be negative.")

        if self.water_litres_m2 < 0:
            raise ValueError("Water consumption cannot be negative.")

        if self.water_cost_inr_litre < 0:
            raise ValueError("Water cost cannot be negative.")

        if self.cleaning_fixed_cost_inr < 0:
            raise ValueError("Cleaning cost cannot be negative.")

        if (
            not isinstance(self.min_cleaning_interval_days, int)
            or self.min_cleaning_interval_days < 1
        ):
            raise ValueError("Invalid cleaning interval.")

        if not isinstance(self.cleaning_hour, int) or not 0 <= self.cleaning_hour <= 23:
            raise ValueError("Invalid cleaning hour.")


def calculate_panel_area(
    plant: SolarPlant,
    economics: EconomicConfig,
) -> float:
    """Estimate total active module area from DC rating."""
    return plant.capacity_dc_w / (1000 * economics.module_efficiency)


def water_per_cleaning(
    plant: SolarPlant,
    economics: EconomicConfig,
) -> float:
    """Water required for one full-plant cleaning in litres."""
    return calculate_panel_area(plant, economics) * economics.water_litres_m2


def cost_per_cleaning(
    plant: SolarPlant,
    economics: EconomicConfig,
) -> float:
    """Direct cost of one full-plant cleaning."""
    return (
        economics.cleaning_fixed_cost_inr
        + water_per_cleaning(plant, economics) * economics.water_cost_inr_litre
    )


def evaluate_economics(
    result: pd.DataFrame,
    plant: SolarPlant,
    economics: EconomicConfig,
) -> dict[str, float]:
    """Calculate energy, revenue, maintenance and water metrics."""
    if result.empty:
        raise ValueError("Simulation results cannot be empty.")

    clean_energy = float(result["clean_energy_kwh"].sum())
    actual_energy = float(result["dirty_energy_kwh"].sum())

    cleaning_count = int(result["manual_cleaning"].sum())

    revenue = actual_energy * economics.tariff_inr_kwh

    cleaning_cost = cleaning_count * cost_per_cleaning(plant, economics)

    water_litres = cleaning_count * water_per_cleaning(plant, economics)

    lost_energy = max(clean_energy - actual_energy, 0.0)

    return {
        "clean_energy_kwh": clean_energy,
        "generated_kwh": actual_energy,
        "generated_gwh": actual_energy / 1e6,
        "energy_loss_kwh": lost_energy,
        "energy_loss_pct": (
            100 * lost_energy / clean_energy if clean_energy > 0 else 0.0
        ),
        "cleaning_events": cleaning_count,
        "water_litres": water_litres,
        "water_m3": water_litres / 1000,
        "gross_revenue_inr": revenue,
        "cleaning_cost_inr": cleaning_cost,
        "net_revenue_inr": revenue - cleaning_cost,
    }
