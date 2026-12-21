"""Offline tests for maintenance economics and scheduling."""

import numpy as np
import pandas as pd
import pytest

from solarsense.economics.model import (
    EconomicConfig,
    calculate_panel_area,
    cost_per_cleaning,
    evaluate_economics,
    water_per_cleaning,
)
from solarsense.economics.strategies import (
    MaintenanceStrategy,
    build_cleaning_schedule,
)
from solarsense.simulation.plant import SolarPlant
from solarsense.simulation.soiling import SoilingConfig


@pytest.fixture
def environment():
    index = pd.date_range(
        "2024-01-01",
        periods=24 * 31,
        freq="h",
        tz="Asia/Kolkata",
    )

    return pd.DataFrame(
        {
            "deposition_g_m2": 0.002,
            "rainfall_mm": 0.0,
        },
        index=index,
    )


def test_panel_area():
    area = calculate_panel_area(SolarPlant(), EconomicConfig())

    assert area == pytest.approx(10_000_000 / 210)


def test_water_consumption():
    water = water_per_cleaning(SolarPlant(), EconomicConfig())

    assert water == pytest.approx(23809.52381)


def test_cleaning_cost():
    cost = cost_per_cleaning(SolarPlant(), EconomicConfig())

    assert cost == pytest.approx(19761.90476)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("module_efficiency", 0),
        ("module_efficiency", 1.1),
        ("tariff_inr_kwh", -1),
        ("water_litres_m2", -1),
        ("water_cost_inr_litre", -1),
        ("cleaning_fixed_cost_inr", -1),
        ("cleaning_hour", 24),
        ("min_cleaning_interval_days", 0),
        ("tariff_inr_kwh", np.nan),
    ],
)
def test_invalid_economics(parameter, value):
    with pytest.raises(ValueError):
        EconomicConfig(**{parameter: value})


def test_no_cleaning(environment):
    schedule = build_cleaning_schedule(
        environment,
        MaintenanceStrategy("None"),
        SoilingConfig(),
        EconomicConfig(),
    )

    assert schedule.sum() == 0


def test_weekly_schedule(environment):
    schedule = build_cleaning_schedule(
        environment,
        MaintenanceStrategy("Weekly", interval_days=7),
        SoilingConfig(),
        EconomicConfig(),
    )

    assert schedule.sum() == 4


def test_fortnightly_schedule(environment):
    schedule = build_cleaning_schedule(
        environment,
        MaintenanceStrategy("Fortnightly", interval_days=14),
        SoilingConfig(),
        EconomicConfig(),
    )

    assert schedule.sum() == 2


def test_monthly_schedule(environment):
    schedule = build_cleaning_schedule(
        environment,
        MaintenanceStrategy("Monthly", interval_days=30),
        SoilingConfig(),
        EconomicConfig(),
    )

    assert schedule.sum() == 1


def test_cleaning_hour(environment):
    schedule = build_cleaning_schedule(
        environment,
        MaintenanceStrategy("Weekly", interval_days=7),
        SoilingConfig(),
        EconomicConfig(),
    )

    assert (schedule[schedule].index.hour == 5).all()


def test_threshold_trigger(environment):
    schedule = build_cleaning_schedule(
        environment,
        MaintenanceStrategy("Threshold", loss_threshold=0.01),
        SoilingConfig(),
        EconomicConfig(),
    )

    assert schedule.sum() > 0


def test_no_dust_no_threshold_cleaning(environment):
    environment["deposition_g_m2"] = 0.0

    schedule = build_cleaning_schedule(
        environment,
        MaintenanceStrategy("Threshold", loss_threshold=0.01),
        SoilingConfig(),
        EconomicConfig(),
    )

    assert schedule.sum() == 0


def test_minimum_cleaning_interval(environment):
    schedule = build_cleaning_schedule(
        environment,
        MaintenanceStrategy("Daily", interval_days=1),
        SoilingConfig(),
        EconomicConfig(min_cleaning_interval_days=3),
    )

    timestamps = schedule[schedule].index

    differences = timestamps[1:] - timestamps[:-1]

    assert (differences >= pd.Timedelta(days=3)).all()


def test_invalid_combined_strategy():
    with pytest.raises(ValueError):
        MaintenanceStrategy(
            "Invalid",
            interval_days=7,
            loss_threshold=0.05,
        )


def test_invalid_threshold():
    with pytest.raises(ValueError):
        MaintenanceStrategy("Invalid", loss_threshold=1.5)


def test_future_rain_does_not_change_past_decisions(environment):
    strategy = MaintenanceStrategy(
        "Threshold",
        loss_threshold=0.01,
    )

    original = build_cleaning_schedule(
        environment,
        strategy,
        SoilingConfig(),
        EconomicConfig(),
    )

    altered = environment.copy()

    altered.loc[altered.index[400] :, "rainfall_mm"] = 20.0

    updated = build_cleaning_schedule(
        altered,
        strategy,
        SoilingConfig(),
        EconomicConfig(),
    )

    pd.testing.assert_series_equal(
        original.iloc[:400],
        updated.iloc[:400],
    )


def test_revenue_accounting():
    result = pd.DataFrame(
        {
            "clean_energy_kwh": [1000.0, 1000.0],
            "dirty_energy_kwh": [900.0, 950.0],
            "manual_cleaning": [False, True],
        }
    )

    plant = SolarPlant()
    economics = EconomicConfig()

    metrics = evaluate_economics(
        result,
        plant,
        economics,
    )

    assert metrics["generated_kwh"] == pytest.approx(1850)
    assert metrics["energy_loss_kwh"] == pytest.approx(150)
    assert metrics["cleaning_events"] == 1

    assert metrics["gross_revenue_inr"] == pytest.approx(5550)

    assert metrics["net_revenue_inr"] == pytest.approx(
        5550 - cost_per_cleaning(plant, economics)
    )
