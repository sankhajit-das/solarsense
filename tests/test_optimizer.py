"""Tests for forecasting and rolling-horizon optimization."""

import numpy as np
import pandas as pd
import pytest

from solarsense.economics.model import EconomicConfig
from solarsense.forecasting.analogues import (
    ForecastConfig,
    forecast_scenarios,
)
from solarsense.optimization.controller import (
    ControllerConfig,
    forecast_cleaning_value,
    optimize_cleaning_schedule,
)
from solarsense.simulation.plant import SolarPlant
from solarsense.simulation.soiling import SoilingConfig


@pytest.fixture
def environment():
    index = pd.date_range(
        "2024-01-01",
        periods=24 * 35,
        freq="h",
        tz="Asia/Kolkata",
    )

    return pd.DataFrame(
        {
            "clean_energy_kwh": 2000.0,
            "deposition_g_m2": 0.002,
            "rainfall_mm": 0.0,
        },
        index=index,
    )


def run_controller(environment, budget=650.0):
    return optimize_cleaning_schedule(
        environment,
        SolarPlant(),
        SoilingConfig(),
        EconomicConfig(),
        ForecastConfig(
            horizon_days=5,
            lookback_days=2,
            neighbours=4,
        ),
        ControllerConfig(water_budget_m3=budget),
    )


def test_forecast_shape():
    history = np.ones((24 * 60, 3))

    result = forecast_scenarios(
        history,
        ForecastConfig(),
    )

    assert result.shape == (8, 14 * 24, 3)


def test_persistence_cold_start():
    history = np.ones((24, 3))

    result = forecast_scenarios(
        history,
        ForecastConfig(),
    )

    assert result.shape == (1, 14 * 24, 3)


def test_forecast_rejects_negative_input():
    history = np.ones((48, 3))

    history[5, 0] = -1

    with pytest.raises(ValueError):
        forecast_scenarios(history, ForecastConfig())


def test_forecast_rejects_missing_values():
    history = np.ones((48, 3))

    history[5, 0] = np.nan

    with pytest.raises(ValueError):
        forecast_scenarios(history, ForecastConfig())


def test_invalid_forecast_config():
    with pytest.raises(ValueError):
        ForecastConfig(horizon_days=0)


def test_invalid_water_budget():
    with pytest.raises(ValueError):
        ControllerConfig(water_budget_m3=-10)


def test_zero_water_no_cleaning(environment):
    schedule, _ = run_controller(environment, budget=0)

    assert schedule.sum() == 0


def test_zero_dust_no_cleaning(environment):
    environment["deposition_g_m2"] = 0.0

    schedule, _ = run_controller(environment)

    assert schedule.sum() == 0


def test_zero_generation_no_cleaning(environment):
    environment["clean_energy_kwh"] = 0.0

    schedule, _ = run_controller(environment)

    assert schedule.sum() == 0


def test_water_budget_enforced(environment):
    environment["deposition_g_m2"] = 0.1

    schedule, _ = run_controller(environment, budget=25.0)

    assert schedule.sum() <= 1


def test_positive_value_triggers_cleaning(environment):
    environment["deposition_g_m2"] = 0.1

    schedule, _ = run_controller(environment)

    assert schedule.sum() > 0


def test_decisions_only_at_cleaning_hour(environment):
    schedule, _ = run_controller(environment)

    assert (schedule[schedule].index.hour == 5).all()


def test_minimum_interval(environment):
    environment["deposition_g_m2"] = 0.1

    schedule, _ = run_controller(environment)

    timestamps = schedule[schedule].index

    intervals = timestamps[1:] - timestamps[:-1]

    assert (intervals >= pd.Timedelta(days=3)).all()


def test_no_future_information_leakage(environment):
    original, original_log = run_controller(environment)

    modified = environment.copy()

    cutoff = 24 * 20

    modified.iloc[cutoff:, 0] = 0.0
    modified.iloc[cutoff:, 1] = 0.25
    modified.iloc[cutoff:, 2] = 15.0

    updated, updated_log = run_controller(modified)

    pd.testing.assert_series_equal(
        original.iloc[:cutoff],
        updated.iloc[:cutoff],
    )

    pd.testing.assert_frame_equal(
        original_log.iloc[:20],
        updated_log.iloc[:20],
    )


def test_non_negative_remaining_water(environment):
    _, decisions = run_controller(environment)

    assert (decisions["remaining_water_m3"] >= 0).all()


def test_immediate_rain_reduces_cleaning_value():
    dry = np.zeros((3, 24 * 5, 3))

    dry[:, :, 0] = 2000.0

    rainy = dry.copy()

    rainy[:, 0, 2] = 20.0

    arguments = {
        "current_dust": 2.0,
        "soiling": SoilingConfig(),
        "economics": EconomicConfig(),
        "plant": SolarPlant(),
        "controller": ControllerConfig(),
    }

    dry_value = forecast_cleaning_value(
        dry,
        **arguments,
    )

    rainy_value = forecast_cleaning_value(
        rainy,
        **arguments,
    )

    assert rainy_value[0] < dry_value[0]


def test_high_cleaning_cost_discourages_cleaning(environment):
    schedule, _ = optimize_cleaning_schedule(
        environment,
        SolarPlant(),
        SoilingConfig(),
        EconomicConfig(cleaning_fixed_cost_inr=1e9),
        ForecastConfig(horizon_days=5),
        ControllerConfig(),
    )

    assert schedule.sum() == 0


def test_optimizer_is_deterministic(environment):
    first, _ = run_controller(environment)
    second, _ = run_controller(environment)

    pd.testing.assert_series_equal(first, second)
