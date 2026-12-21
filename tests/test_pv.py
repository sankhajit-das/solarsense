"""Offline tests for photovoltaic simulation."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from solarsense.config.locations import get_location
from solarsense.simulation.plant import SolarPlant
from solarsense.simulation.pv import simulate_clean_pv, summarize_pv


@pytest.fixture
def plant():
    return SolarPlant()


@pytest.fixture
def location():
    return get_location("bhadla")


@pytest.fixture
def weather():
    index = pd.date_range(
        start=date(2024, 6, 1),
        periods=25,
        freq="h",
        tz="Asia/Kolkata",
        name="timestamp",
    )

    return pd.DataFrame(
        {
            "ghi_wm2": 0.0,
            "dni_wm2": 0.0,
            "dhi_wm2": 0.0,
            "temp_c": 30.0,
            "wind_speed_ms": 3.0,
        },
        index=index,
    )


def add_sunlight(weather):
    result = weather.copy()

    result.loc[
        result.index[10:17],
        ["ghi_wm2", "dni_wm2", "dhi_wm2"],
    ] = [800.0, 750.0, 150.0]

    return result


def test_default_plant_capacity(plant):
    assert plant.capacity_dc_w == 10_000_000
    assert plant.capacity_ac_mw == pytest.approx(10 / 1.2)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("capacity_dc_mw", 0),
        ("capacity_dc_mw", -10),
        ("dc_ac_ratio", 0),
        ("surface_tilt", 100),
        ("surface_tilt", -1),
        ("surface_azimuth", 400),
        ("inverter_efficiency", 1.1),
        ("inverter_efficiency", 0),
        ("dc_system_losses", 1.0),
        ("dc_system_losses", -0.1),
        ("albedo", 1.5),
        ("capacity_dc_mw", np.nan),
        ("capacity_dc_mw", np.inf),
    ],
)
def test_invalid_plant_parameters(parameter, value):
    with pytest.raises(ValueError):
        SolarPlant(**{parameter: value})


def test_zero_irradiance_zero_generation(weather, location, plant):
    result = simulate_clean_pv(weather, location, plant)

    assert len(result) == 24

    assert result["clean_energy_kwh"].sum() == pytest.approx(0.0)


def test_positive_generation(weather, location, plant):
    result = simulate_clean_pv(
        add_sunlight(weather),
        location,
        plant,
    )

    assert result["clean_energy_kwh"].sum() > 0


def test_inverter_capacity_limit(weather, location, plant):
    weather = add_sunlight(weather)

    weather["ghi_wm2"] *= 2
    weather["dni_wm2"] *= 2
    weather["dhi_wm2"] *= 2

    result = simulate_clean_pv(weather, location, plant)

    assert result["ac_power_kw"].max() <= plant.capacity_ac_w / 1000 + 1e-6


def test_cell_heating(weather, location, plant):
    result = simulate_clean_pv(
        add_sunlight(weather),
        location,
        plant,
    )

    assert result["cell_temp_c"].max() > 30.0


def test_higher_temperature_reduces_dc_power(weather, location, plant):
    cool = add_sunlight(weather)
    hot = add_sunlight(weather)

    cool["temp_c"] = 20.0
    hot["temp_c"] = 45.0

    cool_result = simulate_clean_pv(cool, location, plant)
    hot_result = simulate_clean_pv(hot, location, plant)

    assert hot_result["dc_gross_kw"].sum() < cool_result["dc_gross_kw"].sum()


def test_higher_wind_reduces_cell_temperature(weather, location, plant):
    low_wind = add_sunlight(weather)
    high_wind = add_sunlight(weather)

    low_wind["wind_speed_ms"] = 1.0
    high_wind["wind_speed_ms"] = 8.0

    low_result = simulate_clean_pv(low_wind, location, plant)
    high_result = simulate_clean_pv(high_wind, location, plant)

    assert high_result["cell_temp_c"].max() < low_result["cell_temp_c"].max()


def test_missing_weather_rejected(weather, location, plant):
    weather.loc[weather.index[10], "temp_c"] = np.nan

    with pytest.raises(ValueError, match="finite"):
        simulate_clean_pv(weather, location, plant)


def test_missing_timestamp_rejected(weather, location, plant):
    weather = weather.drop(weather.index[10])

    with pytest.raises(ValueError, match="continuously"):
        simulate_clean_pv(weather, location, plant)


def test_missing_column_rejected(weather, location, plant):
    weather = weather.drop(columns="dni_wm2")

    with pytest.raises(ValueError, match="Missing"):
        simulate_clean_pv(weather, location, plant)


def test_hourly_energy_accounting(weather, location, plant):
    result = simulate_clean_pv(
        add_sunlight(weather),
        location,
        plant,
    )

    assert result["clean_energy_kwh"].sum() == pytest.approx(
        result["ac_power_kw"].sum()
    )


def test_simulation_preserves_input(weather, location, plant):
    original = weather.copy(deep=True)

    simulate_clean_pv(weather, location, plant)

    pd.testing.assert_frame_equal(weather, original)


def test_summary_metrics(weather, location, plant):
    result = simulate_clean_pv(
        add_sunlight(weather),
        location,
        plant,
    )

    summary = summarize_pv(result, plant)

    assert summary["energy_kwh"] > 0
    assert summary["energy_gwh"] > 0
    assert 0 <= summary["ac_capacity_factor"] <= 1

    assert summary["energy_gwh"] == pytest.approx(summary["energy_kwh"] / 1_000_000)
