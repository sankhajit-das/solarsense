"""Offline regression tests for the soiling simulation engine."""

import numpy as np
import pandas as pd
import pvlib
import pytest

from solarsense.simulation.plant import SolarPlant
from solarsense.simulation.soiling import (
    SoilingConfig,
    calculate_deposition,
    dust_to_soiling_loss,
    simulate_soiling,
)


@pytest.fixture
def inputs():
    index = pd.date_range(
        "2024-06-01",
        periods=48,
        freq="h",
        tz="Asia/Kolkata",
        name="timestamp",
    )

    plant = SolarPlant()

    dc_kw = np.full(len(index), 5000.0)

    ac_kw = (
        pvlib.inverter.pvwatts(
            pdc=dc_kw * 1000,
            pdc0=plant.capacity_ac_w / plant.inverter_efficiency,
            eta_inv_nom=plant.inverter_efficiency,
        )
        / 1000
    )

    clean = pd.DataFrame(
        {
            "dc_net_kw": dc_kw,
            "clean_energy_kwh": ac_kw,
        },
        index=index,
    )

    air = pd.DataFrame(
        {
            "pm25_ug_m3": 40.0,
            "pm10_ug_m3": 120.0,
        },
        index=index,
    )

    rain = pd.Series(0.0, index=index)

    return clean, air, rain, plant


def test_zero_dust_zero_loss():
    assert dust_to_soiling_loss(0.0) == pytest.approx(0.0)


def test_loss_increases_with_dust():
    assert dust_to_soiling_loss(5.0) > dust_to_soiling_loss(1.0)


def test_loss_has_upper_bound():
    assert dust_to_soiling_loss(10000) <= 0.3437


@pytest.mark.parametrize("dust", [-1, np.nan, np.inf])
def test_invalid_dust(dust):
    with pytest.raises(ValueError):
        dust_to_soiling_loss(dust)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("fine_deposition_velocity", -0.1),
        ("coarse_deposition_velocity", -0.1),
        ("rain_threshold_mm", 0),
        ("manual_cleaning_efficiency", 1.5),
        ("rain_cleaning_efficiency", -1),
        ("initial_dust_g_m2", -1),
    ],
)
def test_invalid_configuration(parameter, value):
    with pytest.raises(ValueError):
        SoilingConfig(**{parameter: value})


def test_deposition_units():
    result = calculate_deposition(
        np.array([100.0]),
        np.array([100.0]),
        0.0,
        SoilingConfig(),
    )

    assert result[0] == pytest.approx(100 * 0.0009 * 3600 * 1e-6)


def test_steeper_panel_reduces_deposition():
    fine = np.array([50.0])
    total = np.array([100.0])

    flat = calculate_deposition(fine, total, 0, SoilingConfig())
    tilted = calculate_deposition(fine, total, 60, SoilingConfig())

    assert tilted[0] < flat[0]


def test_zero_particulate_zero_loss(inputs):
    clean, air, rain, plant = inputs

    air[:] = 0.0

    result = simulate_soiling(clean, air, rain, plant, SoilingConfig())

    assert result["energy_loss_kwh"].sum() == pytest.approx(
        0,
        abs=1e-6,
    )


def test_dust_accumulates_without_rain(inputs):
    clean, air, rain, plant = inputs

    result = simulate_soiling(clean, air, rain, plant, SoilingConfig())

    assert result["dust_g_m2"].is_monotonic_increasing
    assert result["soiling_loss"].is_monotonic_increasing


def test_rain_removes_dust(inputs):
    clean, air, rain, plant = inputs

    rain.iloc[20] = 10.0

    result = simulate_soiling(clean, air, rain, plant, SoilingConfig())

    assert result["dust_g_m2"].iloc[20] == pytest.approx(0.0)
    assert bool(result["rain_cleaning"].iloc[20])


def test_rain_below_threshold_does_not_reset(inputs):
    clean, air, rain, plant = inputs

    rain.iloc[20] = 2.0

    result = simulate_soiling(clean, air, rain, plant, SoilingConfig())

    assert result["dust_g_m2"].iloc[20] > 0


def test_manual_cleaning_reduces_dust(inputs):
    clean, air, rain, plant = inputs

    schedule = pd.Series(False, index=clean.index)
    schedule.iloc[24] = True

    result = simulate_soiling(
        clean,
        air,
        rain,
        plant,
        SoilingConfig(),
        schedule,
    )

    assert result["dust_g_m2"].iloc[24] < result["dust_g_m2"].iloc[23]


def test_energy_conservation(inputs):
    clean, air, rain, plant = inputs

    result = simulate_soiling(clean, air, rain, plant, SoilingConfig())

    np.testing.assert_allclose(
        result["clean_energy_kwh"],
        result["dirty_energy_kwh"] + result["energy_loss_kwh"],
        atol=1e-6,
    )


def test_dirty_generation_never_exceeds_clean(inputs):
    clean, air, rain, plant = inputs

    result = simulate_soiling(clean, air, rain, plant, SoilingConfig())

    assert (result["dirty_energy_kwh"] <= result["clean_energy_kwh"] + 1e-6).all()


def test_soiling_ratio_bounds(inputs):
    clean, air, rain, plant = inputs

    result = simulate_soiling(clean, air, rain, plant, SoilingConfig())

    assert result["soiling_ratio"].between(0, 1).all()


def test_missing_particulate_rejected(inputs):
    clean, air, rain, plant = inputs

    air.iloc[5, 0] = np.nan

    with pytest.raises(ValueError):
        simulate_soiling(clean, air, rain, plant, SoilingConfig())


def test_negative_rainfall_rejected(inputs):
    clean, air, rain, plant = inputs

    rain.iloc[5] = -1

    with pytest.raises(ValueError):
        simulate_soiling(clean, air, rain, plant, SoilingConfig())


def test_timestamp_mismatch_rejected(inputs):
    clean, air, rain, plant = inputs

    with pytest.raises(ValueError, match="timestamps"):
        simulate_soiling(
            clean,
            air.iloc[:-1],
            rain,
            plant,
            SoilingConfig(),
        )
