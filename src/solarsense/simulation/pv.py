"""Hourly photovoltaic simulation using pvlib."""

import numpy as np
import pandas as pd
import pvlib

from solarsense.config.locations import LocationMeta
from solarsense.simulation.plant import SolarPlant


def simulate_clean_pv(
    weather: pd.DataFrame,
    location: LocationMeta,
    plant: SolarPlant,
) -> pd.DataFrame:
    """Simulate clean photovoltaic electricity generation.

    Input weather must already be validated, timezone-aware and
    continuously hourly.

    Radiation timestamps represent preceding hourly intervals.
    Solar geometry is evaluated at the interval midpoint.

    Output timestamps represent interval starts.

    No soiling losses are applied in this reference simulation.
    """
    if not isinstance(weather.index, pd.DatetimeIndex):
        raise ValueError("Weather requires a DatetimeIndex.")

    if weather.index.tz is None:
        raise ValueError("Weather timestamps must be timezone-aware.")

    if str(weather.index.tz) != location.timezone:
        raise ValueError("Weather timezone does not match location.")

    if len(weather) < 2:
        raise ValueError("At least two hourly observations are required.")

    if weather.index.has_duplicates:
        raise ValueError("Duplicate hourly timestamps detected.")

    differences = weather.index[1:] - weather.index[:-1]

    if not (differences == pd.Timedelta(hours=1)).all():
        raise ValueError("Weather observations must be continuously hourly.")

    required_columns = [
        "ghi_wm2",
        "dni_wm2",
        "dhi_wm2",
        "temp_c",
        "wind_speed_ms",
    ]

    missing = set(required_columns).difference(weather.columns)

    if missing:
        raise ValueError(f"Missing simulation inputs: {sorted(missing)}")

    inputs = weather[required_columns].to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    if not np.isfinite(inputs).all():
        raise ValueError("Simulation inputs must be finite.")

    if (weather[["ghi_wm2", "dni_wm2", "dhi_wm2", "wind_speed_ms"]] < 0).any().any():
        raise ValueError("Irradiance and wind speed must be non-negative.")

    # Interval-ending radiation observations.
    intervals = weather.iloc[1:]

    # Use nanosecond timestamps for compatibility with solar calculations.
    interval_start = weather.index[:-1].as_unit("ns")

    midpoint = interval_start + pd.Timedelta(minutes=30)

    # Midpoint approximation for instantaneous meteorological variables.
    temp_air = (
        weather["temp_c"].to_numpy(dtype=float)[:-1]
        + weather["temp_c"].to_numpy(dtype=float)[1:]
    ) / 2

    wind_speed = (
        weather["wind_speed_ms"].to_numpy(dtype=float)[:-1]
        + weather["wind_speed_ms"].to_numpy(dtype=float)[1:]
    ) / 2

    ghi = intervals["ghi_wm2"].to_numpy(dtype=float)
    dni = intervals["dni_wm2"].to_numpy(dtype=float)
    dhi = intervals["dhi_wm2"].to_numpy(dtype=float)

    # Solar geometry.
    solar_position = pvlib.solarposition.get_solarposition(
        time=midpoint,
        latitude=location.latitude,
        longitude=location.longitude,
    )

    zenith = solar_position["apparent_zenith"].to_numpy()
    azimuth = solar_position["azimuth"].to_numpy()

    extraterrestrial_dni = np.asarray(
        pvlib.irradiance.get_extra_radiation(midpoint),
        dtype=float,
    )

    # Hay-Davies irradiance transposition.
    # Suppress direct beam underground at the midpoint.
    daylight = zenith < 90.0

    effective_dni = np.where(daylight, dni, 0.0)

    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=plant.surface_tilt,
        surface_azimuth=plant.surface_azimuth,
        solar_zenith=zenith,
        solar_azimuth=azimuth,
        dni=effective_dni,
        ghi=ghi,
        dhi=dhi,
        dni_extra=extraterrestrial_dni,
        albedo=plant.albedo,
        model="haydavies",
    )

    poa_global = np.maximum(
        np.asarray(poa["poa_global"], dtype=float),
        0.0,
    )

    poa_direct = np.maximum(
        np.asarray(poa["poa_direct"], dtype=float),
        0.0,
    )

    poa_diffuse = np.maximum(
        np.asarray(poa["poa_diffuse"], dtype=float),
        0.0,
    )

    # SAPM open-rack glass/polymer temperature model.
    temperature_parameters = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"][
        "open_rack_glass_polymer"
    ]

    cell_temperature = pvlib.temperature.sapm_cell(
        poa_global=poa_global,
        temp_air=temp_air,
        wind_speed=wind_speed,
        **temperature_parameters,
    )

    # PVWatts DC power.
    dc_gross_w = pvlib.pvsystem.pvwatts_dc(
        poa_global,
        cell_temperature,
        plant.capacity_dc_w,
        plant.gamma_pdc,
    )

    dc_gross_w = np.maximum(
        np.asarray(dc_gross_w, dtype=float),
        0.0,
    )

    # Wiring, mismatch and other assumed non-soiling DC losses.
    dc_net_w = dc_gross_w * (1 - plant.dc_system_losses)

    # PVWatts inverter model.
    inverter_dc_rating_w = plant.capacity_ac_w / plant.inverter_efficiency

    ac_w = pvlib.inverter.pvwatts(
        pdc=dc_net_w,
        pdc0=inverter_dc_rating_w,
        eta_inv_nom=plant.inverter_efficiency,
    )

    ac_w = np.maximum(
        np.asarray(ac_w, dtype=float),
        0.0,
    )

    result = pd.DataFrame(
        {
            "solar_zenith_deg": zenith,
            "solar_azimuth_deg": azimuth,
            "ghi_wm2": ghi,
            "dni_wm2": dni,
            "dhi_wm2": dhi,
            "poa_global_wm2": poa_global,
            "poa_direct_wm2": poa_direct,
            "poa_diffuse_wm2": poa_diffuse,
            "ambient_temp_c": temp_air,
            "cell_temp_c": cell_temperature,
            "wind_speed_ms": wind_speed,
            "dc_gross_kw": dc_gross_w / 1000,
            "dc_net_kw": dc_net_w / 1000,
            "ac_power_kw": ac_w / 1000,
            "clean_energy_kwh": ac_w / 1000,
        },
        index=interval_start,
    )

    result.index.name = "timestamp"

    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("PV simulation produced non-finite results.")

    if (result["clean_energy_kwh"] < 0).any():
        raise ValueError("Negative electricity generation detected.")

    if (ac_w > plant.capacity_ac_w + 1e-6).any():
        raise ValueError("Inverter AC capacity exceeded.")

    return result


def summarize_pv(
    simulation: pd.DataFrame,
    plant: SolarPlant,
) -> dict[str, float]:
    """Calculate engineering performance metrics."""
    if simulation.empty:
        raise ValueError("Simulation results cannot be empty.")

    hours = len(simulation)

    total_energy_kwh = float(simulation["clean_energy_kwh"].sum())

    poa_irradiation = float(simulation["poa_global_wm2"].sum() / 1000)

    horizontal_irradiation = float(simulation["ghi_wm2"].sum() / 1000)

    capacity_dc_kw = plant.capacity_dc_w / 1000
    capacity_ac_kw = plant.capacity_ac_w / 1000

    specific_yield = total_energy_kwh / capacity_dc_kw

    performance_ratio = specific_yield / poa_irradiation if poa_irradiation > 0 else 0.0

    dc_capacity_factor = total_energy_kwh / (capacity_dc_kw * hours)

    ac_capacity_factor = total_energy_kwh / (capacity_ac_kw * hours)

    return {
        "energy_kwh": total_energy_kwh,
        "energy_gwh": total_energy_kwh / 1_000_000,
        "ghi_kwh_m2": horizontal_irradiation,
        "poa_kwh_m2": poa_irradiation,
        "specific_yield_kwh_kwp": specific_yield,
        "performance_ratio": performance_ratio,
        "dc_capacity_factor": dc_capacity_factor,
        "ac_capacity_factor": ac_capacity_factor,
        "peak_ac_mw": float(simulation["ac_power_kw"].max() / 1000),
        "max_cell_temp_c": float(simulation["cell_temp_c"].max()),
        "max_ambient_temp_c": float(simulation["ambient_temp_c"].max()),
    }
