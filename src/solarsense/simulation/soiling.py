"""HSU-style particulate deposition and photovoltaic soiling simulation."""

from dataclasses import dataclass
from math import cos, erf, isfinite, radians

import numpy as np
import pandas as pd
import pvlib

from solarsense.simulation.plant import SolarPlant


@dataclass(frozen=True)
class SoilingConfig:
    """Configurable particulate deposition and removal assumptions."""

    fine_deposition_velocity: float = 0.0009
    coarse_deposition_velocity: float = 0.004

    rain_threshold_mm: float = 6.0
    rain_cleaning_efficiency: float = 1.0
    manual_cleaning_efficiency: float = 0.98

    initial_dust_g_m2: float = 0.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if self.fine_deposition_velocity < 0:
            raise ValueError("Fine deposition velocity cannot be negative.")

        if self.coarse_deposition_velocity < 0:
            raise ValueError("Coarse deposition velocity cannot be negative.")

        if self.rain_threshold_mm <= 0:
            raise ValueError("Rain threshold must be positive.")

        if not 0 <= self.rain_cleaning_efficiency <= 1:
            raise ValueError("Invalid rain cleaning efficiency.")

        if not 0 <= self.manual_cleaning_efficiency <= 1:
            raise ValueError("Invalid manual cleaning efficiency.")

        if self.initial_dust_g_m2 < 0:
            raise ValueError("Initial dust cannot be negative.")


def dust_to_soiling_loss(dust_g_m2: float) -> float:
    """Convert accumulated dust mass to HSU-style optical loss."""
    if not isfinite(dust_g_m2) or dust_g_m2 < 0:
        raise ValueError("Dust mass must be finite and non-negative.")

    return 0.3437 * erf(0.17 * dust_g_m2**0.8473)


def calculate_deposition(
    pm25_ug_m3: np.ndarray,
    pm10_ug_m3: np.ndarray,
    tilt_deg: float,
    config: SoilingConfig,
) -> np.ndarray:
    """Estimate hourly particle deposition in grams per square metre."""
    fine = np.asarray(pm25_ug_m3, dtype=float)
    total = np.asarray(pm10_ug_m3, dtype=float)

    if fine.shape != total.shape:
        raise ValueError("Particulate arrays must have matching shapes.")

    if not np.isfinite(fine).all() or not np.isfinite(total).all():
        raise ValueError("Particulate values must be finite.")

    if (fine < 0).any() or (total < 0).any():
        raise ValueError("Particulate values cannot be negative.")

    if not 0 <= tilt_deg <= 90:
        raise ValueError("Panel tilt must be between 0 and 90.")

    coarse = np.maximum(total - fine, 0.0)

    deposition_flux = (
        fine * config.fine_deposition_velocity
        + coarse * config.coarse_deposition_velocity
    )

    # µg/m²/s -> g/m²/hour.
    return deposition_flux * 3600 * 1e-6 * cos(radians(tilt_deg))


def simulate_soiling(
    clean_pv: pd.DataFrame,
    air_quality: pd.DataFrame,
    rainfall_mm: pd.Series,
    plant: SolarPlant,
    config: SoilingConfig,
    cleaning_schedule: pd.Series | None = None,
) -> pd.DataFrame:
    """Simulate hourly dust accumulation and soiled PV generation.

    Input timestamps represent interval starts.

    Manual cleaning occurs at the beginning of the interval.
    Dust deposition is accumulated during the interval.
    Rainfall cleaning occurs at the end of the interval.
    """
    index = clean_pv.index

    if clean_pv.empty:
        raise ValueError("Clean PV simulation cannot be empty.")

    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("A timezone-aware DatetimeIndex is required.")

    if index.has_duplicates:
        raise ValueError("Duplicate simulation timestamps.")

    differences = index[1:] - index[:-1]

    if not (differences == pd.Timedelta(hours=1)).all():
        raise ValueError("Simulation timestamps must be continuously hourly.")

    if not index.equals(air_quality.index):
        raise ValueError("Air quality timestamps do not match PV timestamps.")

    if not index.equals(rainfall_mm.index):
        raise ValueError("Rainfall timestamps do not match PV timestamps.")

    if cleaning_schedule is None:
        cleaning = np.zeros(len(index), dtype=bool)

    else:
        if not index.equals(cleaning_schedule.index):
            raise ValueError("Cleaning schedule timestamps do not match.")

        if cleaning_schedule.isna().any():
            raise ValueError("Cleaning schedule contains missing values.")

        if not pd.api.types.is_bool_dtype(cleaning_schedule.dtype):
            raise ValueError("Cleaning schedule must be Boolean.")

        cleaning = cleaning_schedule.to_numpy(dtype=bool)

    rain = rainfall_mm.to_numpy(dtype=float)

    if not np.isfinite(rain).all() or (rain < 0).any():
        raise ValueError("Rainfall must be finite and non-negative.")

    pm25 = air_quality["pm25_ug_m3"].to_numpy(dtype=float)
    pm10 = air_quality["pm10_ug_m3"].to_numpy(dtype=float)

    deposition = calculate_deposition(
        pm25,
        pm10,
        plant.surface_tilt,
        config,
    )

    clean_dc_kw = clean_pv["dc_net_kw"].to_numpy(dtype=float)

    clean_energy = clean_pv["clean_energy_kwh"].to_numpy(dtype=float)

    for values in (clean_dc_kw, clean_energy):
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid clean PV generation.")

    n = len(index)

    dust = np.zeros(n)
    optical_loss = np.zeros(n)
    rain_cleaning = np.zeros(n, dtype=bool)

    current_dust = config.initial_dust_g_m2

    for i in range(n):
        if cleaning[i]:
            current_dust *= 1 - config.manual_cleaning_efficiency

        # Approximate mean deposited mass during this hour.
        operating_dust = current_dust + 0.5 * deposition[i]

        optical_loss[i] = dust_to_soiling_loss(operating_dust)

        current_dust += deposition[i]

        if rain[i] >= config.rain_threshold_mm:
            current_dust *= 1 - config.rain_cleaning_efficiency
            rain_cleaning[i] = True

        dust[i] = current_dust

    # Apply optical losses before inverter conversion.
    dirty_dc_kw = clean_dc_kw * (1 - optical_loss)

    inverter_dc_rating_w = plant.capacity_ac_w / plant.inverter_efficiency

    dirty_ac_w = pvlib.inverter.pvwatts(
        pdc=dirty_dc_kw * 1000,
        pdc0=inverter_dc_rating_w,
        eta_inv_nom=plant.inverter_efficiency,
    )

    dirty_energy = np.maximum(
        np.asarray(dirty_ac_w, dtype=float) / 1000,
        0.0,
    )

    if not np.isfinite(dirty_energy).all():
        raise ValueError("Non-finite soiled generation.")

    if (dirty_energy > clean_energy + 1e-6).any():
        raise ValueError("Soiled generation exceeds clean generation.")

    energy_loss = np.maximum(clean_energy - dirty_energy, 0.0)

    return pd.DataFrame(
        {
            "pm25_ug_m3": pm25,
            "pm10_ug_m3": pm10,
            "rainfall_mm": rain,
            "deposition_g_m2": deposition,
            "dust_g_m2": dust,
            "soiling_loss": optical_loss,
            "soiling_ratio": 1 - optical_loss,
            "rain_cleaning": rain_cleaning,
            "manual_cleaning": cleaning,
            "clean_energy_kwh": clean_energy,
            "dirty_energy_kwh": dirty_energy,
            "energy_loss_kwh": energy_loss,
        },
        index=index,
    )
