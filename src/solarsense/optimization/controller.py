"""Forecast-aware rolling-horizon photovoltaic maintenance controller."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd
from scipy.special import erf

from solarsense.economics.model import (
    EconomicConfig,
    cost_per_cleaning,
    water_per_cleaning,
)
from solarsense.forecasting.analogues import (
    ForecastConfig,
    forecast_scenarios,
)
from solarsense.simulation.plant import SolarPlant
from solarsense.simulation.soiling import (
    SoilingConfig,
    dust_to_soiling_loss,
)


@dataclass(frozen=True)
class ControllerConfig:
    """Economic decision constraints."""

    water_budget_m3: float = 650.0

    water_penalty_inr_m3: float = 0.0

    minimum_expected_profit_inr: float = 0.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")


def forecast_cleaning_value(
    scenarios: np.ndarray,
    current_dust: float,
    soiling: SoilingConfig,
    economics: EconomicConfig,
    plant: SolarPlant,
    controller: ControllerConfig,
) -> np.ndarray:
    """Estimate expected incremental value of one future cleaning.

    Each candidate corresponds to cleaning on a different forecast day.

    The reward model approximates recoverable AC energy using
    clean AC generation multiplied by the optical loss difference.
    Final historical evaluation uses the full inverter model.
    """
    scenarios = np.asarray(scenarios, dtype=float)

    if (
        scenarios.ndim != 3
        or scenarios.shape[2] != 3
        or scenarios.shape[0] == 0
        or scenarios.shape[1] == 0
    ):
        raise ValueError("Invalid forecast scenario dimensions.")

    if not np.isfinite(scenarios).all() or (scenarios < 0).any():
        raise ValueError("Invalid forecast scenario measurements.")

    if not isfinite(current_dust) or current_dust < 0:
        raise ValueError("Invalid current dust loading.")

    number_scenarios, hours, _ = scenarios.shape

    candidate_hours = np.arange(0, hours, 24)

    number_candidates = len(candidate_hours)

    # Column zero is the no-cleaning reference.
    dust = np.full(
        (number_scenarios, number_candidates + 1),
        current_dust,
        dtype=float,
    )

    recovered_value = np.zeros(
        (number_scenarios, number_candidates),
        dtype=float,
    )

    for hour in range(hours):
        if hour % 24 == 0:
            candidate = hour // 24 + 1

            dust[:, candidate] *= 1 - soiling.manual_cleaning_efficiency

        generation = scenarios[:, hour, 0]

        deposition = scenarios[:, hour, 1]

        rainfall = scenarios[:, hour, 2]

        operating_dust = dust + 0.5 * deposition[:, None]

        loss = 0.3437 * erf(0.17 * operating_dust**0.8473)

        recovered_fraction = loss[:, [0]] - loss[:, 1:]

        recovered_value += (
            generation[:, None] * recovered_fraction * economics.tariff_inr_kwh
        )

        dust += deposition[:, None]

        rain_cleaning = rainfall >= soiling.rain_threshold_mm

        dust[rain_cleaning, :] *= 1 - soiling.rain_cleaning_efficiency

    direct_cost = cost_per_cleaning(plant, economics)

    water_m3 = water_per_cleaning(plant, economics) / 1000

    resource_penalty = water_m3 * controller.water_penalty_inr_m3

    return recovered_value.mean(axis=0) - direct_cost - resource_penalty


def optimize_cleaning_schedule(
    environment: pd.DataFrame,
    plant: SolarPlant,
    soiling: SoilingConfig,
    economics: EconomicConfig,
    forecast: ForecastConfig,
    controller: ControllerConfig,
) -> tuple[pd.Series, pd.DataFrame]:
    """Simulate sequential hourly exposure and daily decisions."""
    index = environment.index

    if environment.empty:
        raise ValueError("Environmental data cannot be empty.")

    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("Timezone-aware hourly timestamps required.")

    differences = index[1:] - index[:-1]

    if not (differences == pd.Timedelta(hours=1)).all():
        raise ValueError("Continuous hourly timestamps required.")

    features = environment[
        [
            "clean_energy_kwh",
            "deposition_g_m2",
            "rainfall_mm",
        ]
    ].to_numpy(dtype=float)

    if not np.isfinite(features).all() or (features < 0).any():
        raise ValueError("Invalid environmental measurements.")

    schedule = np.zeros(len(index), dtype=bool)

    water_per_event = water_per_cleaning(plant, economics) / 1000

    remaining_water = controller.water_budget_m3

    dust = soiling.initial_dust_g_m2

    last_cleaning = None

    decisions = []

    for i, timestamp in enumerate(index):
        if timestamp.hour == economics.cleaning_hour:
            current_loss = dust_to_soiling_loss(dust)

            expected_profit = np.nan
            best_day = -1
            scenario_count = 0

            predicted_generation = np.nan
            predicted_deposition = np.nan
            predicted_rain_probability = np.nan

            interval_allowed = (
                last_cleaning is None
                or timestamp - last_cleaning
                >= pd.Timedelta(days=economics.min_cleaning_interval_days)
            )

            if i < 24:
                reason = "Insufficient history"

            elif remaining_water + 1e-9 < water_per_event:
                reason = "Water budget exhausted"

            elif not interval_allowed:
                reason = "Minimum cleaning interval"

            else:
                # Strictly past observations only.
                history = features[:i]

                scenarios = forecast_scenarios(
                    history,
                    forecast,
                )

                # Do not assign rewards beyond the evaluation period.
                available_hours = min(
                    scenarios.shape[1],
                    len(index) - i,
                )

                scenarios = scenarios[:, :available_hours, :]

                scenario_count = scenarios.shape[0]

                first_day = scenarios[:, :24, :]

                predicted_generation = float(first_day[:, :, 0].sum(axis=1).mean())

                predicted_deposition = float(first_day[:, :, 1].sum(axis=1).mean())

                predicted_rain_probability = float(
                    (first_day[:, :, 2].max(axis=1) >= soiling.rain_threshold_mm).mean()
                )

                values = forecast_cleaning_value(
                    scenarios,
                    dust,
                    soiling,
                    economics,
                    plant,
                    controller,
                )

                expected_profit = float(values[0])

                best_day = int(np.argmax(values))

                if (
                    best_day == 0
                    and expected_profit > controller.minimum_expected_profit_inr
                ):
                    schedule[i] = True

                    dust *= 1 - soiling.manual_cleaning_efficiency

                    remaining_water = max(
                        0.0,
                        remaining_water - water_per_event,
                    )

                    last_cleaning = timestamp

                    reason = "Positive expected return"

                elif values.max() <= (controller.minimum_expected_profit_inr):
                    reason = "Insufficient expected return"

                else:
                    reason = "Deferred to future decision"

            decisions.append(
                {
                    "timestamp": timestamp,
                    "current_soiling_pct": current_loss * 100,
                    "expected_profit_today_inr": expected_profit,
                    "best_candidate_day": best_day,
                    "scenario_count": scenario_count,
                    "forecast_generation_kwh": predicted_generation,
                    "forecast_deposition_g_m2": predicted_deposition,
                    "forecast_rain_probability": (predicted_rain_probability),
                    "clean": bool(schedule[i]),
                    "remaining_water_m3": remaining_water,
                    "reason": reason,
                }
            )

        # Actual exposure is observed only after the decision.
        dust += features[i, 1]

        if features[i, 2] >= soiling.rain_threshold_mm:
            dust *= 1 - soiling.rain_cleaning_efficiency

    if not decisions:
        raise ValueError("No eligible decision hours in dataset.")

    decision_log = pd.DataFrame(decisions).set_index("timestamp")

    return (
        pd.Series(
            schedule,
            index=index,
            name="manual_cleaning",
        ),
        decision_log,
    )
