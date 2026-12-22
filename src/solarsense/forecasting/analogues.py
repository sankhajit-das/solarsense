"""Causal historical analogue forecasting for solar maintenance."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ForecastConfig:
    """Historical analogue forecasting parameters."""

    horizon_days: int = 14
    lookback_days: int = 3
    neighbours: int = 8

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")


def summarize_days(values: np.ndarray) -> np.ndarray:
    """Convert hourly exposure into 24-hour feature blocks."""
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("Expected three hourly environmental features.")

    if len(values) % 24 != 0:
        raise ValueError("Complete 24-hour blocks are required.")

    blocks = values.reshape(-1, 24, 3)

    energy = blocks[:, :, 0].sum(axis=1)
    deposition = blocks[:, :, 1].sum(axis=1)
    rainfall = blocks[:, :, 2].sum(axis=1)
    peak_rain = blocks[:, :, 2].max(axis=1)

    return np.column_stack(
        [
            energy,
            deposition,
            np.log1p(rainfall),
            np.log1p(peak_rain),
        ]
    )


def forecast_scenarios(
    history: np.ndarray,
    config: ForecastConfig,
) -> np.ndarray:
    """Generate hourly future scenarios using past observations only.

    Input columns:
        0: Clean electricity generation (kWh)
        1: Dust deposition (g/m²)
        2: Rainfall (mm)

    Returns:
        Array with dimensions:
        scenarios x forecast hours x environmental variables.
    """
    history = np.asarray(history, dtype=float)

    if history.ndim != 2 or history.shape[1] != 3:
        raise ValueError("Expected three hourly environmental features.")

    if not np.isfinite(history).all():
        raise ValueError("Forecast history must be finite.")

    if (history < 0).any():
        raise ValueError("Forecast history cannot be negative.")

    if len(history) < 24:
        raise ValueError("At least 24 hours of history are required.")

    complete_hours = (len(history) // 24) * 24

    # Align historical blocks with the current decision hour.
    history = history[-complete_hours:]

    daily = summarize_days(history)

    horizon = config.horizon_days
    lookback = config.lookback_days

    # Cold-start persistence forecast.
    if len(daily) < lookback + horizon + 1:
        scenario = np.tile(history[-24:], (horizon, 1))

        return scenario[np.newaxis, :, :]

    scale = daily.std(axis=0)

    scale = np.where(scale > 1e-12, scale, 1.0)

    normalized = (daily - daily.mean(axis=0)) / scale

    query = normalized[-lookback:]

    distances = []
    candidates = []

    # Every candidate trajectory ends before the decision time.
    for boundary in range(
        lookback,
        len(daily) - horizon + 1,
    ):
        preceding = normalized[boundary - lookback : boundary]

        distance = np.mean((preceding - query) ** 2)

        distances.append(distance)

        candidates.append(boundary)

    order = np.argsort(distances, kind="stable")

    selected = order[: config.neighbours]

    scenarios = []

    for position in selected:
        boundary = candidates[position]

        start = boundary * 24
        end = start + horizon * 24

        scenarios.append(history[start:end])

    return np.stack(scenarios)
