"""Rule-based photovoltaic maintenance strategies."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from solarsense.economics.model import EconomicConfig
from solarsense.simulation.soiling import (
    SoilingConfig,
    dust_to_soiling_loss,
)


@dataclass(frozen=True)
class MaintenanceStrategy:
    """Configuration for a cleaning strategy."""

    name: str
    interval_days: int | None = None
    loss_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.interval_days is not None and self.loss_threshold is not None:
            raise ValueError("Choose either interval or threshold.")

        if self.interval_days is not None and (
            not isinstance(self.interval_days, int) or self.interval_days < 1
        ):
            raise ValueError("Invalid cleaning interval.")

        if self.loss_threshold is not None and not (0 < self.loss_threshold <= 1):
            raise ValueError("Invalid soiling threshold.")


DEFAULT_STRATEGIES = (
    MaintenanceStrategy("No cleaning"),
    MaintenanceStrategy("Weekly", interval_days=7),
    MaintenanceStrategy("Fortnightly", interval_days=14),
    MaintenanceStrategy("Monthly", interval_days=30),
    MaintenanceStrategy("Threshold 2%", loss_threshold=0.02),
    MaintenanceStrategy("Threshold 4%", loss_threshold=0.04),
    MaintenanceStrategy("Threshold 6%", loss_threshold=0.06),
)


def build_cleaning_schedule(
    environmental_data: pd.DataFrame,
    strategy: MaintenanceStrategy,
    soiling: SoilingConfig,
    economics: EconomicConfig,
) -> pd.Series:
    """Generate a causal cleaning schedule from past exposure."""
    index = environmental_data.index

    if environmental_data.empty:
        raise ValueError("Environmental data cannot be empty.")

    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("Timezone-aware timestamps are required.")

    differences = index[1:] - index[:-1]

    if not (differences == pd.Timedelta(hours=1)).all():
        raise ValueError("Continuous hourly timestamps are required.")

    deposition = environmental_data["deposition_g_m2"].to_numpy(dtype=float)

    rain = environmental_data["rainfall_mm"].to_numpy(dtype=float)

    if (
        not np.isfinite(deposition).all()
        or not np.isfinite(rain).all()
        or (deposition < 0).any()
        or (rain < 0).any()
    ):
        raise ValueError("Invalid environmental measurements.")

    schedule = np.zeros(len(index), dtype=bool)

    dust = soiling.initial_dust_g_m2

    first_day = index[0].normalize()
    last_cleaning = None

    for i, timestamp in enumerate(index):
        if timestamp.hour == economics.cleaning_hour:
            day = timestamp.normalize()

            elapsed_days = (day - first_day).days

            allowed = (
                last_cleaning is None
                or (day - last_cleaning).days >= economics.min_cleaning_interval_days
            )

            should_clean = False

            if strategy.interval_days is not None:
                should_clean = (
                    elapsed_days > 0 and elapsed_days % strategy.interval_days == 0
                )

            elif strategy.loss_threshold is not None:
                current_loss = dust_to_soiling_loss(dust)

                should_clean = current_loss >= strategy.loss_threshold

            if allowed and should_clean:
                schedule[i] = True

                dust *= 1 - soiling.manual_cleaning_efficiency

                last_cleaning = day

        # Exposure during this hour is only applied after the decision.
        dust += deposition[i]

        if rain[i] >= soiling.rain_threshold_mm:
            dust *= 1 - soiling.rain_cleaning_efficiency

    return pd.Series(
        schedule,
        index=index,
        name="manual_cleaning",
    )
