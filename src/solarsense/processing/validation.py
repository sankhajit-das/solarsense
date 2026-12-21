"""Structural and physical validation of environmental weather data."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_numeric_dtype,
)

REQUIRED_WEATHER_COLUMNS = (
    "temp_c",
    "rh_pct",
    "wind_speed_ms",
    "wind_dir_deg",
    "precip_mm",
    "cloud_pct",
    "ghi_wm2",
    "dni_wm2",
    "dhi_wm2",
)
# Inclusive measurement bounds for the current weather data source.
# None represents an intentionally unrestricted boundary.
WEATHER_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "temp_c": (-273.15, None),
    "rh_pct": (0.0, 100.0),
    "wind_speed_ms": (0.0, None),
    "wind_dir_deg": (0.0, 360.0),
    "precip_mm": (0.0, None),
    "cloud_pct": (0.0, 100.0),
    "ghi_wm2": (0.0, None),
    "dni_wm2": (0.0, None),
    "dhi_wm2": (0.0, None),
}


class WeatherValidationError(ValueError):
    """Raised when weather data violates its expected data contract."""


def validate_weather_structure(
    df: pd.DataFrame,
    start_date: date,
    end_date: date,
    timezone: str,
) -> None:
    """Validate the structure of a complete hourly weather dataset.

    Both start_date and end_date are inclusive download dates.

    The DataFrame must contain exactly the expected hourly timestamps
    for the requested period in the specified local timezone.

    This function does not modify the input DataFrame.
    """
    if start_date > end_date:
        raise WeatherValidationError("Start date cannot be after end date.")

    if df.empty:
        raise WeatherValidationError("Weather dataset is empty.")

    if not df.columns.is_unique:
        raise WeatherValidationError("Duplicate column names detected.")

    # Verify the required weather schema.
    missing_columns = set(REQUIRED_WEATHER_COLUMNS).difference(df.columns)

    if missing_columns:
        raise WeatherValidationError(
            f"Missing required weather columns: {sorted(missing_columns)}"
        )

    # Weather measurements must contain real numeric values.
    invalid_columns = []

    for column in REQUIRED_WEATHER_COLUMNS:
        dtype = df[column].dtype

        if (
            not is_numeric_dtype(dtype)
            or is_bool_dtype(dtype)
            or is_complex_dtype(dtype)
        ):
            invalid_columns.append(column)

    if invalid_columns:
        raise WeatherValidationError(
            f"Non-real-numeric weather columns: {invalid_columns}"
        )

    # Validate the timestamp index.
    if not isinstance(df.index, pd.DatetimeIndex):
        raise WeatherValidationError("Weather data must have a DatetimeIndex.")

    if df.index.hasnans:
        raise WeatherValidationError("Missing timestamp labels detected.")

    if df.index.tz is None:
        raise WeatherValidationError("Weather timestamps must be timezone-aware.")

    if str(df.index.tz) != timezone:
        raise WeatherValidationError(
            f"Expected timezone '{timezone}', got '{df.index.tz}'."
        )

    if df.index.has_duplicates:
        duplicate_count = int(df.index.duplicated().sum())

        raise WeatherValidationError(
            f"Detected {duplicate_count} duplicate timestamps."
        )

    if not df.index.is_monotonic_increasing:
        raise WeatherValidationError(
            "Weather timestamps must be chronologically ordered."
        )

    # Generate the complete expected hourly calendar.
    boundary_date = end_date + timedelta(days=1)

    expected_index = pd.date_range(
        start=start_date,
        end=boundary_date,
        freq="h",
        inclusive="left",
        tz=timezone,
    )

    missing_timestamps = expected_index.difference(df.index)

    unexpected_timestamps = df.index.difference(expected_index)

    if not missing_timestamps.empty or not unexpected_timestamps.empty:
        raise WeatherValidationError(
            "Hourly timestamp coverage mismatch. "
            f"Expected: {len(expected_index)}, "
            f"received: {len(df)}, "
            f"missing: {len(missing_timestamps)}, "
            f"unexpected: {len(unexpected_timestamps)}. "
            f"Missing examples: {list(missing_timestamps[:3])}. "
            f"Unexpected examples: {list(unexpected_timestamps[:3])}."
        )


def validate_weather_values(df: pd.DataFrame) -> None:
    """Validate numerical completeness and measurement bounds.

    Structural validation must be performed before this function.

    All required weather variables must contain finite measurements
    within their configured inclusive bounds.

    The input DataFrame is never modified.
    """
    violations: list[str] = []

    for column, (lower, upper) in WEATHER_BOUNDS.items():
        series = df[column]

        values = series.to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )

        # Check for missing measurements.
        missing_mask = np.isnan(values)

        if missing_mask.any():
            count = int(missing_mask.sum())
            examples = list(series.index[missing_mask][:3])

            violations.append(
                f"{column}: {count} missing values. Example timestamps: {examples}"
            )

        # Check for positive and negative infinity.
        infinite_mask = np.isinf(values)

        if infinite_mask.any():
            count = int(infinite_mask.sum())
            examples = list(series.index[infinite_mask][:3])

            violations.append(
                f"{column}: {count} infinite values. Example timestamps: {examples}"
            )

        # Evaluate bounds only for finite measurements.
        finite_mask = np.isfinite(values)

        if lower is not None:
            below_minimum = finite_mask & (values < lower)

            if below_minimum.any():
                count = int(below_minimum.sum())
                minimum = float(values[below_minimum].min())
                examples = list(series.index[below_minimum][:3])

                violations.append(
                    f"{column}: {count} values below minimum "
                    f"{lower}. Observed minimum: {minimum}. "
                    f"Example timestamps: {examples}"
                )

        if upper is not None:
            above_maximum = finite_mask & (values > upper)

            if above_maximum.any():
                count = int(above_maximum.sum())
                maximum = float(values[above_maximum].max())
                examples = list(series.index[above_maximum][:3])

                violations.append(
                    f"{column}: {count} values above maximum "
                    f"{upper}. Observed maximum: {maximum}. "
                    f"Example timestamps: {examples}"
                )

    if violations:
        details = "\n".join(f"  - {item}" for item in violations)

        raise WeatherValidationError(
            f"Weather measurement validation failed with "
            f"{len(violations)} violation groups:\n{details}"
        )


def validate_hourly_weather(
    df: pd.DataFrame,
    start_date: date,
    end_date: date,
    timezone: str,
) -> None:
    """Validate hourly weather structure and measurement integrity.

    The supplied dates represent the inclusive download period.

    Raises:
        WeatherValidationError: If structural or numerical validation fails.
    """
    validate_weather_structure(
        df=df,
        start_date=start_date,
        end_date=end_date,
        timezone=timezone,
    )

    validate_weather_values(df)
