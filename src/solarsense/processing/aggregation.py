"""Aggregate hourly weather observations into daily engineering metrics."""

from datetime import date, timedelta

import pandas as pd


def calculate_daily_metrics(
    df: pd.DataFrame,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Aggregate hourly weather data into daily engineering metrics.

    Both start_date and end_date are inclusive.

    Radiation and precipitation represent preceding hourly intervals.
    Meteorological observations use their recorded local timestamps.

    The input must contain timezone-aware hourly observations through
    midnight immediately following end_date.

    Only fixed 24-hour local calendar days are currently supported.
    """
    if start_date > end_date:
        raise ValueError("Start date cannot be after end date.")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Weather data must have a DatetimeIndex.")

    if df.index.tz is None:
        raise ValueError("Weather timestamps must be timezone-aware.")

    if df.index.has_duplicates:
        raise ValueError("Duplicate timestamps detected.")

    required_columns = {
        "ghi_wm2",
        "precip_mm",
        "temp_c",
        "rh_pct",
        "wind_speed_ms",
        "cloud_pct",
    }

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required weather columns: {sorted(missing_columns)}")

    timezone = df.index.tz

    # Include midnight following the last analysis day.
    boundary_date = end_date + timedelta(days=1)

    expected_index = pd.date_range(
        start=start_date,
        end=boundary_date,
        freq="h",
        tz=timezone,
    )

    expected_days = pd.date_range(
        start=start_date,
        end=end_date,
        freq="D",
        tz=timezone,
        name="timestamp",
    )

    # Verify that every required hourly timestamp is available.
    missing_timestamps = expected_index.difference(df.index)

    if not missing_timestamps.empty:
        raise ValueError(
            f"Missing {len(missing_timestamps)} required hourly timestamps."
        )

    required = df.loc[expected_index]

    # Radiation and rainfall are interval-ending measurements.
    intervals = required.iloc[1:].copy()

    # Shift interval endpoints to their corresponding start times.
    intervals.index = intervals.index - pd.Timedelta(hours=1)

    # Instantaneous observations retain their original timestamps.
    observations = required.iloc[:-1]

    interval_groups = intervals.groupby(intervals.index.normalize())

    observation_groups = observations.groupby(observations.index.normalize())

    daily_counts = interval_groups.size()

    if not daily_counts.index.equals(expected_days):
        raise ValueError("Aggregated dates do not match the expected analysis period.")

    incomplete_days = daily_counts[daily_counts != 24]

    if not incomplete_days.empty:
        raise ValueError(
            f"Detected {len(incomplete_days)} days without exactly 24 hourly intervals."
        )

    daily = pd.DataFrame(index=expected_days)

    # Hourly mean irradiance (W/m²) -> daily irradiation (kWh/m²).
    daily["ghi_kwh_m2"] = interval_groups["ghi_wm2"].sum(min_count=24) / 1000

    # Daily accumulated precipitation in millimetres.
    daily["precipitation_mm"] = interval_groups["precip_mm"].sum(min_count=24)

    # Daily meteorological statistics.
    daily["avg_temperature_c"] = observation_groups["temp_c"].mean()

    daily["max_temperature_c"] = observation_groups["temp_c"].max()

    daily["avg_humidity_pct"] = observation_groups["rh_pct"].mean()

    daily["avg_wind_speed_ms"] = observation_groups["wind_speed_ms"].mean()

    daily["avg_cloud_pct"] = observation_groups["cloud_pct"].mean()

    return daily
