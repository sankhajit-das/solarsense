"""Regression tests for daily weather aggregation."""

from datetime import date, timedelta

import pandas as pd
import pytest

from solarsense.processing.aggregation import calculate_daily_metrics

TIMEZONE = "Asia/Kolkata"


def make_hourly_weather(
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Create deterministic hourly weather data for offline testing."""
    index = pd.date_range(
        start=start_date,
        end=end_date + timedelta(days=1),
        freq="h",
        tz=TIMEZONE,
        name="timestamp",
    )

    return pd.DataFrame(
        {
            "ghi_wm2": 200.0,
            "precip_mm": 0.0,
            "temp_c": 30.0,
            "rh_pct": 50.0,
            "wind_speed_ms": 3.0,
            "cloud_pct": 20.0,
        },
        index=index,
    )


def test_single_day_aggregation() -> None:
    """A complete day must produce exactly one daily record."""
    day = date(2024, 1, 1)

    df = make_hourly_weather(day, day)

    daily = calculate_daily_metrics(df, day, day)

    assert len(daily) == 1
    assert daily.index[0].date() == day

    assert daily["ghi_kwh_m2"].iloc[0] == pytest.approx(4.8)
    assert daily["precipitation_mm"].iloc[0] == pytest.approx(0.0)
    assert daily["avg_temperature_c"].iloc[0] == pytest.approx(30.0)
    assert daily["max_temperature_c"].iloc[0] == pytest.approx(30.0)
    assert daily["avg_humidity_pct"].iloc[0] == pytest.approx(50.0)
    assert daily["avg_wind_speed_ms"].iloc[0] == pytest.approx(3.0)
    assert daily["avg_cloud_pct"].iloc[0] == pytest.approx(20.0)


def test_leap_year_has_366_days() -> None:
    """Leap-year aggregation must not create extra boundary days."""
    start = date(2024, 1, 1)
    end = date(2024, 12, 31)

    df = make_hourly_weather(start, end)

    daily = calculate_daily_metrics(df, start, end)

    assert len(daily) == 366
    assert daily.index.min().date() == start
    assert daily.index.max().date() == end
    assert daily.index.is_unique
    assert daily.index.is_monotonic_increasing
    assert not daily.isna().any().any()


def test_non_leap_year_has_365_days() -> None:
    """A normal calendar year must produce 365 daily records."""
    start = date(2023, 1, 1)
    end = date(2023, 12, 31)

    df = make_hourly_weather(start, end)

    daily = calculate_daily_metrics(df, start, end)

    assert len(daily) == 365


def test_february_leap_day_is_preserved() -> None:
    """February 29 must be present during a leap year."""
    start = date(2024, 2, 28)
    end = date(2024, 3, 1)

    df = make_hourly_weather(start, end)

    daily = calculate_daily_metrics(df, start, end)

    assert len(daily) == 3

    leap_day = pd.Timestamp("2024-02-29", tz=TIMEZONE)

    assert leap_day in daily.index


def test_midnight_rainfall_belongs_to_previous_day() -> None:
    """Rainfall ending at midnight belongs to the preceding day."""
    start = date(2024, 1, 1)
    end = date(2024, 1, 2)

    df = make_hourly_weather(start, end)

    midnight = pd.Timestamp("2024-01-02 00:00", tz=TIMEZONE)

    df.loc[midnight, "precip_mm"] = 12.5

    daily = calculate_daily_metrics(df, start, end)

    assert daily["precipitation_mm"].iloc[0] == pytest.approx(12.5)
    assert daily["precipitation_mm"].iloc[1] == pytest.approx(0.0)


def test_final_midnight_irradiation_is_included() -> None:
    """The final interval must be included in the analysis period."""
    day = date(2024, 12, 31)

    df = make_hourly_weather(day, day)

    df["ghi_wm2"] = 0.0

    final_midnight = pd.Timestamp("2025-01-01 00:00", tz=TIMEZONE)

    df.loc[final_midnight, "ghi_wm2"] = 500.0

    daily = calculate_daily_metrics(df, day, day)

    assert daily["ghi_kwh_m2"].iloc[0] == pytest.approx(0.5)


def test_initial_midnight_interval_is_excluded() -> None:
    """The first midnight interval belongs to the previous day."""
    day = date(2024, 1, 1)

    df = make_hourly_weather(day, day)

    df["ghi_wm2"] = 0.0

    df.iloc[0, df.columns.get_loc("ghi_wm2")] = 900.0

    daily = calculate_daily_metrics(df, day, day)

    assert daily["ghi_kwh_m2"].iloc[0] == pytest.approx(0.0)


def test_temperature_uses_recorded_timestamp() -> None:
    """Instantaneous temperature must not shift to the previous day."""
    start = date(2024, 1, 1)
    end = date(2024, 1, 2)

    df = make_hourly_weather(start, end)

    midnight = pd.Timestamp("2024-01-02 00:00", tz=TIMEZONE)

    df.loc[midnight, "temp_c"] = 48.0

    daily = calculate_daily_metrics(df, start, end)

    assert daily["max_temperature_c"].iloc[0] == pytest.approx(30.0)
    assert daily["max_temperature_c"].iloc[1] == pytest.approx(48.0)


def test_missing_timestamp_is_rejected() -> None:
    """Missing required hourly timestamps must raise an error."""
    day = date(2024, 1, 1)

    df = make_hourly_weather(day, day)

    df = df.drop(df.index[12])

    with pytest.raises(ValueError, match="required hourly timestamps"):
        calculate_daily_metrics(df, day, day)


def test_missing_final_midnight_is_rejected() -> None:
    """Aggregation requires the final midnight observation."""
    day = date(2024, 1, 1)

    df = make_hourly_weather(day, day)

    df = df.iloc[:-1]

    with pytest.raises(ValueError, match="required hourly timestamps"):
        calculate_daily_metrics(df, day, day)


def test_duplicate_timestamp_is_rejected() -> None:
    """Duplicate observations must not be counted twice."""
    day = date(2024, 1, 1)

    df = make_hourly_weather(day, day)

    df = pd.concat([df, df.iloc[[5]]])

    with pytest.raises(ValueError, match="Duplicate timestamps"):
        calculate_daily_metrics(df, day, day)


def test_missing_irradiance_is_not_silently_ignored() -> None:
    """Incomplete irradiation measurements must produce a missing total."""
    day = date(2024, 1, 1)

    df = make_hourly_weather(day, day)

    df.loc[df.index[12], "ghi_wm2"] = float("nan")

    daily = calculate_daily_metrics(df, day, day)

    assert pd.isna(daily["ghi_kwh_m2"].iloc[0])


def test_missing_rainfall_is_not_silently_ignored() -> None:
    """Incomplete precipitation measurements must produce a missing total."""
    day = date(2024, 1, 1)

    df = make_hourly_weather(day, day)

    df.loc[df.index[12], "precip_mm"] = float("nan")

    daily = calculate_daily_metrics(df, day, day)

    assert pd.isna(daily["precipitation_mm"].iloc[0])


def test_timezone_naive_data_is_rejected() -> None:
    """Weather data must contain an explicit timezone."""
    day = date(2024, 1, 1)

    df = make_hourly_weather(day, day)

    df.index = df.index.tz_localize(None)

    with pytest.raises(ValueError, match="timezone-aware"):
        calculate_daily_metrics(df, day, day)


def test_invalid_date_range_is_rejected() -> None:
    """The start date cannot occur after the end date."""
    day = date(2024, 1, 1)

    df = make_hourly_weather(day, day)

    with pytest.raises(ValueError, match="Start date"):
        calculate_daily_metrics(
            df,
            date(2024, 1, 2),
            date(2024, 1, 1),
        )


def test_missing_required_column_is_rejected() -> None:
    """The aggregation function requires all engineering input columns."""
    day = date(2024, 1, 1)

    df = make_hourly_weather(day, day)

    df = df.drop(columns="ghi_wm2")

    with pytest.raises(ValueError, match="Missing required weather columns"):
        calculate_daily_metrics(df, day, day)


def test_input_dataframe_is_not_modified() -> None:
    """Aggregation must not modify the original hourly dataset."""
    day = date(2024, 1, 1)

    df = make_hourly_weather(day, day)

    original = df.copy(deep=True)

    calculate_daily_metrics(df, day, day)

    pd.testing.assert_frame_equal(df, original)


def test_annual_irradiation_is_conserved() -> None:
    """Daily aggregation must preserve total hourly irradiation."""
    start = date(2024, 1, 1)
    end = date(2024, 12, 31)

    df = make_hourly_weather(start, end)

    daily = calculate_daily_metrics(df, start, end)

    expected_irradiation = 200.0 * 8784 / 1000

    actual_irradiation = daily["ghi_kwh_m2"].sum()

    assert actual_irradiation == pytest.approx(expected_irradiation)
