"""Offline tests for environmental weather validation."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from solarsense.processing.validation import (
    REQUIRED_WEATHER_COLUMNS,
    WeatherValidationError,
    validate_hourly_weather,
)

DAY = date(2024, 6, 1)
TZ = "Asia/Kolkata"


@pytest.fixture
def weather() -> pd.DataFrame:
    index = pd.date_range(
        start=DAY,
        periods=24,
        freq="h",
        tz=TZ,
        name="timestamp",
    )

    return pd.DataFrame(
        {
            "temp_c": 32.0,
            "rh_pct": 50.0,
            "wind_speed_ms": 3.0,
            "wind_dir_deg": 180.0,
            "precip_mm": 0.0,
            "cloud_pct": 25.0,
            "ghi_wm2": 500.0,
            "dni_wm2": 600.0,
            "dhi_wm2": 100.0,
        },
        index=index,
    )


def validate(df: pd.DataFrame) -> None:
    validate_hourly_weather(df, DAY, DAY, TZ)


def test_valid_weather(weather):
    validate(weather)


def test_empty_weather(weather):
    with pytest.raises(WeatherValidationError, match="empty"):
        validate(weather.iloc[:0])


@pytest.mark.parametrize("column", REQUIRED_WEATHER_COLUMNS)
def test_missing_columns(weather, column):
    with pytest.raises(WeatherValidationError, match="Missing required"):
        validate(weather.drop(columns=column))


def test_duplicate_columns(weather):
    df = pd.concat([weather, weather[["temp_c"]]], axis=1)

    with pytest.raises(WeatherValidationError, match="Duplicate column"):
        validate(df)


def test_missing_timestamp(weather):
    with pytest.raises(WeatherValidationError, match="coverage mismatch"):
        validate(weather.drop(weather.index[5]))


def test_duplicate_timestamp(weather):
    df = pd.concat([weather, weather.iloc[[5]]])

    with pytest.raises(WeatherValidationError, match="duplicate"):
        validate(df)


def test_reversed_timestamp(weather):
    with pytest.raises(WeatherValidationError, match="chronologically"):
        validate(weather.iloc[::-1])


def test_naive_timezone(weather):
    weather.index = weather.index.tz_localize(None)

    with pytest.raises(WeatherValidationError, match="timezone-aware"):
        validate(weather)


def test_wrong_timezone(weather):
    weather.index = weather.index.tz_convert("UTC")

    with pytest.raises(WeatherValidationError, match="Expected timezone"):
        validate(weather)


def test_non_datetime_index(weather):
    with pytest.raises(WeatherValidationError, match="DatetimeIndex"):
        validate(weather.reset_index(drop=True))


def test_off_grid_timestamp(weather):
    timestamps = list(weather.index)
    timestamps[5] += pd.Timedelta(minutes=30)
    weather.index = pd.DatetimeIndex(timestamps)

    with pytest.raises(WeatherValidationError, match="coverage mismatch"):
        validate(weather)


@pytest.mark.parametrize("value", ["invalid", True, 1 + 2j])
def test_invalid_numeric_type(weather, value):
    weather["temp_c"] = value

    with pytest.raises(WeatherValidationError, match="numeric"):
        validate(weather)


@pytest.mark.parametrize("column", REQUIRED_WEATHER_COLUMNS)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_values(weather, column, value):
    weather.loc[weather.index[5], column] = value

    with pytest.raises(WeatherValidationError, match=column):
        validate(weather)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("temp_c", -300.0),
        ("rh_pct", -1.0),
        ("rh_pct", 101.0),
        ("wind_speed_ms", -1.0),
        ("wind_dir_deg", -1.0),
        ("wind_dir_deg", 361.0),
        ("precip_mm", -1.0),
        ("cloud_pct", -1.0),
        ("cloud_pct", 101.0),
        ("ghi_wm2", -1.0),
        ("dni_wm2", -1.0),
        ("dhi_wm2", -1.0),
    ],
)
def test_invalid_physical_bounds(weather, column, value):
    weather.loc[weather.index[3], column] = value

    with pytest.raises(WeatherValidationError, match=column):
        validate(weather)


def test_multiple_violations(weather):
    weather.loc[weather.index[1], "temp_c"] = np.nan
    weather.loc[weather.index[2], "ghi_wm2"] = -10.0
    weather.loc[weather.index[3], "rh_pct"] = 150.0

    with pytest.raises(WeatherValidationError) as error:
        validate(weather)

    message = str(error.value)

    assert "temp_c" in message
    assert "ghi_wm2" in message
    assert "rh_pct" in message


def test_valid_boundary_values(weather):
    weather["rh_pct"] = 100.0
    weather["wind_dir_deg"] = 360.0
    weather["cloud_pct"] = 0.0
    weather["ghi_wm2"] = 0.0

    validate(weather)


def test_invalid_date_range(weather):
    with pytest.raises(WeatherValidationError, match="Start date"):
        validate_hourly_weather(
            weather,
            date(2024, 6, 2),
            DAY,
            TZ,
        )


def test_validation_does_not_modify_input(weather):
    original = weather.copy(deep=True)

    validate(weather)

    pd.testing.assert_frame_equal(weather, original)
