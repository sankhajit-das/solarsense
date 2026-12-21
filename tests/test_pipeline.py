"""Offline tests for chunking, caching and weather ingestion."""

from datetime import date, timedelta
from unittest.mock import patch

import pandas as pd
import pytest

from solarsense.config.locations import get_location
from solarsense.ingestion.pipeline import (
    iter_date_chunks,
    load_weather,
)
from solarsense.processing.validation import WeatherValidationError


def fake_weather(location, start_date, end_date):
    """Generate deterministic synthetic hourly weather."""
    index = pd.date_range(
        start=start_date,
        end=end_date + timedelta(days=1),
        freq="h",
        inclusive="left",
        tz=location.timezone,
        name="timestamp",
    )

    return pd.DataFrame(
        {
            "temp_c": 30.0,
            "rh_pct": 50.0,
            "wind_speed_ms": 3.0,
            "wind_dir_deg": 180.0,
            "precip_mm": 0.0,
            "cloud_pct": 20.0,
            "ghi_wm2": 200.0,
            "dni_wm2": 250.0,
            "dhi_wm2": 50.0,
        },
        index=index,
    )


def test_chunk_generation():
    chunks = list(
        iter_date_chunks(
            date(2024, 1, 1),
            date(2024, 1, 10),
            chunk_days=3,
        )
    )

    assert len(chunks) == 4
    assert chunks[0] == (date(2024, 1, 1), date(2024, 1, 3))
    assert chunks[-1] == (date(2024, 1, 10), date(2024, 1, 10))

    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert current[0] == previous[1] + timedelta(days=1)


def test_single_day_chunk():
    day = date(2024, 1, 1)

    assert list(iter_date_chunks(day, day)) == [(day, day)]


def test_invalid_chunk_size():
    with pytest.raises(ValueError, match="positive"):
        list(
            iter_date_chunks(
                date(2024, 1, 1),
                date(2024, 1, 2),
                chunk_days=0,
            )
        )


def test_invalid_date_range():
    with pytest.raises(ValueError, match="Start date"):
        list(
            iter_date_chunks(
                date(2024, 1, 2),
                date(2024, 1, 1),
            )
        )


@patch("solarsense.ingestion.pipeline.fetch_hourly_weather")
def test_download_and_cache(mock_fetch, tmp_path):
    mock_fetch.side_effect = fake_weather

    location = get_location("bhadla")

    start = date(2024, 1, 1)
    end = date(2024, 1, 10)

    first = load_weather(
        location,
        start,
        end,
        cache_dir=tmp_path,
        chunk_days=5,
    )

    assert len(first) == 240
    assert mock_fetch.call_count == 2

    second = load_weather(
        location,
        start,
        end,
        cache_dir=tmp_path,
        chunk_days=5,
    )

    assert mock_fetch.call_count == 2

    pd.testing.assert_frame_equal(first, second, check_freq=False)


@patch("solarsense.ingestion.pipeline.fetch_hourly_weather")
def test_refresh_cache(mock_fetch, tmp_path):
    mock_fetch.side_effect = fake_weather

    location = get_location("bhadla")
    day = date(2024, 1, 1)

    load_weather(location, day, day, cache_dir=tmp_path)

    load_weather(
        location,
        day,
        day,
        cache_dir=tmp_path,
        refresh=True,
    )

    assert mock_fetch.call_count == 2


@patch("solarsense.ingestion.pipeline.fetch_hourly_weather")
def test_leap_year_download(mock_fetch, tmp_path):
    mock_fetch.side_effect = fake_weather

    df = load_weather(
        get_location("bhadla"),
        date(2024, 1, 1),
        date(2024, 12, 31),
        cache_dir=tmp_path,
    )

    assert len(df) == 8784
    assert mock_fetch.call_count == 5
    assert df.index.is_unique


@patch("solarsense.ingestion.pipeline.fetch_hourly_weather")
def test_invalid_download_is_not_cached(mock_fetch, tmp_path):
    location = get_location("bhadla")
    day = date(2024, 1, 1)

    invalid = fake_weather(location, day, day)
    invalid.loc[invalid.index[1], "ghi_wm2"] = -100.0

    mock_fetch.return_value = invalid

    with pytest.raises(WeatherValidationError):
        load_weather(location, day, day, cache_dir=tmp_path)

    assert not list(tmp_path.rglob("*.parquet"))


@patch("solarsense.ingestion.pipeline.fetch_hourly_weather")
def test_invalid_cached_values_are_rejected(mock_fetch, tmp_path):
    mock_fetch.side_effect = fake_weather

    location = get_location("bhadla")
    day = date(2024, 1, 1)

    load_weather(location, day, day, cache_dir=tmp_path)

    cache_file = next(tmp_path.rglob("*.parquet"))

    corrupted = pd.read_parquet(cache_file)
    corrupted.loc[corrupted.index[0], "rh_pct"] = 150.0
    corrupted.to_parquet(cache_file)

    with pytest.raises(WeatherValidationError):
        load_weather(location, day, day, cache_dir=tmp_path)

    assert mock_fetch.call_count == 1
