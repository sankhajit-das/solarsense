"""Historical atmospheric particulate ingestion using Open-Meteo."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from solarsense.config.locations import LocationMeta
from solarsense.ingestion.pipeline import (
    iter_date_chunks,
    write_parquet_atomic,
)
from solarsense.ingestion.weather import create_weather_session

AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

DEFAULT_CACHE_DIR = Path("data/cache/air_quality")

AIR_QUALITY_COLUMNS = {
    "pm2_5": "pm25_ug_m3",
    "pm10": "pm10_ug_m3",
}


def validate_air_quality(
    df: pd.DataFrame,
    start_date: date,
    end_date: date,
    timezone: str,
) -> None:
    """Validate hourly particulate concentrations."""
    if start_date > end_date:
        raise ValueError("Invalid air quality date range.")

    if df.empty:
        raise ValueError("Air quality dataset is empty.")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Air quality requires a DatetimeIndex.")

    if df.index.tz is None or str(df.index.tz) != timezone:
        raise ValueError("Invalid air quality timezone.")

    if not df.columns.is_unique:
        raise ValueError("Duplicate air quality columns.")

    if df.index.has_duplicates:
        raise ValueError("Duplicate air quality timestamps.")

    if not df.index.is_monotonic_increasing:
        raise ValueError("Air quality timestamps are not ordered.")

    expected = pd.date_range(
        start=start_date,
        end=end_date + timedelta(days=1),
        freq="h",
        inclusive="left",
        tz=timezone,
    )

    if (
        len(df) != len(expected)
        or not expected.difference(df.index).empty
        or not df.index.difference(expected).empty
    ):
        raise ValueError("Incomplete air quality timestamp coverage.")

    for column in AIR_QUALITY_COLUMNS.values():
        if column not in df.columns:
            raise ValueError(f"Missing air quality column: {column}")

        values = df[column].to_numpy(
            dtype=float,
            na_value=np.nan,
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Missing or non-finite measurements in {column}: "
                f"{int((~np.isfinite(values)).sum())}"
            )

        if (values < 0).any():
            raise ValueError(f"Negative particulate concentrations in {column}.")


def fetch_air_quality(
    location: LocationMeta,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Download CAMS global hourly particulate concentrations."""
    if start_date > end_date:
        raise ValueError("Invalid air quality date range.")

    params = {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ",".join(AIR_QUALITY_COLUMNS),
        "domains": "cams_global",
        "timezone": location.timezone,
    }

    with create_weather_session() as session:
        response = session.get(
            AIR_QUALITY_URL,
            params=params,
            timeout=(10, 90),
        )

    if not response.ok:
        raise RuntimeError(
            f"Air quality API failed with HTTP "
            f"{response.status_code}: {response.text[:500]}"
        )

    payload = response.json()

    hourly = payload.get("hourly")

    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ValueError("Air quality API returned invalid hourly data.")

    df = pd.DataFrame(hourly)

    df = df.rename(
        columns={
            "time": "timestamp",
            **AIR_QUALITY_COLUMNS,
        }
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="raise",
    )

    df = df.set_index("timestamp")

    df.index = df.index.tz_localize(location.timezone)

    validate_air_quality(
        df,
        start_date,
        end_date,
        location.timezone,
    )

    df.index = df.index.as_unit("ms")

    return df


def load_air_quality(
    location: LocationMeta,
    start_date: date,
    end_date: date,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    chunk_days: int = 30,
) -> pd.DataFrame:
    """Load validated particulate data using a Parquet cache."""
    chunks = []

    timezone_key = location.timezone.replace("/", "-")

    for chunk_start, chunk_end in iter_date_chunks(
        start_date,
        end_date,
        chunk_days,
    ):
        filename = (
            f"{location.latitude}_{location.longitude}_"
            f"{timezone_key}_{chunk_start}_{chunk_end}.parquet"
        )

        path = cache_dir / "v1" / "cams_global" / location.key / filename

        use_cache = path.exists() and not refresh

        if use_cache:
            print(f"Air quality cache: {chunk_start} -> {chunk_end}")

            chunk = pd.read_parquet(path)

        else:
            print(f"Downloading PM data: {chunk_start} -> {chunk_end}")

            chunk = fetch_air_quality(
                location,
                chunk_start,
                chunk_end,
            )

        validate_air_quality(
            chunk,
            chunk_start,
            chunk_end,
            location.timezone,
        )

        chunk.index = chunk.index.as_unit("ms")

        if not use_cache:
            write_parquet_atomic(chunk, path)

        chunks.append(chunk)

    result = pd.concat(chunks)

    validate_air_quality(
        result,
        start_date,
        end_date,
        location.timezone,
    )

    return result
