"""Chunked weather ingestion with validated local Parquet caching."""

from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from solarsense.config.locations import LocationMeta
from solarsense.ingestion.weather import fetch_hourly_weather
from solarsense.processing.validation import validate_hourly_weather

DEFAULT_CACHE_DIR = Path("data/cache/weather")
CACHE_VERSION = "v1"


def iter_date_chunks(
    start_date: date,
    end_date: date,
    chunk_days: int = 90,
) -> Iterator[tuple[date, date]]:
    """Split an inclusive date range into consecutive chunks."""
    if start_date > end_date:
        raise ValueError("Start date cannot be after end date.")

    if chunk_days < 1:
        raise ValueError("Chunk size must be positive.")

    current = start_date

    while current <= end_date:
        chunk_end = min(
            current + timedelta(days=chunk_days - 1),
            end_date,
        )

        yield current, chunk_end

        current = chunk_end + timedelta(days=1)


def get_cache_path(
    location: LocationMeta,
    start_date: date,
    end_date: date,
    cache_dir: Path,
) -> Path:
    """Generate a location- and date-specific cache path."""
    timezone = location.timezone.replace("/", "-")

    filename = (
        f"{location.latitude}_{location.longitude}_"
        f"{timezone}_{start_date}_{end_date}.parquet"
    )

    return cache_dir / CACHE_VERSION / location.key / filename


def write_parquet_atomic(
    df: pd.DataFrame,
    destination: Path,
) -> None:
    """Avoid partially written cache files."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(
        dir=destination.parent,
        suffix=".parquet",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)

    try:
        df.to_parquet(
            temporary_path,
            engine="pyarrow",
            compression="zstd",
            index=True,
        )

        temporary_path.replace(destination)

    finally:
        temporary_path.unlink(missing_ok=True)


def load_weather(
    location: LocationMeta,
    start_date: date,
    end_date: date,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    chunk_days: int = 90,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load validated weather from cache or the historical API."""
    chunks: list[pd.DataFrame] = []

    for chunk_start, chunk_end in iter_date_chunks(
        start_date,
        end_date,
        chunk_days,
    ):
        cache_path = get_cache_path(
            location,
            chunk_start,
            chunk_end,
            cache_dir,
        )

        use_cache = cache_path.exists() and not refresh

        if use_cache:
            print(f"Cache hit: {chunk_start} -> {chunk_end}")

            chunk = pd.read_parquet(cache_path)

        else:
            print(f"Downloading: {chunk_start} -> {chunk_end}")

            chunk = fetch_hourly_weather(
                location=location,
                start_date=chunk_start,
                end_date=chunk_end,
            )

        # Validate before converting timestamp precision.
        validate_hourly_weather(
            df=chunk,
            start_date=chunk_start,
            end_date=chunk_end,
            timezone=location.timezone,
        )

        # Standardize timestamp precision for Parquet compatibility.
        chunk.index = chunk.index.as_unit("ms")

        if not use_cache:
            write_parquet_atomic(chunk, cache_path)

        chunks.append(chunk)

    # Combine all validated chunks.
    weather = pd.concat(chunks)

    # Validate the complete requested period.
    validate_hourly_weather(
        df=weather,
        start_date=start_date,
        end_date=end_date,
        timezone=location.timezone,
    )

    return weather
