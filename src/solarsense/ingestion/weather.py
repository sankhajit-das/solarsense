"""Historical weather ingestion using the Open-Meteo Archive API."""

from datetime import date

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from solarsense.config.locations import LocationMeta
from solarsense.processing.validation import validate_hourly_weather

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

WEATHER_VARIABLES = {
    "temperature_2m": "temp_c",
    "relative_humidity_2m": "rh_pct",
    "wind_speed_10m": "wind_speed_ms",
    "wind_direction_10m": "wind_dir_deg",
    "precipitation": "precip_mm",
    "cloud_cover": "cloud_pct",
    "shortwave_radiation": "ghi_wm2",
    "direct_normal_irradiance": "dni_wm2",
    "diffuse_radiation": "dhi_wm2",
}


def create_weather_session() -> requests.Session:
    """Create an HTTP session with bounded retries."""
    retry = Retry(
        total=4,
        connect=4,
        read=4,
        status=4,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
        raise_on_status=False,
    )

    adapter = HTTPAdapter(max_retries=retry)

    session = requests.Session()
    session.mount("https://", adapter)

    return session


def fetch_hourly_weather(
    location: LocationMeta,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Download and validate hourly historical weather."""
    if start_date > end_date:
        raise ValueError("Start date cannot be after end date.")

    params = {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ",".join(WEATHER_VARIABLES),
        "timezone": location.timezone,
        "wind_speed_unit": "ms",
    }

    with create_weather_session() as session:
        response = session.get(
            ARCHIVE_URL,
            params=params,
            timeout=(10, 90),
        )

    if not response.ok:
        raise RuntimeError(
            f"Weather API failed with HTTP {response.status_code}: "
            f"{response.text[:500]}"
        )

    payload = response.json()

    hourly = payload.get("hourly")

    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ValueError("Weather API returned invalid hourly data.")

    df = pd.DataFrame(hourly)

    df = df.rename(
        columns={
            "time": "timestamp",
            **WEATHER_VARIABLES,
        }
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="raise",
    )

    df = df.set_index("timestamp")

    df.index = df.index.tz_localize(location.timezone)

    validate_hourly_weather(
        df=df,
        start_date=start_date,
        end_date=end_date,
        timezone=location.timezone,
    )

    return df
