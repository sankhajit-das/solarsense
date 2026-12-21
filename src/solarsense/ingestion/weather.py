"""Historical weather data ingestion from the Open-Meteo archive API."""

from dataclasses import dataclass
from datetime import date

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

REQUEST_TIMEOUT_SECONDS = 60

HOURLY_VARIABLES: list[str] = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "cloud_cover",
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
]

COLUMN_RENAMES: dict[str, str] = {
    "time": "timestamp",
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


@dataclass(frozen=True)
class Location:
    """A geographical location for weather data collection.

    Timestamps in fetched data are interpreted in the location's
    local timezone.
    """

    name: str
    latitude: float
    longitude: float
    timezone: str = "Asia/Kolkata"


BHADLA = Location(name="bhadla", latitude=27.54, longitude=71.92)


def fetch_hourly_weather(
    location: Location,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Fetch hourly historical weather for a location and date range.

    Returns a DataFrame indexed by local-time timestamps with
    unit-suffixed column names.
    """

    if start_date > end_date:
        raise ValueError("start_date must not be after end_date.")

    params = {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ",".join(HOURLY_VARIABLES),
        "wind_speed_unit": "ms",
        "timezone": location.timezone,
    }

    response = requests.get(
        ARCHIVE_URL,
        params=params,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )

    if not response.ok:
        raise RuntimeError(_describe_http_failure(response))

    payload = response.json()

    if "hourly" not in payload:
        raise ValueError(
            f"Open-Meteo response did not contain hourly data: {payload!r}"
        )

    frame = pd.DataFrame(payload["hourly"])
    frame = frame.rename(columns=COLUMN_RENAMES)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])

    return frame.set_index("timestamp")


def _describe_http_failure(response: requests.Response) -> str:
    """Build a readable error message from a failed API response."""

    detail = ""

    try:
        body = response.json()
        detail = str(body.get("reason", ""))
    except ValueError:
        detail = response.text[:200]

    return (
        f"Open-Meteo request failed with HTTP {response.status_code}. Detail: {detail}"
    )
