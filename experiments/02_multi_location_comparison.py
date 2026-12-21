"""Compare historical weather conditions across configured study locations."""

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from solarsense.config.locations import (
    LocationMeta,
    load_location_registry,
)
from solarsense.ingestion.weather import fetch_hourly_weather
from solarsense.processing.aggregation import calculate_daily_metrics

START_DATE = date(2024, 6, 1)
END_DATE = date(2024, 6, 7)

CACHE_DIR = Path("data/raw/location_comparison")


def load_site_weather(location: LocationMeta) -> pd.DataFrame:
    """Load cached weather or download it for the study period."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    filename = (
        f"{location.key}_"
        f"{location.latitude:.6f}_"
        f"{location.longitude:.6f}_"
        f"{START_DATE}_{END_DATE}.csv"
    )

    cache_file = CACHE_DIR / filename

    if cache_file.exists():
        print(f"Loading cached data: {location.key}")

        df = pd.read_csv(
            cache_file,
            index_col="timestamp",
            parse_dates=["timestamp"],
        )

    else:
        print(f"Downloading weather: {location.key}")

        df = fetch_hourly_weather(
            location=location,
            start_date=START_DATE,
            end_date=END_DATE + timedelta(days=1),
        )

        df.to_csv(cache_file)

    if df.index.tz is None:
        df.index = df.index.tz_localize(location.timezone)
    else:
        df.index = df.index.tz_convert(location.timezone)

    return df.sort_index()


def summarize_location(location: LocationMeta) -> dict[str, str | float]:
    """Calculate comparable weekly engineering metrics for one site."""
    df = load_site_weather(location)

    daily = calculate_daily_metrics(
        df=df,
        start_date=START_DATE,
        end_date=END_DATE,
    )

    expected_days = (END_DATE - START_DATE).days + 1

    if len(daily) != expected_days:
        raise ValueError(f"Unexpected number of daily records for {location.key}.")

    if daily.isna().any().any():
        raise ValueError(f"Incomplete daily weather metrics for {location.key}.")

    return {
        "location": location.key,
        "avg_ghi_kwh_m2": daily["ghi_kwh_m2"].mean(),
        "avg_temp_c": daily["avg_temperature_c"].mean(),
        "max_temp_c": daily["max_temperature_c"].max(),
        "avg_rh_pct": daily["avg_humidity_pct"].mean(),
        "avg_wind_ms": daily["avg_wind_speed_ms"].mean(),
        "total_rain_mm": daily["precipitation_mm"].sum(),
        "avg_cloud_pct": daily["avg_cloud_pct"].mean(),
    }


def main() -> None:
    """Run the multi-location historical weather comparison."""
    locations = load_location_registry()

    print("=" * 100)
    print("SOLARSENSE — MULTI-LOCATION WEATHER COMPARISON")
    print("=" * 100)

    print(f"Start date : {START_DATE}")
    print(f"End date   : {END_DATE}")
    print(f"Locations  : {len(locations)}")

    print("-" * 100)

    results = []

    for location in locations.values():
        summary = summarize_location(location)
        results.append(summary)

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by="avg_ghi_kwh_m2",
        ascending=False,
    ).reset_index(drop=True)

    print("\n" + "=" * 100)
    print("WEEKLY WEATHER COMPARISON")
    print("=" * 100)

    print(comparison.round(2).to_string(index=False))

    print("\n" + "=" * 100)
    print("HIGHLIGHTS")
    print("=" * 100)

    highest_ghi = comparison.loc[comparison["avg_ghi_kwh_m2"].idxmax()]

    highest_temp = comparison.loc[comparison["max_temp_c"].idxmax()]

    highest_rain = comparison.loc[comparison["total_rain_mm"].idxmax()]

    print(
        f"Highest mean daily irradiation : "
        f"{highest_ghi['location']} "
        f"({highest_ghi['avg_ghi_kwh_m2']:.2f} kWh/m²/day)"
    )

    print(
        f"Highest maximum temperature    : "
        f"{highest_temp['location']} "
        f"({highest_temp['max_temp_c']:.2f} °C)"
    )

    print(
        f"Highest total precipitation    : "
        f"{highest_rain['location']} "
        f"({highest_rain['total_rain_mm']:.2f} mm)"
    )

    print("=" * 100)


if __name__ == "__main__":
    main()
