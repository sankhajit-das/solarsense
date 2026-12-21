"""Location configuration models and YAML registry loader."""

from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml


@dataclass(frozen=True)
class LocationMeta:
    """Immutable metadata and geographical coordinates for a study site."""

    key: str
    name: str
    state: str
    latitude: float
    longitude: float
    timezone: str
    climate_zone: str
    notes: str

    def __post_init__(self) -> None:
        """Validate physical and geographical bounds."""
        if not (-90.0 <= self.latitude <= 90.0):
            raise ValueError(f"Latitude {self.latitude} out of valid range [-90, 90].")

        if not (-180.0 <= self.longitude <= 180.0):
            raise ValueError(
                f"Longitude {self.longitude} out of valid range [-180, 180]."
            )

        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError) as err:
            raise ValueError(f"Invalid IANA timezone '{self.timezone}': {err}") from err


def load_location_registry(
    config_path: Path | str = "configs/locations.yaml",
) -> dict[str, LocationMeta]:
    """Load and validate all study sites defined in the YAML configuration.

    Returns a dictionary mapping location keys (e.g. 'bhadla') to LocationMeta.
    """
    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Location configuration file not found at: {path.resolve()}"
        )

    with path.open("r", encoding="utf-8") as file:
        try:
            raw_data = yaml.safe_load(file)
        except yaml.YAMLError as err:
            raise ValueError(
                f"Failed to parse location YAML configuration: {err}"
            ) from err

    if not isinstance(raw_data, dict) or "locations" not in raw_data:
        raise ValueError(
            "Invalid configuration format: missing top-level 'locations' key."
        )

    locations_dict: dict[str, LocationMeta] = {}

    for key, attrs in raw_data["locations"].items():
        if not isinstance(attrs, dict):
            raise ValueError(
                f"Location '{key}' must be defined as an attribute dictionary."
            )

        required_keys = {
            "name",
            "state",
            "latitude",
            "longitude",
            "timezone",
            "climate_zone",
            "notes",
        }
        missing = required_keys.difference(attrs.keys())
        if missing:
            raise ValueError(
                f"Location '{key}' is missing required attributes: {sorted(missing)}"
            )

        locations_dict[key] = LocationMeta(
            key=str(key),
            name=str(attrs["name"]),
            state=str(attrs["state"]),
            latitude=float(attrs["latitude"]),
            longitude=float(attrs["longitude"]),
            timezone=str(attrs["timezone"]),
            climate_zone=str(attrs["climate_zone"]),
            notes=str(attrs["notes"]),
        )

    return locations_dict


def get_location(
    key: str,
    config_path: Path | str = "configs/locations.yaml",
) -> LocationMeta:
    """Retrieve a specific location by key, raising KeyError if not found."""
    registry = load_location_registry(config_path)
    normalized_key = key.strip().lower()

    if normalized_key not in registry:
        available = ", ".join(sorted(registry.keys()))
        raise KeyError(f"Unknown location '{key}'. Available locations: [{available}]")

    return registry[normalized_key]
