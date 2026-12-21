"""Unit tests for location configuration loading and validation."""

from pathlib import Path

import pytest

from solarsense.config.locations import (
    LocationMeta,
    get_location,
    load_location_registry,
)


def test_load_default_registry() -> None:
    """The default configs/locations.yaml must load and contain Bhadla and Dhanbad."""
    registry = load_location_registry("configs/locations.yaml")

    assert "bhadla" in registry
    assert "dhanbad" in registry

    bhadla = registry["bhadla"]
    assert bhadla.latitude == pytest.approx(27.54)
    assert bhadla.longitude == pytest.approx(71.92)
    assert bhadla.timezone == "Asia/Kolkata"


def test_get_location_success() -> None:
    """Retrieving a valid location by key returns expected metadata."""
    loc = get_location("bhadla")
    assert loc.key == "bhadla"
    assert "Bhadla" in loc.name


def test_get_location_case_insensitive() -> None:
    """Keys should be case-insensitive."""
    loc = get_location("  BHADLA  ")
    assert loc.key == "bhadla"


def test_get_unknown_location_raises() -> None:
    """Requesting an unconfigured location raises KeyError with helpful list."""
    with pytest.raises(KeyError, match="Available locations"):
        get_location("unknown_site")


def test_missing_config_file_raises(tmp_path: Path) -> None:
    """Non-existent file paths must raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_location_registry(tmp_path / "nonexistent.yaml")


def test_invalid_latitude_raises() -> None:
    """Latitudes outside [-90, 90] must fail validation."""
    with pytest.raises(ValueError, match="Latitude"):
        LocationMeta(
            key="invalid",
            name="Invalid",
            state="Nowhere",
            latitude=95.0,
            longitude=70.0,
            timezone="Asia/Kolkata",
            climate_zone="Test",
            notes="",
        )


def test_invalid_longitude_raises() -> None:
    """Longitudes outside [-180, 180] must fail validation."""
    with pytest.raises(ValueError, match="Longitude"):
        LocationMeta(
            key="invalid",
            name="Invalid",
            state="Nowhere",
            latitude=20.0,
            longitude=195.0,
            timezone="Asia/Kolkata",
            climate_zone="Test",
            notes="",
        )


def test_invalid_timezone_raises() -> None:
    """Unrecognized timezone strings must fail validation."""
    with pytest.raises(ValueError, match="Invalid IANA timezone"):
        LocationMeta(
            key="invalid",
            name="Invalid",
            state="Nowhere",
            latitude=20.0,
            longitude=70.0,
            timezone="Not/A_Real_Timezone",
            climate_zone="Test",
            notes="",
        )


def test_malformed_yaml_raises(tmp_path: Path) -> None:
    """Malformed YAML content raises ValueError."""
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("locations: [this is not a dictionary", encoding="utf-8")

    with pytest.raises(ValueError, match="Failed to parse"):
        load_location_registry(bad_yaml)


def test_missing_attributes_raises(tmp_path: Path) -> None:
    """Locations missing required fields raise ValueError."""
    incomplete_yaml = tmp_path / "incomplete.yaml"
    incomplete_yaml.write_text(
        """
locations:
  incomplete_site:
    name: "Incomplete"
    latitude: 25.0
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing required attributes"):
        load_location_registry(incomplete_yaml)
