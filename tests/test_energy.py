"""Unit tests for the SolarSense energy calculation module."""

import pytest

from solarsense.energy import (
    calculate_clean_generation,
    calculate_energy_loss,
    calculate_revenue_loss,
)

# ---------------------------------------------------------
# Clean generation tests
# ---------------------------------------------------------


def test_clean_generation() -> None:
    """Verify clean generation for a 10 MW solar farm."""

    result = calculate_clean_generation(
        capacity_mw=10.0,
        peak_sun_hours=5.5,
        performance_ratio=0.80,
    )

    assert result == pytest.approx(44000.0)


def test_large_solar_farm() -> None:
    """Verify clean generation for a 25 MW solar farm."""

    result = calculate_clean_generation(
        capacity_mw=25.0,
        peak_sun_hours=6.0,
        performance_ratio=0.85,
    )

    assert result == pytest.approx(127500.0)


def test_zero_sunlight() -> None:
    """A solar farm should generate no energy without sunlight."""

    result = calculate_clean_generation(
        capacity_mw=10.0,
        peak_sun_hours=0.0,
        performance_ratio=0.80,
    )

    assert result == 0.0


@pytest.mark.parametrize("capacity", [0.0, -1.0, -100.0])
def test_invalid_capacity(capacity: float) -> None:
    """Reject non-positive solar farm capacities."""

    with pytest.raises(ValueError):
        calculate_clean_generation(capacity, 5.5, 0.80)


@pytest.mark.parametrize("hours", [-1.0, 25.0, 100.0])
def test_invalid_peak_sun_hours(hours: float) -> None:
    """Reject peak sun hours outside the supported range."""

    with pytest.raises(ValueError):
        calculate_clean_generation(10.0, hours, 0.80)


@pytest.mark.parametrize("ratio", [-0.1, 1.1, 2.0])
def test_invalid_performance_ratio(ratio: float) -> None:
    """Reject performance ratios outside the supported range."""

    with pytest.raises(ValueError):
        calculate_clean_generation(10.0, 5.5, ratio)


# ---------------------------------------------------------
# Soiling loss tests
# ---------------------------------------------------------


def test_energy_loss() -> None:
    """Verify energy loss at eight percent soiling."""

    result = calculate_energy_loss(44000.0, 0.08)

    assert result == pytest.approx(3520.0)


def test_clean_panels() -> None:
    """Clean panels should have no soiling loss."""

    result = calculate_energy_loss(44000.0, 0.0)

    assert result == 0.0


def test_complete_soiling_loss() -> None:
    """One hundred percent loss should remove all generation."""

    result = calculate_energy_loss(44000.0, 1.0)

    assert result == pytest.approx(44000.0)


@pytest.mark.parametrize("soiling", [-0.1, 1.1, 1.5])
def test_invalid_soiling_loss(soiling: float) -> None:
    """Reject invalid soiling loss fractions."""

    with pytest.raises(ValueError):
        calculate_energy_loss(44000.0, soiling)


def test_negative_generation() -> None:
    """Reject negative clean energy generation."""

    with pytest.raises(ValueError):
        calculate_energy_loss(-500.0, 0.08)


# ---------------------------------------------------------
# Revenue loss tests
# ---------------------------------------------------------


def test_revenue_loss() -> None:
    """Verify daily revenue loss."""

    result = calculate_revenue_loss(3520.0, 3.0)

    assert result == pytest.approx(10560.0)


def test_zero_tariff() -> None:
    """A zero electricity tariff should produce no revenue loss."""

    result = calculate_revenue_loss(3520.0, 0.0)

    assert result == 0.0


def test_negative_tariff() -> None:
    """Reject negative tariffs in the current economic model."""

    with pytest.raises(ValueError):
        calculate_revenue_loss(3520.0, -3.0)


def test_negative_energy_loss() -> None:
    """Reject negative energy loss."""

    with pytest.raises(ValueError):
        calculate_revenue_loss(-100.0, 3.0)


# ---------------------------------------------------------
# Numerical validation tests
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_capacity(invalid_value: float) -> None:
    """Reject undefined or infinite capacity values."""

    with pytest.raises(ValueError):
        calculate_clean_generation(invalid_value, 5.5, 0.80)


# ---------------------------------------------------------
# Physical consistency tests
# ---------------------------------------------------------


@pytest.mark.parametrize("soiling", [0.0, 0.05, 0.25, 0.75, 1.0])
def test_energy_balance(soiling: float) -> None:
    """Verify energy balance across different soiling levels."""

    clean_generation = calculate_clean_generation(10.0, 5.5, 0.80)

    energy_loss = calculate_energy_loss(clean_generation, soiling)

    estimated_generation = clean_generation - energy_loss

    assert 0 <= energy_loss <= clean_generation
    assert 0 <= estimated_generation <= clean_generation
    assert estimated_generation == pytest.approx(clean_generation * (1 - soiling))
