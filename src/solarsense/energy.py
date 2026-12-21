"""Core solar energy and revenue loss calculations."""

from math import isfinite


def calculate_clean_generation(
    capacity_mw: float,
    peak_sun_hours: float,
    performance_ratio: float,
) -> float:
    """Calculate daily clean solar energy generation in kWh."""

    if not isfinite(capacity_mw) or capacity_mw <= 0:
        raise ValueError("Installed capacity must be positive and finite.")

    if not isfinite(peak_sun_hours) or not 0 <= peak_sun_hours <= 24:
        raise ValueError("Peak sun hours must be between 0 and 24.")

    if not isfinite(performance_ratio) or not 0 <= performance_ratio <= 1:
        raise ValueError("Performance ratio must be between 0 and 1.")

    capacity_kw = capacity_mw * 1000

    return capacity_kw * peak_sun_hours * performance_ratio


def calculate_energy_loss(
    clean_generation_kwh: float,
    soiling_loss: float,
) -> float:
    """Calculate daily energy lost due to soiling in kWh."""

    if not isfinite(clean_generation_kwh) or clean_generation_kwh < 0:
        raise ValueError("Clean generation must be non-negative and finite.")

    if not isfinite(soiling_loss) or not 0 <= soiling_loss <= 1:
        raise ValueError("Soiling loss must be between 0 and 1.")

    return clean_generation_kwh * soiling_loss


def calculate_revenue_loss(
    energy_loss_kwh: float,
    tariff_inr_per_kwh: float,
) -> float:
    """Calculate daily revenue loss in Indian rupees."""

    if not isfinite(energy_loss_kwh) or energy_loss_kwh < 0:
        raise ValueError("Energy loss must be non-negative and finite.")

    if not isfinite(tariff_inr_per_kwh) or tariff_inr_per_kwh < 0:
        raise ValueError("Electricity tariff must be non-negative and finite.")

    return energy_loss_kwh * tariff_inr_per_kwh
