"""Command-line interface for SolarSense."""

from solarsense.energy import (
    calculate_clean_generation,
    calculate_energy_loss,
    calculate_revenue_loss,
)


def main() -> None:
    """Run the SolarSense demonstration scenario."""

    # Hypothetical solar farm parameters
    capacity_mw = 10.0
    peak_sun_hours = 5.5
    performance_ratio = 0.80
    soiling_loss = 0.08
    tariff_inr_per_kwh = 3.0

    # Energy calculations
    clean_generation = calculate_clean_generation(
        capacity_mw=capacity_mw,
        peak_sun_hours=peak_sun_hours,
        performance_ratio=performance_ratio,
    )

    energy_loss = calculate_energy_loss(
        clean_generation_kwh=clean_generation,
        soiling_loss=soiling_loss,
    )

    estimated_generation = clean_generation - energy_loss

    # Economic calculations
    daily_revenue_loss = calculate_revenue_loss(
        energy_loss_kwh=energy_loss,
        tariff_inr_per_kwh=tariff_inr_per_kwh,
    )

    monthly_revenue_loss = daily_revenue_loss * 30
    annual_revenue_loss = daily_revenue_loss * 365

    # Display results
    print("=" * 60)
    print("SOLARSENSE".center(60))
    print("Solar Farm Intelligence Platform".center(60))
    print("=" * 60)

    print("\nSOLAR FARM INFORMATION")
    print("-" * 60)
    print(f"Installed Capacity          : {capacity_mw:.2f} MW")
    print(f"Peak Sun Hours              : {peak_sun_hours:.2f} h/day")
    print(f"Clean Performance Ratio     : {performance_ratio:.2%}")
    print(f"Soiling Loss                : {soiling_loss:.2%}")
    print(f"Electricity Tariff          : ₹{tariff_inr_per_kwh:.2f}/kWh")

    print("\nENERGY ANALYSIS")
    print("-" * 60)
    print(f"Clean Generation            : {clean_generation:,.2f} kWh/day")
    print(f"Estimated Generation        : {estimated_generation:,.2f} kWh/day")
    print(f"Energy Lost                 : {energy_loss:,.2f} kWh/day")

    print("\nECONOMIC ANALYSIS")
    print("-" * 60)
    print(f"Daily Revenue Loss          : ₹{daily_revenue_loss:,.2f}")
    print(f"Monthly Loss (30 days)      : ₹{monthly_revenue_loss:,.2f}")
    print(f"Annual Loss (365 days)      : ₹{annual_revenue_loss:,.2f}")

    print("\nDemonstration using hypothetical constant conditions.")
    print("=" * 60)
