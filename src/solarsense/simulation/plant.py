"""Configuration for a hypothetical photovoltaic power plant."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class SolarPlant:
    """Physical and electrical configuration of a PV installation."""

    capacity_dc_mw: float = 10.0
    dc_ac_ratio: float = 1.20

    surface_tilt: float = 25.0
    surface_azimuth: float = 180.0

    gamma_pdc: float = -0.004

    inverter_efficiency: float = 0.96
    dc_system_losses: float = 0.08

    albedo: float = 0.20

    def __post_init__(self) -> None:
        """Validate plant engineering parameters."""
        for name, value in vars(self).items():
            if not isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if self.capacity_dc_mw <= 0:
            raise ValueError("DC capacity must be positive.")

        if self.dc_ac_ratio <= 0:
            raise ValueError("DC/AC ratio must be positive.")

        if not 0 <= self.surface_tilt <= 90:
            raise ValueError("Surface tilt must be between 0 and 90.")

        if not 0 <= self.surface_azimuth <= 360:
            raise ValueError("Surface azimuth must be between 0 and 360.")

        if not -0.02 <= self.gamma_pdc <= 0:
            raise ValueError("Invalid temperature coefficient.")

        if not 0 < self.inverter_efficiency <= 1:
            raise ValueError("Invalid inverter efficiency.")

        if not 0 <= self.dc_system_losses < 1:
            raise ValueError("Invalid DC system loss fraction.")

        if not 0 <= self.albedo <= 1:
            raise ValueError("Albedo must be between 0 and 1.")

    @property
    def capacity_dc_w(self) -> float:
        """Installed DC capacity in watts."""
        return self.capacity_dc_mw * 1_000_000

    @property
    def capacity_ac_w(self) -> float:
        """Rated inverter AC capacity in watts."""
        return self.capacity_dc_w / self.dc_ac_ratio

    @property
    def capacity_ac_mw(self) -> float:
        """Rated inverter AC capacity in megawatts."""
        return self.capacity_ac_w / 1_000_000
