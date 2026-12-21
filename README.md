# ☀️ SolarSense

### Solar Farm Energy Modelling and Intelligent Maintenance Optimization
[![SolarSense CI](https://github.com/sankhajit-das/solarsense/actions/workflows/ci.yml/badge.svg)]
(https://github.com/sankhajit-das/solarsense/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)
![Platform](https://img.shields.io/badge/Platform-Linux-lightgrey)

SolarSense is a scientific computing and decision-support project
designed to investigate photovoltaic energy losses caused by dust
accumulation and optimize solar panel maintenance schedules under
economic and water availability constraints.

## Problem Statement

Photovoltaic installations experience energy generation losses due
to the accumulation of dust and other particles on panel surfaces.
This phenomenon is known as photovoltaic soiling.

Cleaning solar panels can recover lost generation but introduces
additional costs, including:

- Water consumption
- Labour expenditure
- Equipment operation
- Maintenance overhead

Cleaning too frequently wastes resources, while insufficient cleaning
reduces electricity generation and potential revenue.

SolarSense aims to determine when cleaning is economically beneficial
while accounting for environmental conditions and resource constraints.

## Project Objectives

- Estimate photovoltaic electricity generation.
- Model energy losses caused by soiling.
- Estimate the economic impact of reduced generation.
- Integrate historical meteorological and solar irradiance data.
- Model dust accumulation and rainfall-based cleaning.
- Develop forecast-aware maintenance scheduling algorithms.
- Evaluate cleaning strategies through historical simulations.
- Investigate trade-offs between revenue recovery and water consumption.

## Current Features

- Daily solar energy generation estimation
- Configurable energy calculation functions
- Soiling-induced energy loss estimation
- Revenue loss calculations
- Input validation
- Command-line demonstration
- Automated unit testing
- Reproducible Python environment

## Planned System Architecture

```mermaid
flowchart TD
    A[Environmental Data] --> B[Data Processing]
    B --> C[Photovoltaic Digital Twin]
    B --> D[Soiling Model]
    C --> E[Energy Loss Estimation]
    D --> E
    E --> F[Economic Analysis]
    F --> G[Maintenance Optimizer]
    H[Weather Forecasts] --> G
    I[Water and Cost Constraints] --> G
    G --> J[Cleaning Recommendations]
    G --> K[Historical Backtesting]
    J --> L[Interactive Dashboard]
    K --> L
```

## Mathematical Model

The initial implementation uses a simplified daily energy model.

### Clean Energy Generation

$$
E_{clean} = P_{MW} \times 1000 \times H \times PR
$$

Where:

- $P_{MW}$: Installed photovoltaic capacity in MW
- $H$: Equivalent peak sun hours per day
- $PR$: Clean performance ratio excluding soiling
- $E_{clean}$: Daily clean generation in kWh

### Soiling-Induced Energy Loss

$$
E_{loss} = E_{clean} \times S
$$

Where $S$ is the fractional energy loss caused by soiling.

### Estimated Generation

$$
E_{estimated} = E_{clean} - E_{loss}
$$

### Revenue Loss

$$
R_{loss} = E_{loss} \times T
$$

Where $T$ is the electricity selling tariff in INR/kWh.

## Example Scenario

The following example uses hypothetical operating conditions.

### Input Parameters

| Parameter | Value |
|---|---:|
| Installed capacity | 10 MW |
| Peak sun hours | 5.5 h/day |
| Clean performance ratio | 80% |
| Soiling loss | 8% |
| Electricity tariff | ₹3/kWh |

### Estimated Results

| Metric | Value |
|---|---:|
| Clean generation | 44,000 kWh/day |
| Estimated generation | 40,480 kWh/day |
| Energy loss | 3,520 kWh/day |
| Daily revenue loss | ₹10,560 |
| Monthly loss (30 days) | ₹316,800 |
| Annualized loss (365 days) | ₹3,854,400 |

The monthly and annualized projections assume constant daily
conditions and are not forecasts of actual solar farm performance.

## Technology Stack

### Currently Implemented

| Technology | Purpose |
|---|---|
| Python 3.12 | Application development |
| uv | Dependency and environment management |
| pytest | Automated testing |
| Ruff | Linting and formatting |
| Git | Version control |

### Planned Technologies

| Technology | Purpose |
|---|---|
| NumPy | Numerical computing |
| Pandas | Environmental data processing |
| pvlib | Photovoltaic system modelling |
| SciPy | Mathematical optimization |
| Scikit-learn | Machine learning experiments |
| Plotly | Interactive data visualization |
| GitHub Actions | Continuous integration |

## Getting Started

### Prerequisites

- Python 3.12 or a uv-managed Python installation
- uv
- Git

### Installation

Clone the repository and navigate to the project directory.

```bash
cd solarsense
uv sync --locked
```

### Run the Application

```bash
uv run solarsense
```

### Run Automated Tests

```bash
uv run pytest -v
```

### Check Code Quality

```bash
uv run ruff check .
uv run ruff format --check .
```

## Repository Structure

```text
solarsense/
├── src/
│   └── solarsense/
│       ├── __init__.py
│       ├── cli.py
│       └── energy.py
├── tests/
│   └── test_energy.py
├── .gitattributes
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

## Development Roadmap

- [x] Python package initialization
- [x] Solar energy generation calculator
- [x] Soiling loss estimation
- [x] Economic loss calculator
- [x] Automated unit testing
- [ ] Continuous integration
- [ ] Historical weather data collection
- [ ] Environmental data preprocessing
- [ ] Photovoltaic digital twin
- [ ] Dust accumulation modelling
- [ ] Forecasting and machine learning
- [ ] Maintenance schedule optimization
- [ ] Historical backtesting
- [ ] Water consumption optimization
- [ ] Interactive dashboard

## Scientific Limitations

The current implementation is a simplified deterministic calculator.

It does not yet incorporate measured solar farm data, dynamic weather
conditions, panel temperature, detailed irradiance modelling or
site-specific soiling observations.

Future development will distinguish between simulated results and
empirically validated predictions.

## Author

**Sankhajit Das**

Indian Institute of Technology Kharagpur