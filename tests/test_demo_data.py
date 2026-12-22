from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo_data"


def test_demo_files_exist():
    required = [
        "DATA_NOTICE.md",
        "bhadla_optimizer_comparison.csv",
        "bhadla_optimizer_decisions.csv",
        "bhadla_optimized_2024.parquet",
        "bhadla_forecast_backtest_2024.csv",
    ]
    assert all((DEMO / name).is_file() for name in required)


def test_demo_columns():
    comparison = pd.read_csv(DEMO / "bhadla_optimizer_comparison.csv")
    decisions = pd.read_csv(DEMO / "bhadla_optimizer_decisions.csv")
    hourly = pd.read_parquet(DEMO / "bhadla_optimized_2024.parquet")
    forecasts = pd.read_csv(DEMO / "bhadla_forecast_backtest_2024.csv")

    assert {"strategy", "generated_gwh", "benefit_inr"} <= set(comparison.columns)
    assert comparison["strategy"].astype(str).str.contains("SolarSense").any()
    assert {"timestamp", "clean"} <= set(decisions.columns)
    assert {"clean_energy_kwh", "dirty_energy_kwh", "soiling_loss"} <= set(
        hourly.columns
    )
    assert {
        "issue_timestamp",
        "actual_generation_kwh",
        "analogue_forecast_kwh",
        "persistence_forecast_kwh",
        "forecast_mode",
    } <= set(forecasts.columns)
    assert len(hourly) > 8000
    assert len(forecasts) > 300


def test_dashboard_uses_demo_fallback():
    assert "demo_data" in (ROOT / "app.py").read_text()
    assert "demo_data" in (ROOT / "pages" / "2_Forecast_Backtest.py").read_text()
