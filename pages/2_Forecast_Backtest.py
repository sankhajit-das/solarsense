"""Display the rolling forecast backtest in the SolarSense dashboard."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
BACKTEST_PATH = ROOT / "data" / "processed" / "bhadla_forecast_backtest_2024.csv"
if not BACKTEST_PATH.is_file():
    BACKTEST_PATH = ROOT / "demo_data" / "bhadla_forecast_backtest_2024.csv"

REQUIRED_COLUMNS = {
    "issue_timestamp",
    "actual_generation_kwh",
    "analogue_forecast_kwh",
    "persistence_forecast_kwh",
    "forecast_mode",
}


@st.cache_data(show_spinner=False)
def load_backtest(path: str) -> pd.DataFrame:
    """Read and validate the saved rolling-origin backtest."""
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)

    if missing:
        raise ValueError(f"Backtest file is missing columns: {sorted(missing)}")

    frame["issue_timestamp"] = pd.to_datetime(
        frame["issue_timestamp"],
        errors="coerce",
    )

    numeric_columns = [
        "actual_generation_kwh",
        "analogue_forecast_kwh",
        "persistence_forecast_kwh",
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(
        subset=[
            "issue_timestamp",
            *numeric_columns,
            "forecast_mode",
        ]
    ).copy()

    finite_values = frame[numeric_columns].to_numpy(dtype=float)
    frame = frame.loc[np.isfinite(finite_values).all(axis=1)]
    frame = frame.sort_values("issue_timestamp")

    if frame.empty:
        raise ValueError("The backtest file contains no valid forecast rows.")

    return frame


def calculate_metrics(
    frame: pd.DataFrame,
    prediction_column: str,
) -> dict[str, float]:
    """Calculate errors for one forecast method."""
    actual = frame["actual_generation_kwh"].to_numpy(dtype=float)
    predicted = frame[prediction_column].to_numpy(dtype=float)
    errors = predicted - actual
    total_actual = float(np.abs(actual).sum())

    wape = (
        float(np.abs(errors).sum() / total_actual * 100)
        if total_actual > 0
        else float("nan")
    )

    return {
        "Forecasts": len(frame),
        "MAE_kWh": float(np.abs(errors).mean()),
        "RMSE_kWh": float(np.sqrt(np.square(errors).mean())),
        "WAPE_pct": wape,
        "Bias_kWh": float(errors.mean()),
    }


st.title("Forecast backtest")
st.caption("Rolling 24-hour-ahead generation forecast evaluation")

st.warning(
    "Simulation and model-data evaluation only. The target is simulated "
    "clean-reference generation for a hypothetical 10 MWp plant; it is not "
    "measured generation from an operating Bhadla plant. At each 05:00 "
    "decision time, the forecast uses observations timestamped before that "
    "time. The persistence baseline repeats the previous 24 hours."
)

if not BACKTEST_PATH.is_file():
    st.error(f"Backtest results were not found: {BACKTEST_PATH}")
    st.code(
        "uv run python experiments/07_forecast_backtest.py",
        language="bash",
    )
    st.stop()

try:
    backtest = load_backtest(str(BACKTEST_PATH))
except (OSError, ValueError, pd.errors.ParserError) as error:
    st.error(f"Could not load forecast results: {error}")
    st.stop()

analogue_only = backtest.loc[backtest["forecast_mode"].eq("historical_analogue")].copy()

if analogue_only.empty:
    st.error("There are no dates with historical-analogue forecasts.")
    st.stop()

full_analogue = calculate_metrics(
    backtest,
    "analogue_forecast_kwh",
)
full_persistence = calculate_metrics(
    backtest,
    "persistence_forecast_kwh",
)
analogue_change_pct = (full_analogue["MAE_kWh"] / full_persistence["MAE_kWh"] - 1) * 100

metric_columns = st.columns(3)
metric_columns[0].metric(
    "Analogue + fallback MAE",
    f"{full_analogue['MAE_kWh']:,.1f} kWh",
)
metric_columns[1].metric(
    "Persistence MAE",
    f"{full_persistence['MAE_kWh']:,.1f} kWh",
)
metric_columns[2].metric(
    "Analogue MAE change vs persistence",
    f"{analogue_change_pct:+.2f}%",
    help="A positive value means the analogue forecast had higher MAE.",
)

if analogue_change_pct > 0:
    st.warning(
        f"In this 2024 backtest, analogue-plus-fallback MAE was "
        f"{analogue_change_pct:.2f}% higher than persistence MAE. "
        "Persistence is the stronger point-forecast benchmark in this run."
    )
else:
    st.info(
        f"In this 2024 backtest, analogue-plus-fallback MAE was "
        f"{abs(analogue_change_pct):.2f}% lower than persistence MAE."
    )

summary_rows = []

evaluation_sets = [
    (
        "All forecast dates",
        "Analogue + cold-start fallback",
        backtest,
        "analogue_forecast_kwh",
    ),
    (
        "All forecast dates",
        "24-hour persistence",
        backtest,
        "persistence_forecast_kwh",
    ),
    (
        "Analogue mode only: matched dates",
        "Historical analogue",
        analogue_only,
        "analogue_forecast_kwh",
    ),
    (
        "Analogue mode only: matched dates",
        "24-hour persistence",
        analogue_only,
        "persistence_forecast_kwh",
    ),
]

for evaluation, method, frame, prediction_column in evaluation_sets:
    summary_rows.append(
        {
            "Evaluation subset": evaluation,
            "Forecast method": method,
            **calculate_metrics(frame, prediction_column),
        }
    )

st.subheader("Forecast error metrics")
st.dataframe(
    pd.DataFrame(summary_rows).style.format(
        {
            "Forecasts": "{:,.0f}",
            "MAE_kWh": "{:,.1f}",
            "RMSE_kWh": "{:,.1f}",
            "WAPE_pct": "{:.2f}%",
            "Bias_kWh": "{:+,.1f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

st.subheader("Monthly MAE: analogue dates and matched persistence baseline")

monthly_source = analogue_only.copy()
monthly_source["month"] = monthly_source["issue_timestamp"].dt.strftime("%Y-%m")

monthly_rows = []
for month, group in monthly_source.groupby("month", sort=True):
    for method, prediction_column in (
        ("Historical analogue", "analogue_forecast_kwh"),
        ("Persistence on matched dates", "persistence_forecast_kwh"),
    ):
        metrics = calculate_metrics(group, prediction_column)
        monthly_rows.append(
            {
                "month": month,
                "forecast": method,
                "MAE_kWh": metrics["MAE_kWh"],
                "forecast_count": metrics["Forecasts"],
            }
        )

monthly = pd.DataFrame(monthly_rows)
figure = px.line(
    monthly,
    x="month",
    y="MAE_kWh",
    color="forecast",
    markers=True,
    hover_data={"forecast_count": True},
    labels={
        "month": "Month",
        "MAE_kWh": "Mean absolute error (kWh)",
        "forecast": "Forecast method",
        "forecast_count": "Forecasts",
    },
)
figure.update_layout(height=430)
st.plotly_chart(figure, use_container_width=True)

st.caption(
    "Monthly results include only dates when historical-analogue mode was "
    "active; persistence is evaluated on those same dates."
)

with st.expander("Inspect or download daily forecasts"):
    details = backtest.copy()
    details["analogue_error_kwh"] = (
        details["analogue_forecast_kwh"] - details["actual_generation_kwh"]
    )
    details["persistence_error_kwh"] = (
        details["persistence_forecast_kwh"] - details["actual_generation_kwh"]
    )

    display_columns = [
        "issue_timestamp",
        "forecast_mode",
        "actual_generation_kwh",
        "analogue_forecast_kwh",
        "persistence_forecast_kwh",
        "analogue_error_kwh",
        "persistence_error_kwh",
    ]
    st.dataframe(
        details[display_columns]
        .sort_values("issue_timestamp", ascending=False)
        .head(40),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download complete backtest CSV",
        data=backtest.to_csv(index=False).encode("utf-8"),
        file_name="bhadla_forecast_backtest_2024.csv",
        mime="text/csv",
    )
