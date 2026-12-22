from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="SolarSense",
    page_icon="☀️",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
LOCAL_DATA = ROOT / "data" / "processed"
DEMO_DATA = ROOT / "demo_data"


def resolve_data_file(filename: str) -> Path:
    """Prefer local outputs; use tracked demo data when they are unavailable."""
    for directory in (LOCAL_DATA, DEMO_DATA):
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return DEMO_DATA / filename


PATHS = {
    "comparison": resolve_data_file("bhadla_optimizer_comparison.csv"),
    "hourly": resolve_data_file("bhadla_optimized_2024.parquet"),
    "decisions": resolve_data_file("bhadla_optimizer_decisions.csv"),
}


def as_bool(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False).astype(bool)

    return (
        values.astype("string")
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
        .fillna(False)
        .astype(bool)
    )


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_hourly(path: str) -> pd.DataFrame:
    frame = pd.read_parquet(path)

    if not isinstance(frame.index, pd.DatetimeIndex):
        time_column = next(
            (
                column
                for column in ("timestamp", "datetime", "time", "date")
                if column in frame.columns
            ),
            None,
        )
        if time_column is None:
            raise ValueError("Hourly Parquet data has no datetime index or column.")

        frame.index = pd.to_datetime(frame.pop(time_column), errors="coerce")

    frame.index = pd.DatetimeIndex(frame.index)
    frame = frame.loc[frame.index.notna()].sort_index()
    frame.index.name = "timestamp"
    return frame


@st.cache_data(show_spinner=False)
def load_decisions(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path)

    if "timestamp" not in frame.columns:
        raise ValueError("Decision CSV has no 'timestamp' column.")

    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.loc[frame["timestamp"].notna()].sort_values("timestamp")

    if "clean" in frame.columns:
        frame["clean"] = as_bool(frame["clean"])

    return frame


def daily_summary(hourly: pd.DataFrame) -> pd.DataFrame:
    data = hourly.copy()
    aggregations: dict[str, str] = {}

    for column in ("clean_energy_kwh", "dirty_energy_kwh", "energy_loss_kwh"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        aggregations[column] = "sum"

    data["soiling_loss_pct"] = (
        pd.to_numeric(data["soiling_loss"], errors="coerce") * 100
    )
    aggregations["soiling_loss_pct"] = "mean"

    for column in ("manual_cleaning", "rain_cleaning"):
        if column in data.columns:
            data[column] = as_bool(data[column])
            aggregations[column] = "max"

    return data.resample("D").agg(aggregations)


missing_files = [path for path in PATHS.values() if not path.exists()]
if missing_files:
    st.title("SolarSense")
    st.error("Some local simulation outputs are missing:")
    st.code("\n".join(str(path.relative_to(ROOT)) for path in missing_files))
    st.info("Regenerate the optimizer outputs, then restart the dashboard.")
    st.code(
        "uv run python experiments/06_intelligent_optimizer.py\n"
        "uv run streamlit run app.py",
        language="bash",
    )
    st.stop()

comparison = load_csv(str(PATHS["comparison"]))
hourly = load_hourly(str(PATHS["hourly"]))
decisions = load_decisions(str(PATHS["decisions"]))

comparison_required = {
    "strategy",
    "generated_gwh",
    "energy_loss_pct",
    "cleaning_events",
    "water_m3",
    "net_revenue_inr",
    "benefit_inr",
}
hourly_required = {
    "clean_energy_kwh",
    "dirty_energy_kwh",
    "energy_loss_kwh",
    "soiling_loss",
    "manual_cleaning",
}

missing_comparison_columns = comparison_required - set(comparison.columns)
missing_hourly_columns = hourly_required - set(hourly.columns)

if missing_comparison_columns or missing_hourly_columns:
    st.error(
        "An output file is missing expected columns. "
        f"Comparison: {sorted(missing_comparison_columns)}; "
        f"hourly data: {sorted(missing_hourly_columns)}"
    )
    st.stop()

for column in (
    "generated_gwh",
    "energy_loss_pct",
    "cleaning_events",
    "water_m3",
    "net_revenue_inr",
    "benefit_inr",
):
    comparison[column] = pd.to_numeric(comparison[column], errors="coerce")

solar_rows = comparison.loc[
    comparison["strategy"].astype(str).str.strip().str.lower() == "solarsense"
]
if solar_rows.empty:
    st.error("The comparison file has no SolarSense strategy row.")
    st.stop()

solar = solar_rows.iloc[0]
daily = daily_summary(hourly)

st.title("SolarSense")
st.caption("Forecast-aware PV generation and maintenance decision support")

st.warning(
    "Simulation only: this is a hypothetical 10 MWp plant near Bhadla, "
    "not monitored plant equipment. Weather and air-quality inputs are "
    "modelled, and the soiling parameters are not calibrated to field "
    "measurements. Do not interpret the results as verified real-world savings."
)

if st.sidebar.button("Refresh loaded data"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.subheader("Study")
st.sidebar.write("Location: hypothetical Bhadla, Rajasthan")
st.sidebar.write("Reference plant: 10 MWp")
st.sidebar.write("Period: 2024")
st.sidebar.caption(
    "Net revenue subtracts modelled cleaning cost from electricity revenue; "
    "it excludes other plant operating costs and capital costs."
)

metrics = st.columns(5)
metrics[0].metric("Simulated generation", f"{solar['generated_gwh']:,.3f} GWh")
metrics[1].metric("Energy loss", f"{solar['energy_loss_pct']:.2f}%")
metrics[2].metric("Cleaning events", f"{int(solar['cleaning_events']):,}")
metrics[3].metric("Water use", f"{solar['water_m3']:,.1f} m³")
metrics[4].metric(
    "Net benefit vs no cleaning",
    f"₹{solar['benefit_inr'] / 100_000:,.2f} lakh",
)

st.caption(
    "Weather source: Open-Meteo historical archive. Atmospheric PM inputs "
    "are modelled fields, not direct measurements of dust deposited on panels."
)

comparison_tab, simulation_tab, controller_tab = st.tabs(
    ["Policy comparison", "Daily simulation", "Controller diagnostics"]
)

with comparison_tab:
    st.subheader("Maintenance policy comparison")

    table_columns = [
        "strategy",
        "generated_gwh",
        "energy_loss_pct",
        "cleaning_events",
        "water_m3",
        "net_revenue_inr",
        "benefit_inr",
    ]
    if "within_water_budget" in comparison.columns:
        table_columns.append("within_water_budget")

    table = comparison[table_columns].sort_values(
        "benefit_inr",
        ascending=False,
    )

    st.dataframe(
        table.style.format(
            {
                "generated_gwh": "{:,.3f}",
                "energy_loss_pct": "{:.2f}%",
                "cleaning_events": "{:,.0f}",
                "water_m3": "{:,.1f}",
                "net_revenue_inr": "₹{:,.0f}",
                "benefit_inr": "₹{:,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    left, right = st.columns(2)

    with left:
        plot_data = comparison.sort_values("benefit_inr", ascending=True)
        figure = px.bar(
            plot_data,
            x="benefit_inr",
            y="strategy",
            color="strategy",
            orientation="h",
            labels={
                "benefit_inr": "Simulated net benefit vs no cleaning (₹)",
                "strategy": "Policy",
            },
        )
        figure.update_layout(height=430, showlegend=False)
        st.plotly_chart(figure, use_container_width=True)

    with right:
        figure = px.scatter(
            comparison,
            x="water_m3",
            y="benefit_inr",
            size="cleaning_events",
            color="strategy",
            hover_name="strategy",
            labels={
                "water_m3": "Water use (m³)",
                "benefit_inr": "Simulated net benefit vs no cleaning (₹)",
                "cleaning_events": "Cleaning events",
            },
        )
        figure.update_layout(height=430)
        st.plotly_chart(figure, use_container_width=True)

    st.caption(
        "These are outcomes of the current model and assumptions, not "
        "field-validated financial results."
    )

with simulation_tab:
    st.subheader("Daily generation and soiling")

    minimum_date = daily.index.min().date()
    maximum_date = daily.index.max().date()
    selected_dates = st.sidebar.date_input(
        "Simulation date range",
        value=(minimum_date, maximum_date),
        min_value=minimum_date,
        max_value=maximum_date,
    )

    if isinstance(selected_dates, (tuple, list)):
        start_date = selected_dates[0]
        end_date = selected_dates[-1]
    else:
        start_date = end_date = selected_dates

    date_mask = (daily.index.date >= start_date) & (daily.index.date <= end_date)
    daily_view = daily.loc[date_mask]

    if daily_view.empty:
        st.info("No simulation data exists for the selected dates.")
    else:
        generation = (
            daily_view[["clean_energy_kwh", "dirty_energy_kwh"]]
            .div(1000)
            .rename(
                columns={
                    "clean_energy_kwh": "Clean reference",
                    "dirty_energy_kwh": "SolarSense simulated",
                }
            )
            .reset_index()
            .melt(
                id_vars="timestamp",
                var_name="scenario",
                value_name="daily_generation_mwh",
            )
        )

        figure = px.line(
            generation,
            x="timestamp",
            y="daily_generation_mwh",
            color="scenario",
            labels={
                "timestamp": "Date",
                "daily_generation_mwh": "Daily generation (MWh)",
                "scenario": "Scenario",
            },
        )
        figure.update_layout(height=420)
        st.plotly_chart(figure, use_container_width=True)

        soiling_data = daily_view.reset_index()
        figure = px.line(
            soiling_data,
            x="timestamp",
            y="soiling_loss_pct",
            labels={
                "timestamp": "Date",
                "soiling_loss_pct": "Mean modelled soiling loss (%)",
            },
        )

        if "manual_cleaning" in soiling_data.columns:
            cleaning_days = soiling_data.loc[soiling_data["manual_cleaning"]]
            if not cleaning_days.empty:
                figure.add_scatter(
                    x=cleaning_days["timestamp"],
                    y=cleaning_days["soiling_loss_pct"],
                    mode="markers",
                    name="Manual cleaning day",
                    marker={"color": "red", "symbol": "x", "size": 9},
                )

        figure.update_layout(height=360)
        st.plotly_chart(figure, use_container_width=True)

with controller_tab:
    st.subheader("Controller diagnostics")

    if "clean" not in decisions.columns:
        st.error("The decision log has no 'clean' column.")
    else:
        st.metric(
            "Cleaning actions in decision log",
            f"{int(decisions['clean'].sum()):,}",
        )

        if "forecast_generation_kwh" in decisions.columns:
            forecast = decisions.copy()
            forecast["forecast_generation_kwh"] = pd.to_numeric(
                forecast["forecast_generation_kwh"],
                errors="coerce",
            )
            forecast = forecast.dropna(subset=["forecast_generation_kwh"])

            if forecast.empty:
                st.info("No forecast values are available to chart.")
            else:
                figure = px.line(
                    forecast,
                    x="timestamp",
                    y="forecast_generation_kwh",
                    labels={
                        "timestamp": "Decision time",
                        "forecast_generation_kwh": (
                            "Controller-recorded generation forecast (kWh)"
                        ),
                    },
                )

                cleaning_points = forecast.loc[forecast["clean"]]
                if not cleaning_points.empty:
                    figure.add_scatter(
                        x=cleaning_points["timestamp"],
                        y=cleaning_points["forecast_generation_kwh"],
                        mode="markers",
                        name="Cleaning decision",
                        marker={"color": "red", "symbol": "x", "size": 9},
                    )

                figure.update_layout(height=380)
                st.plotly_chart(figure, use_container_width=True)

        display_columns = [
            column
            for column in (
                "timestamp",
                "current_soiling_pct",
                "expected_profit_today_inr",
                "forecast_generation_kwh",
                "best_candidate_day",
                "clean",
                "remaining_water_m3",
                "reason",
            )
            if column in decisions.columns
        ]
        st.dataframe(
            decisions[display_columns].tail(20),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Forecast values are controller diagnostics. This chart does not "
            "establish forecast accuracy; that requires a separate holdout "
            "evaluation."
        )
