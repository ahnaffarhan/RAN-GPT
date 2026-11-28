from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ZONE_COLORS = {
    "residential": "#3B82F6",
    "office": "#A855F7",
    "commercial": "#F59E0B",
    "transport": "#10B981",
    "background": "#94A3B8",
}


@st.cache_data
def load_forecasting_data():

    history = pd.read_csv(
        PROJECT_ROOT
        / "data/synthetic/traffic/zone_traffic_history.csv",
        parse_dates=["timestamp"],
    )

    predictions = pd.read_csv(
        PROJECT_ROOT
        / "results/forecasting/test_predictions.csv",
        parse_dates=["timestamp"],
    )

    return history, predictions


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)

    predicted = np.asarray(predicted, dtype=float)

    errors = predicted - actual

    denominator = np.sum(np.abs(actual))

    return {
        "mae": np.mean(np.abs(errors)),

        "rmse": np.sqrt(
            np.mean(errors ** 2)
        ),

        "wape": (
            np.sum(np.abs(errors))
            / denominator
            * 100
            if denominator > 0
            else np.nan
        ),

        "bias": np.mean(errors),
    }


def filter_dates(df, date_range):

    start = pd.Timestamp(date_range[0])

    end = (
        pd.Timestamp(date_range[1])
        + pd.Timedelta(days=1)
    )

    return df[
        (df["timestamp"] >= start)
        & (df["timestamp"] < end)
    ].copy()


def create_history_figure(history):

    fig = go.Figure()

    for zone in ZONE_COLORS:

        subset = history[
            history["zone"] == zone
        ].sort_values("timestamp")

        fig.add_trace(
            go.Scatter(
                x=subset["timestamp"],
                y=subset["demand_mbps"],
                mode="lines",
                name=zone.capitalize(),
                line=dict(
                    color=ZONE_COLORS[zone],
                    width=1.5,
                ),
                stackgroup="traffic",
                hovertemplate=(
                    "%{x}<br>"
                    "Demand: %{y:.2f} Mbps"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        height=420,
        xaxis_title="Time",
        yaxis_title="Traffic demand (Mbps)",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=1.12,
        ),
        margin=dict(
            l=20,
            r=20,
            t=40,
            b=20,
        ),
    )

    return fig


def create_prediction_figure(predictions):

    fig = go.Figure()

    series = [
        (
            "actual_mbps",
            "Actual synthetic demand",
            "#94A3B8",
            "solid",
        ),
        (
            "xgboost_mbps",
            "XGBoost forecast",
            "#3B82F6",
            "solid",
        ),
        (
            "persistence_mbps",
            "Persistence baseline",
            "#F59E0B",
            "dot",
        ),
    ]

    for column, label, color, dash in series:

        fig.add_trace(
            go.Scatter(
                x=predictions["timestamp"],
                y=predictions[column],
                mode="lines",
                name=label,
                line=dict(
                    color=color,
                    width=2,
                    dash=dash,
                ),
            )
        )

    fig.update_layout(
        height=440,
        xaxis_title="Time",
        yaxis_title="Traffic demand (Mbps)",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=1.12,
        ),
        margin=dict(
            l=20,
            r=20,
            t=40,
            b=20,
        ),
    )

    return fig


def create_error_figure(predictions):

    fig = go.Figure()

    for column, label, color in [
        (
            "xgboost_mbps",
            "XGBoost",
            "#3B82F6",
        ),
        (
            "persistence_mbps",
            "Persistence",
            "#F59E0B",
        ),
    ]:

        errors = (
            predictions[column]
            - predictions["actual_mbps"]
        )

        fig.add_trace(
            go.Histogram(
                x=errors,
                name=label,
                marker_color=color,
                opacity=0.65,
                nbinsx=50,
            )
        )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="#94A3B8",
    )

    fig.update_layout(
        height=350,
        barmode="overlay",
        xaxis_title="Prediction error (Mbps)",
        yaxis_title="Frequency",
        legend=dict(
            orientation="h",
            y=1.12,
        ),
        margin=dict(
            l=20,
            r=20,
            t=40,
            b=20,
        ),
    )

    return fig


def render_traffic_forecasting():

    st.title("Traffic Intelligence")

    st.caption(
        "Spatial traffic forecasting using "
        "XGBoost and historical demand patterns."
    )

    history, predictions = load_forecasting_data()

    # --------------------------------------------------
    # Dataset overview
    # --------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Historical days",
        history["timestamp"].dt.date.nunique(),
    )

    c2.metric(
        "Traffic zones",
        history["zone"].nunique(),
    )

    c3.metric(
        "Forecast horizon",
        "15 min",
    )

    c4.metric(
        "Test observations",
        f"{len(predictions):,}",
    )

    st.divider()

    # --------------------------------------------------
    # Historical traffic
    # --------------------------------------------------

    st.subheader("Historical traffic demand")

    history_start = (
        history["timestamp"].min().date()
    )

    history_end = (
        history["timestamp"].max().date()
    )

    history_range = st.date_input(
        "Historical observation period",
        value=(
            history_end - pd.Timedelta(days=6),
            history_end,
        ),
        min_value=history_start,
        max_value=history_end,
        key="history_dates",
    )

    if len(history_range) == 2:

        selected_history = filter_dates(
            history,
            history_range,
        )

        st.plotly_chart(
            create_history_figure(
                selected_history
            ),
            use_container_width=True,
        )

    else:

        st.info("Select a start and end date.")

    st.divider()

    # --------------------------------------------------
    # Forecasting evaluation
    # --------------------------------------------------

    st.subheader("Held-out forecasting evaluation")

    st.caption(
        "Predictions were generated using a "
        "chronological train-validation-test split."
    )

    left, right = st.columns(2)

    with left:

        zone = st.selectbox(
            "Traffic zone",
            [
                "Entire network",
                "residential",
                "office",
                "commercial",
                "transport",
                "background",
            ],
        )

    with right:

        test_start = (
            predictions["timestamp"].min().date()
        )

        test_end = (
            predictions["timestamp"].max().date()
        )

        test_range = st.date_input(
            "Evaluation period",
            value=(test_start, test_end),
            min_value=test_start,
            max_value=test_end,
            key="forecast_dates",
        )

    if len(test_range) != 2:

        st.info("Select a complete date range.")

        return

    selected = filter_dates(
        predictions,
        test_range,
    )

    if zone == "Entire network":

        selected = (
            selected.groupby(
                "timestamp",
                as_index=False,
            )[
                [
                    "actual_mbps",
                    "xgboost_mbps",
                    "persistence_mbps",
                ]
            ].sum()
        )

    else:

        selected = selected[
            selected["zone"] == zone
        ].copy()

    selected = selected.sort_values(
        "timestamp"
    )

    if selected.empty:

        st.warning(
            "No predictions available "
            "for the selected period."
        )

        return

    xgb_metrics = calculate_metrics(
        selected["actual_mbps"],
        selected["xgboost_mbps"],
    )

    baseline_metrics = calculate_metrics(
        selected["actual_mbps"],
        selected["persistence_mbps"],
    )

    improvement = (
        (
            1
            - xgb_metrics["mae"]
            / baseline_metrics["mae"]
        ) * 100
        if baseline_metrics["mae"] > 0
        else np.nan
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "XGBoost MAE",
        f"{xgb_metrics['mae']:.2f} Mbps",
    )

    c2.metric(
        "Persistence MAE",
        f"{baseline_metrics['mae']:.2f} Mbps",
    )

    c3.metric(
        "XGBoost WAPE",
        f"{xgb_metrics['wape']:.2f}%",
    )

    c4.metric(
        "MAE reduction",
        f"{improvement:.2f}%",
    )

    st.plotly_chart(
        create_prediction_figure(selected),
        use_container_width=True,
    )

    st.divider()

    # --------------------------------------------------
    # Model comparison
    # --------------------------------------------------

    left, right = st.columns(2)

    with left:

        st.subheader("Model comparison")

        comparison = pd.DataFrame({
            "Metric": [
                "MAE (Mbps)",
                "RMSE (Mbps)",
                "WAPE (%)",
                "Bias (Mbps)",
            ],

            "XGBoost": [
                xgb_metrics["mae"],
                xgb_metrics["rmse"],
                xgb_metrics["wape"],
                xgb_metrics["bias"],
            ],

            "Persistence": [
                baseline_metrics["mae"],
                baseline_metrics["rmse"],
                baseline_metrics["wape"],
                baseline_metrics["bias"],
            ],
        })

        st.dataframe(
            comparison.round(3),
            hide_index=True,
            use_container_width=True,
        )

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                name="XGBoost",
                x=["MAE", "RMSE"],
                y=[
                    xgb_metrics["mae"],
                    xgb_metrics["rmse"],
                ],
                marker_color="#3B82F6",
            )
        )

        fig.add_trace(
            go.Bar(
                name="Persistence",
                x=["MAE", "RMSE"],
                y=[
                    baseline_metrics["mae"],
                    baseline_metrics["rmse"],
                ],
                marker_color="#F59E0B",
            )
        )

        fig.update_layout(
            height=300,
            barmode="group",
            yaxis_title="Error (Mbps)",
            margin=dict(
                l=20,
                r=20,
                t=20,
                b=20,
            ),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    with right:

        st.subheader("Forecast error distribution")

        st.plotly_chart(
            create_error_figure(selected),
            use_container_width=True,
        )

    st.divider()

    # --------------------------------------------------
    # Zone-level evaluation
    # --------------------------------------------------

    st.subheader("Forecast accuracy by traffic zone")

    zone_records = []

    test_subset = filter_dates(
        predictions,
        test_range,
    )

    for zone_name, group in test_subset.groupby(
        "zone"
    ):

        xgb = calculate_metrics(
            group["actual_mbps"],
            group["xgboost_mbps"],
        )

        persistence = calculate_metrics(
            group["actual_mbps"],
            group["persistence_mbps"],
        )

        zone_records.append({
            "Zone": zone_name.capitalize(),

            "XGBoost MAE (Mbps)": xgb["mae"],

            "Persistence MAE (Mbps)":
                persistence["mae"],

            "XGBoost WAPE (%)": xgb["wape"],

            "MAE reduction (%)": (
                1
                - xgb["mae"]
                / persistence["mae"]
            ) * 100
            if persistence["mae"] > 0
            else np.nan,
        })

    st.dataframe(
        pd.DataFrame(zone_records).round(3),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander(
        "Forecasting methodology and limitations"
    ):

        st.markdown(
            """
            **Forecasting model:** XGBoost regression.

            **Input features:** Historical traffic lags,
            rolling statistics, calendar features,
            and spatial traffic-zone indicators.

            **Baseline:** Persistence forecasting.

            **Evaluation:** Chronological held-out
            test dataset.

            **Forecast resolution:** 15 minutes.

            **Data:** Synthetic traffic generated
            for five spatial demand zones.

            The dashboard replays saved held-out
            predictions. It does not generate
            new real-time forecasts.
            """
        )