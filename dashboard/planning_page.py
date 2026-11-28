from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.agent.optimization_tools import (
    OptimizationEngineeringTools,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


POLICY_LABELS = {
    "Proportional": "proportional",
    "Max-min PRB fairness": "max_min",
    "Max-throughput": "max_throughput",
}


STRATEGY_LABELS = {
    "Greedy search": "greedy",
    "Exhaustive search": "exhaustive",
}


@st.cache_resource
def load_engineering_tools():

    return OptimizationEngineeringTools(
        config_path=str(
            PROJECT_ROOT / "configs/network.yaml"
        ),
        cache_dir=str(
            PROJECT_ROOT
            / "data/processed/channel_cache"
        ),
        predictions_path=str(
            PROJECT_ROOT
            / "results/forecasting/test_predictions.csv"
        ),
        traffic_history_path=str(
            PROJECT_ROOT
            / "data/synthetic/traffic/user_traffic_history.npz"
        ),
    )


def create_performance_chart(result):

    baseline = result["baseline"]
    optimized = result["optimized"]

    fig = go.Figure()

    for label, metrics, color in [
        ("Baseline", baseline, "#94A3B8"),
        ("Optimized", optimized, "#22C55E"),
    ]:

        fig.add_trace(
            go.Bar(
                name=label,
                x=[
                    "Delivered throughput",
                    "Unmet demand",
                ],
                y=[
                    metrics["total_throughput_mbps"],
                    metrics["unmet_demand_mbps"],
                ],
                marker_color=color,
                text=[
                    f"{metrics['total_throughput_mbps']:.1f}",
                    f"{metrics['unmet_demand_mbps']:.1f}",
                ],
                textposition="outside",
            )
        )

    fig.update_layout(
        barmode="group",
        height=380,
        yaxis_title="Traffic (Mbps)",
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


def create_satisfaction_chart(result):

    fig = go.Figure()

    for label, metrics, color in [
        (
            "Baseline",
            result["baseline"],
            "#94A3B8",
        ),
        (
            "Optimized",
            result["optimized"],
            "#22C55E",
        ),
    ]:

        fig.add_trace(
            go.Bar(
                name=label,
                x=[
                    "Traffic satisfaction",
                    "User satisfaction",
                    "Satisfaction fairness",
                ],
                y=[
                    metrics[
                        "traffic_satisfaction_percent"
                    ],
                    metrics[
                        "user_satisfaction_percent"
                    ],
                    metrics[
                        "satisfaction_fairness"
                    ] * 100,
                ],
                marker_color=color,
            )
        )

    fig.update_layout(
        height=380,
        barmode="group",
        yaxis=dict(
            title="Percentage / normalized score",
            range=[0, 100],
        ),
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


def create_load_chart(
    baseline_report,
    optimized_report,
):

    baseline_cells = baseline_report[
        "cells_ranked_by_congestion"
    ]

    optimized_cells = optimized_report[
        "cells_ranked_by_congestion"
    ]

    baseline_df = pd.DataFrame(
        baseline_cells
    )

    optimized_df = pd.DataFrame(
        optimized_cells
    )

    return baseline_df, optimized_df


def render_capacity_planning(
    cache,
    config,
    topology_function,
):

    st.title("Proactive Capacity Planning")

    st.caption(
        "Evaluate infrastructure upgrades using "
        "forecast traffic and a load-coupled "
        "network digital twin."
    )

    tools = load_engineering_tools()

    # --------------------------------------------------
    # Planning controls
    # --------------------------------------------------

    st.subheader("Planning requirements")

    predictions = tools.predictions

    available_timestamps = sorted(
        predictions["timestamp"]
        .drop_duplicates()
        .tolist()
    )

    default_timestamp = pd.Timestamp(
        "2026-11-23 18:00:00"
    )

    default_index = (
        available_timestamps.index(
            default_timestamp
        )
        if default_timestamp in available_timestamps
        else 0
    )

    with st.form("capacity_planning_form"):

        c1, c2 = st.columns(2)

        with c1:

            timestamp = st.selectbox(
                "Forecast timestamp",
                available_timestamps,
                index=default_index,
                format_func=lambda value:
                    value.strftime(
                        "%d %b %Y — %H:%M"
                    ),
            )

            budget = st.slider(
                "Maximum additional small cells",
                min_value=1,
                max_value=3,
                value=3,
            )

            policy_label = st.selectbox(
                "Resource allocation policy",
                list(POLICY_LABELS.keys()),
                index=2,
            )

        with c2:

            strategy_label = st.selectbox(
                "Optimization strategy",
                list(STRATEGY_LABELS.keys()),
            )

            forecasting_model = st.selectbox(
                "Traffic forecasting model",
                ["xgboost", "persistence"],
            )

            propagation_model = st.selectbox(
                "Propagation model",
                ["sionna", "analytical"],
            )

        submitted = st.form_submit_button(
            "Run capacity optimization",
            type="primary",
            use_container_width=True,
        )

    st.caption(
        "Optimization objective: minimize unmet "
        "traffic demand within the deployment budget."
    )

    if submitted:

        with st.spinner(
            "Evaluating infrastructure scenarios..."
        ):

            try:

                result = tools.optimize_deployment(
                    timestamp=timestamp.isoformat(),
                    max_deployments=budget,
                    strategy=STRATEGY_LABELS[
                        strategy_label
                    ],
                    forecasting_model=forecasting_model,
                    propagation_model=propagation_model,
                    allocation_policy=POLICY_LABELS[
                        policy_label
                    ],
                    small_cell_bias_db=0.0,
                )

                st.session_state[
                    "planning_result"
                ] = result

            except Exception as error:

                st.session_state.pop(
                    "planning_result",
                    None,
                )

                st.error(
                    f"Optimization failed: {error}"
                )

                return

    if "planning_result" not in st.session_state:

        st.info(
            "Select your planning requirements "
            "and run the optimization."
        )

        return

    result = st.session_state[
        "planning_result"
    ]

    baseline = result["baseline"]
    optimized = result["optimized"]
    improvements = result["improvements"]
    recommendation = result["recommendation"]
    statistics = result["search_statistics"]

    selected_sites = recommendation[
        "selected_small_cells"
    ]

    # --------------------------------------------------
    # Recommendation
    # --------------------------------------------------

    st.divider()

    st.subheader("Infrastructure recommendation")

    st.caption(
        f"Evaluated timestamp: {result['timestamp']} | "
        f"Policy: {result['allocation_policy']} | "
        f"Strategy: {result['strategy']} | "
        f"Forecast: {result['forecasting_model']} | "
        f"Propagation: {result['propagation_model']}"
    )

    if recommendation["independently_verified"]:

        st.success(
            "Deployment recommendation "
            "independently re-simulated."
        )

    else:

        st.warning(
            "Recommendation has not passed "
            "independent simulation verification."
        )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Recommended sites",
        ", ".join(selected_sites)
        if selected_sites
        else "None",
    )

    c2.metric(
        "Predicted demand",
        f"{optimized['total_demand_mbps']:.2f} Mbps",
    )

    c3.metric(
        "Optimized throughput",
        f"{optimized['total_throughput_mbps']:.2f} Mbps",
        delta=(
            f"{improvements['throughput_gain_percent']:.2f}%"
        ),
    )

    c4.metric(
        "Unmet demand",
        f"{optimized['unmet_demand_mbps']:.2f} Mbps",
        delta=(
            f"-{improvements['unmet_demand_reduction_percent']:.2f}%"
        ),
        delta_color="inverse",
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Traffic satisfaction",
        f"{optimized['traffic_satisfaction_percent']:.2f}%",
        delta=(
            f"{improvements['traffic_satisfaction_gain_pp']:.2f} pp"
        ),
    )

    c2.metric(
        "User satisfaction",
        f"{optimized['user_satisfaction_percent']:.2f}%",
        delta=(
            f"{improvements['user_satisfaction_gain_pp']:.2f} pp"
        ),
    )

    c3.metric(
        "Satisfaction fairness",
        f"{optimized['satisfaction_fairness']:.4f}",
        delta=(
            f"{improvements['fairness_change']:.4f}"
        ),
    )

    c4.metric(
        "Overloaded cells",
        optimized["num_overloaded_cells"],
        delta=(
            optimized["num_overloaded_cells"]
            - baseline["num_overloaded_cells"]
        ),
        delta_color="inverse",
    )

    # --------------------------------------------------
    # Network visualization
    # --------------------------------------------------

    st.divider()

    st.subheader("Infrastructure deployment map")

    left, right = st.columns([3, 1])

    with left:

        fig = topology_function(
            cache=cache,
            config=config,
            show_users=True,
            show_candidates=True,
            show_labels=True,
            deployed_sites=selected_sites,
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    with right:

        st.markdown("#### Selected infrastructure")

        for site in recommendation[
            "selected_site_details"
        ]:

            st.markdown(
                f"**{site['station_id']}**"
            )

            st.write(
                f"X: {site['x_m']:.1f} m"
            )

            st.write(
                f"Y: {site['y_m']:.1f} m"
            )

            st.divider()

        st.metric(
            "Deployment budget",
            recommendation[
                "maximum_allowed_deployments"
            ],
        )

        st.metric(
            "Budget used",
            recommendation[
                "num_selected_small_cells"
            ],
        )

        st.metric(
            "Additional PRBs",
            optimized["total_available_prbs"]
            - baseline["total_available_prbs"],
        )

    # --------------------------------------------------
    # Performance comparison
    # --------------------------------------------------

    st.divider()

    st.subheader("Baseline versus optimized network")

    left, right = st.columns(2)

    with left:

        st.markdown("#### Network capacity")

        st.plotly_chart(
            create_performance_chart(result),
            use_container_width=True,
        )

    with right:

        st.markdown("#### Quality of service")

        st.plotly_chart(
            create_satisfaction_chart(result),
            use_container_width=True,
        )

    comparison_fields = {
        "total_available_prbs":
            "Available PRBs",

        "total_throughput_mbps":
            "Throughput (Mbps)",

        "unmet_demand_mbps":
            "Unmet demand (Mbps)",

        "traffic_satisfaction_percent":
            "Traffic satisfaction (%)",

        "user_satisfaction_percent":
            "User satisfaction (%)",

        "satisfaction_fairness":
            "Satisfaction fairness",

        "fifth_percentile_throughput_mbps":
            "5th-percentile throughput (Mbps)",

        "num_overloaded_cells":
            "Overloaded cells",

        "maximum_offered_load_percent":
            "Maximum offered load (%)",

        "resource_deficit_prbs":
            "Resource deficit (PRBs)",

        "median_sinr_db":
            "Median SINR (dB)",
    }

    comparison = []

    for key, label in comparison_fields.items():

        comparison.append({
            "Metric": label,
            "Baseline": baseline[key],
            "Optimized": optimized[key],
            "Change": optimized[key] - baseline[key],
        })

    st.dataframe(
        pd.DataFrame(comparison).round(4),
        hide_index=True,
        use_container_width=True,
    )

    # --------------------------------------------------
    # Remaining congestion
    # --------------------------------------------------

    st.divider()

    st.subheader("Remaining congestion")

    remaining = optimized[
        "overloaded_cells"
    ]

    if remaining:

        st.warning(
            "The optimized network still has "
            f"{len(remaining)} overloaded cells: "
            + ", ".join(remaining)
        )

    else:

        st.success(
            "No overloaded cells remain "
            "in this simulated scenario."
        )

    if optimized[
        "fifth_percentile_throughput_mbps"
    ] <= 1e-9:

        st.warning(
            "Fifth-percentile throughput is zero. "
            "Some users remain severely underserved."
        )

    if (
        optimized["satisfaction_fairness"]
        < baseline["satisfaction_fairness"]
    ):

        st.warning(
            "The deployment improves capacity "
            "but reduces satisfaction fairness."
        )

    # --------------------------------------------------
    # Computational efficiency
    # --------------------------------------------------

    st.divider()

    st.subheader("Optimization efficiency")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Configurations evaluated",
        statistics["evaluated_configurations"],
    )

    c2.metric(
        "Possible configurations",
        statistics["total_possible_configurations"],
    )

    c3.metric(
        "Search reduction",
        f"{statistics['simulation_reduction_percent']:.2f}%",
    )

    c4.metric(
        "Search runtime",
        f"{statistics['search_runtime_seconds']:.3f} s",
    )

    evaluated = statistics[
        "evaluated_configurations"
    ]

    possible = statistics[
        "total_possible_configurations"
    ]

    st.progress(
        min(evaluated / possible, 1.0)
    )

    st.caption(
        f"Evaluated {evaluated} of "
        f"{possible} possible configurations."
    )

    if statistics[
        "global_optimality_guaranteed"
    ]:

        st.success(
            "Exhaustive search evaluated the "
            "configured candidate search space."
        )

    else:

        st.info(
            "Greedy search reduces computation "
            "but does not guarantee global optimality."
        )

    with st.expander(
        "Engineering methodology and limitations"
    ):

        st.markdown(
            """
            - Held-out spatial traffic predictions
              are reconstructed into user-level demands.

            - Cached propagation gains are used
              to evaluate received power and interference.

            - The digital twin iteratively estimates
              load-dependent SINR and resource demand.

            - Candidate deployments are evaluated
              using the selected allocation policy.

            - The objective is to minimize unmet
              traffic demand under a deployment budget.

            - The recommended configuration is
              independently re-simulated.

            This is a synthetic research prototype.
            Independent re-simulation does not constitute
            real-world validation or operational approval.
            """
        )

    with st.expander("Raw engineering results"):

        st.json(result)