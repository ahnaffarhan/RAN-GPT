import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results"

POLICY_NAMES = {
    "proportional": "Proportional",
    "max_min": "Max-min PRB",
    "max_throughput": "Max-throughput",
}

POLICY_COLORS = {
    "Proportional": "#94A3B8",
    "Max-min PRB": "#3B82F6",
    "Max-throughput": "#22C55E",
}


@st.cache_data
def load_csv(relative_path):

    return pd.read_csv(
        RESULTS_DIR / relative_path
    )


def load_json(relative_path):

    with (RESULTS_DIR / relative_path).open() as file:

        return json.load(file)


def create_bar_chart(
    labels,
    values,
    colors,
    yaxis_title,
    height=350,
    decimals=2,
):

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[
                f"{value:.{decimals}f}"
                for value in values
            ],
            textposition="outside",
            cliponaxis=False,
        )
    )

    fig.update_layout(
        height=height,
        yaxis_title=yaxis_title,
        showlegend=False,
        margin=dict(
            l=20,
            r=20,
            t=40,
            b=20,
        ),
    )

    fig.update_yaxes(
        rangemode="tozero"
    )

    return fig


# --------------------------------------------------
# Experiment 1: Traffic forecasting
# --------------------------------------------------

def render_forecasting_experiment():

    st.subheader(
        "Experiment 1 — Traffic forecasting"
    )

    st.caption(
        "XGBoost versus persistence on "
        "chronologically held-out synthetic traffic."
    )

    predictions = load_csv(
        "forecasting/test_predictions.csv"
    )

    actual = predictions["actual_mbps"]

    xgb_mae = (
        predictions["xgboost_mbps"] - actual
    ).abs().mean()

    persistence_mae = (
        predictions["persistence_mbps"] - actual
    ).abs().mean()

    reduction = (
        1 - xgb_mae / persistence_mae
    ) * 100

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "XGBoost MAE",
        f"{xgb_mae:.2f} Mbps",
    )

    c2.metric(
        "Persistence MAE",
        f"{persistence_mae:.2f} Mbps",
    )

    c3.metric(
        "MAE reduction",
        f"{reduction:.2f}%",
    )

    fig = create_bar_chart(
        labels=[
            "Persistence",
            "XGBoost",
        ],
        values=[
            persistence_mae,
            xgb_mae,
        ],
        colors=[
            "#94A3B8",
            "#3B82F6",
        ],
        yaxis_title="Zone-level MAE (Mbps)",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.success(
        "XGBoost reduces zone-level prediction "
        f"MAE by {reduction:.2f}% on the "
        "held-out synthetic dataset."
    )


# --------------------------------------------------
# Experiment 2: Allocation policies
# --------------------------------------------------

def render_policy_experiment():

    st.subheader(
        "Experiment 2 — Radio resource allocation"
    )

    st.caption(
        "Same traffic snapshot, propagation model "
        "and three-cell deployment budget."
    )

    df = load_csv(
        "allocation_policy_benchmark/policy_results.csv"
    )

    df = df[
        df["search_strategy"] == "exhaustive"
    ].copy()

    df["Policy"] = df[
        "allocation_policy"
    ].map(POLICY_NAMES)

    labels = df["Policy"].tolist()

    colors = [
        POLICY_COLORS[label]
        for label in labels
    ]

    best_throughput = df.loc[
        df["optimized_throughput_mbps"].idxmax()
    ]

    best_users = df.loc[
        df[
            "optimized_user_satisfaction_percent"
        ].idxmax()
    ]

    best_fairness = df.loc[
        df["optimized_fairness"].idxmax()
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Highest throughput",
        f"{best_throughput['optimized_throughput_mbps']:.2f} Mbps",
    )

    c2.metric(
        "Highest user satisfaction",
        f"{best_users['optimized_user_satisfaction_percent']:.2f}%",
    )

    c3.metric(
        "Highest fairness",
        f"{best_fairness['optimized_fairness']:.4f}",
    )

    left, right = st.columns(2)

    with left:

        st.markdown("#### Network throughput")

        st.plotly_chart(
            create_bar_chart(
                labels=labels,
                values=df[
                    "optimized_throughput_mbps"
                ].tolist(),
                colors=colors,
                yaxis_title="Throughput (Mbps)",
            ),
            use_container_width=True,
        )

    with right:

        st.markdown("#### User satisfaction")

        st.plotly_chart(
            create_bar_chart(
                labels=labels,
                values=df[
                    "optimized_user_satisfaction_percent"
                ].tolist(),
                colors=colors,
                yaxis_title="Satisfied users (%)",
            ),
            use_container_width=True,
        )

    left, right = st.columns(2)

    with left:

        st.markdown("#### Satisfaction fairness")

        st.plotly_chart(
            create_bar_chart(
                labels=labels,
                values=df[
                    "optimized_fairness"
                ].tolist(),
                colors=colors,
                yaxis_title="Jain fairness index",
                decimals=4,
            ),
            use_container_width=True,
        )

    with right:

        st.markdown(
            "#### Fifth-percentile throughput"
        )

        st.plotly_chart(
            create_bar_chart(
                labels=labels,
                values=(
                    df[
                        "optimized_p5_throughput_mbps"
                    ] * 1000
                ).tolist(),
                colors=colors,
                yaxis_title="Throughput (kbps)",
            ),
            use_container_width=True,
        )

    # Throughput-fairness trade-off.

    st.markdown(
        "#### Throughput–fairness trade-off"
    )

    fig = go.Figure()

    for _, row in df.iterrows():

        fig.add_trace(
            go.Scatter(
                x=[
                    row["optimized_throughput_mbps"]
                ],
                y=[
                    row["optimized_fairness"]
                ],
                mode="markers+text",
                name=row["Policy"],
                text=[row["Policy"]],
                textposition="top center",
                marker=dict(
                    size=22,
                    color=POLICY_COLORS[
                        row["Policy"]
                    ],
                ),
            )
        )

    fig.update_layout(
        height=400,
        xaxis_title="Network throughput (Mbps)",
        yaxis_title="Satisfaction fairness",
        showlegend=False,
        margin=dict(
            l=30,
            r=50,
            t=40,
            b=30,
        ),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    display_columns = {
        "Policy": "Policy",

        "selected_sites":
            "Selected sites",

        "optimized_throughput_mbps":
            "Throughput (Mbps)",

        "optimized_traffic_satisfaction_percent":
            "Traffic satisfaction (%)",

        "optimized_user_satisfaction_percent":
            "User satisfaction (%)",

        "optimized_fairness":
            "Fairness",

        "optimized_overloaded_cells":
            "Overloaded cells",
    }

    st.dataframe(
        df[
            list(display_columns.keys())
        ].rename(
            columns=display_columns
        ).round(4),
        hide_index=True,
        use_container_width=True,
    )

    st.info(
        "Max-throughput provides the highest "
        "aggregate capacity, while max-min PRB "
        "allocation achieves better user "
        "satisfaction and fairness in this scenario."
    )


# --------------------------------------------------
# Experiment 3: Search efficiency
# --------------------------------------------------

def render_search_experiment():

    st.subheader(
        "Experiment 3 — Optimization efficiency"
    )

    df = load_csv(
        "allocation_policy_benchmark/search_comparison.csv"
    )

    labels = df[
        "allocation_policy"
    ].map(POLICY_NAMES)

    first = df.iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Exhaustive evaluations",
        int(first["exhaustive_evaluations"]),
    )

    c2.metric(
        "Greedy evaluations",
        int(first["greedy_evaluations"]),
    )

    c3.metric(
        "Evaluation reduction",
        f"{first['evaluation_reduction_percent']:.2f}%",
    )

    c4.metric(
        "Maximum observed gap",
        f"{df['optimality_gap_percent'].max():.2f}%",
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Exhaustive",
            x=labels,
            y=df["exhaustive_evaluations"],
            marker_color="#94A3B8",
        )
    )

    fig.add_trace(
        go.Bar(
            name="Greedy",
            x=labels,
            y=df["greedy_evaluations"],
            marker_color="#22C55E",
        )
    )

    fig.update_layout(
        barmode="group",
        height=400,
        yaxis_title="Configurations evaluated",
        margin=dict(
            l=20,
            r=20,
            t=30,
            b=20,
        ),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.dataframe(
        df.round(4),
        hide_index=True,
        use_container_width=True,
    )

    st.success(
        "Greedy search recovered the exhaustive "
        "optimum under all three tested policies "
        "while evaluating 92.53% fewer configurations."
    )

    st.caption(
        "This is an empirical result for the "
        "tested snapshot, not a general "
        "optimality guarantee."
    )


# --------------------------------------------------
# Experiment 4: Robust optimization
# --------------------------------------------------

def render_robust_experiment():

    st.subheader(
        "Experiment 4 — Robust capacity planning"
    )

    st.caption(
        "Recorded results from the six-snapshot "
        "robust optimization experiment."
    )

    # Recorded experimental values.
    # These are not new simulations.

    baseline_mean = 311.6905
    optimized_mean = 260.2345

    baseline_worst = 655.5869
    optimized_worst = 509.4734

    mean_reduction = (
        1 - optimized_mean / baseline_mean
    ) * 100

    worst_reduction = (
        1 - optimized_worst / baseline_worst
    ) * 100

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Traffic scenarios",
        6,
    )

    c2.metric(
        "Mean unmet demand reduction",
        f"{mean_reduction:.2f}%",
    )

    c3.metric(
        "Worst-case reduction",
        f"{worst_reduction:.2f}%",
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Baseline",
            x=[
                "Mean unmet demand",
                "Worst-case unmet demand",
            ],
            y=[
                baseline_mean,
                baseline_worst,
            ],
            marker_color="#94A3B8",
        )
    )

    fig.add_trace(
        go.Bar(
            name="Robust deployment",
            x=[
                "Mean unmet demand",
                "Worst-case unmet demand",
            ],
            y=[
                optimized_mean,
                optimized_worst,
            ],
            marker_color="#22C55E",
        )
    )

    fig.update_layout(
        height=400,
        barmode="group",
        yaxis_title="Unmet demand (Mbps)",
        margin=dict(
            l=20,
            r=20,
            t=30,
            b=20,
        ),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.markdown("#### Robust objective")

    st.latex(
        r"J(S)=(1-\lambda)\frac{1}{T}"
        r"\sum_{t=1}^{T}U_t(S)"
        r"+\lambda\max_t U_t(S)"
    )

    st.markdown(
        """
        - $S$: selected small-cell deployment.
        - $U_t(S)$: unmet traffic demand in scenario $t$.
        - $T$: number of traffic scenarios.
        - $\\lambda$: weight assigned to worst-case risk.
        """
    )

    st.write(
        "Balanced-risk deployment: S1, S6, S13."
    )

    st.write(
        "Risk weight: 0.5."
    )

    st.caption(
        "These values are recorded experimental "
        "results evaluated against actual synthetic "
        "traffic. The six snapshots are development "
        "scenarios, not independent real-world trials."
    )


# --------------------------------------------------
# Experiment 5: Agent efficiency
# --------------------------------------------------

def render_agent_experiment():

    st.subheader(
        "Experiment 5 — Agent reliability and latency"
    )

    experiment_paths = [
        (
            "Original agent",
            "agent_experiments/"
            "agent_run_20261128_035930.json",
        ),
        (
            "Failed verified agent",
            "verified_agent_experiments/"
            "verified_agent_run_20261128_041751.json",
        ),
        (
            "Optimized verified agent",
            "verified_agent_experiments/"
            "verified_agent_run_20261128_043155.json",
        ),
    ]

    records = []

    for label, path in experiment_paths:

        try:

            experiment = load_json(path)

        except (OSError, ValueError):

            st.warning(
                f"Experiment file unavailable: {path}"
            )

            continue

        records.append({
            "Agent": label,

            "Runtime (s)": experiment.get(
                "total_runtime_seconds", 0
            ),

            "LLM calls": experiment.get(
                "num_llm_calls", 0
            ),

            "Engineering calls": experiment.get(
                "num_tool_calls", 0
            ),

            "Status": experiment.get(
                "status", "unknown"
            ),
        })

    if not records:

        return

    df = pd.DataFrame(records)

    colors = {
        "Original agent": "#94A3B8",
        "Failed verified agent": "#EF4444",
        "Optimized verified agent": "#22C55E",
    }

    fig = create_bar_chart(
        labels=df["Agent"].tolist(),
        values=df["Runtime (s)"].tolist(),
        colors=[
            colors[label]
            for label in df["Agent"]
        ],
        yaxis_title="Execution time (seconds)",
        height=400,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.dataframe(
        df.round(4),
        hide_index=True,
        use_container_width=True,
    )

    runtimes = df.set_index(
        "Agent"
    )["Runtime (s)"]

    if (
        "Original agent" in runtimes
        and "Optimized verified agent" in runtimes
    ):

        original = runtimes[
            "Original agent"
        ]

        optimized = runtimes[
            "Optimized verified agent"
        ]

        reduction = (
            1 - optimized / original
        ) * 100

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Runtime reduction",
            f"{reduction:.2f}%",
        )

        c2.metric(
            "Observed speedup",
            f"{original / optimized:.2f}x",
        )

        c3.metric(
            "Optimized runtime",
            f"{optimized:.2f} s",
        )

    st.markdown(
        "#### Engineering improvements"
    )

    improvements = pd.DataFrame({
        "Mechanism": [
            "Configuration locking",
            "Duplicate-call caching",
            "Compact engineering evidence",
            "Repeated-loop termination",
            "Engineering-driven early termination",
            "Deterministic reporting",
        ],

        "Purpose": [
            "Prevent inconsistent simulation settings",
            "Avoid redundant engineering computations",
            "Reduce LLM context size",
            "Stop repetitive agent behavior",
            "Avoid unnecessary inference calls",
            "Prevent unsupported numerical claims",
        ],
    })

    st.dataframe(
        improvements,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "Latency results are individual observed "
        "runs on the local MacBook Air M1. "
        "Several optimization mechanisms changed "
        "together, so their individual effects "
        "have not been isolated."
    )


# --------------------------------------------------
# Main research experiments page
# --------------------------------------------------

def render_research_experiments():

    st.title("Research Experiments")

    st.caption(
        "Experimental evaluation of forecasting, "
        "network optimization and agentic "
        "decision support."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Forecast MAE reduction",
        "26.41%",
    )

    c2.metric(
        "Search evaluation reduction",
        "92.53%",
    )

    c3.metric(
        "Agent runtime reduction",
        "63.93%",
    )

    c4.metric(
        "Engineering verification",
        "34/34",
    )

    st.divider()

    tabs = st.tabs([
        "Forecasting",
        "Allocation policies",
        "Search efficiency",
        "Robust planning",
        "Agent efficiency",
    ])

    with tabs[0]:

        render_forecasting_experiment()

    with tabs[1]:

        render_policy_experiment()

    with tabs[2]:

        render_search_experiment()

    with tabs[3]:

        render_robust_experiment()

    with tabs[4]:

        render_agent_experiment()

    st.divider()

    with st.expander(
        "Research limitations and future work"
    ):

        st.markdown(
            """
            **Current limitations**

            - Synthetic network topology and traffic.
            - Statistical Sionna PHY propagation,
              rather than a site-specific ray-traced city.
            - Simplified SISO resource allocation.
            - Fractional PRB allocation.
            - Historical user-level demand reconstruction.
            - Limited deployment candidate space.
            - Retrospective held-out forecast replay.
            - Limited agent latency experiments.
            - No validation against commercial RAN data.

            **Future research**

            - Site-specific Sionna RT propagation.
            - Real network traffic and performance counters.
            - Spatial-temporal graph neural networks.
            - Forecast uncertainty quantification.
            - Multi-objective infrastructure optimization.
            - Long-horizon capacity planning.
            - Larger deployment search spaces.
            - Integration with an existing network
              digital twin.
            """
        )