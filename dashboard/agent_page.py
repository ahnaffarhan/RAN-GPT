import json
from pathlib import Path
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.agent.evaluation import (
    PlanningRequirements,
)

from src.agent.efficient_agent import (
    EfficientVerifiedRANAgent,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPERIMENT_DIR = (
    PROJECT_ROOT
    / "results/verified_agent_experiments"
)

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "results/forecasting/test_predictions.csv"
)


DEFAULT_REQUEST = (
    "Investigate the predicted network congestion. "
    "Recommend a small-cell deployment that minimizes "
    "unmet traffic demand within the operator's budget. "
    "Use the engineering tools to analyze congestion, "
    "optimize the deployment and independently validate "
    "the recommendation."
)


# --------------------------------------------------
# Experiment loading
# --------------------------------------------------

def load_recorded_experiments():

    experiments = []

    for path in sorted(
        EXPERIMENT_DIR.glob("verified_agent_run_*.json"),
        reverse=True,
    ):

        try:

            with path.open() as file:

                experiment = json.load(file)

            experiments.append(
                (path, experiment)
            )

        except (OSError, ValueError):

            continue

    return experiments


@st.cache_data
def load_available_timestamps():

    predictions = pd.read_csv(
        PREDICTIONS_PATH,
        parse_dates=["timestamp"],
    )

    return sorted(
        predictions["timestamp"]
        .drop_duplicates()
        .tolist()
    )


# --------------------------------------------------
# Agent evidence extraction
# --------------------------------------------------

def get_latest_tool_result(
    experiment,
    tool_name,
):

    for execution in reversed(
        experiment.get("execution_history", [])
    ):

        if (
            execution.get("tool_name") == tool_name
            and execution.get("success", False)
        ):

            return execution.get("result")

    return None


# --------------------------------------------------
# Runtime visualization
# --------------------------------------------------

def create_runtime_figure(experiment):

    llm_time = experiment.get(
        "llm_runtime_seconds",
        0,
    )

    tool_time = experiment.get(
        "tool_runtime_seconds",
        0,
    )

    reporting_time = experiment.get(
        "reporting_runtime_seconds",
        0,
    )

    total_time = experiment.get(
        "total_runtime_seconds",
        0,
    )

    other_time = max(
        total_time
        - llm_time
        - tool_time
        - reporting_time,
        0,
    )

    fig = go.Figure(
        go.Pie(
            labels=[
                "LLM inference",
                "Engineering tools",
                "Report generation",
                "Other overhead",
            ],
            values=[
                llm_time,
                tool_time,
                reporting_time,
                other_time,
            ],
            hole=0.6,
            marker=dict(
                colors=[
                    "#A855F7",
                    "#3B82F6",
                    "#22C55E",
                    "#94A3B8",
                ]
            ),
            textinfo="percent",
            hovertemplate=(
                "%{label}<br>"
                "%{value:.4f} seconds"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        height=330,
        margin=dict(
            l=20,
            r=20,
            t=20,
            b=20,
        ),
        annotations=[
            dict(
                text=f"{total_time:.2f} s",
                x=0.5,
                y=0.5,
                font_size=20,
                showarrow=False,
            )
        ],
    )

    return fig


# --------------------------------------------------
# Execution trace
# --------------------------------------------------

def render_execution_trace(experiment):

    st.subheader("Observable engineering trace")

    history = experiment.get(
        "execution_history",
        [],
    )

    if not history:

        st.info("No engineering tools were executed.")

        return

    for index, execution in enumerate(
        history,
        start=1,
    ):

        tool_name = execution.get(
            "tool_name",
            "Unknown tool",
        )

        success = execution.get(
            "success",
            False,
        )

        runtime = execution.get(
            "runtime_seconds",
            0,
        )

        status = (
            "SUCCESS"
            if success
            else "REJECTED"
        )

        icon = "✅" if success else "❌"

        with st.expander(
            f"{icon} {index}. {tool_name} "
            f"— {status} — {runtime:.4f} s"
        ):

            st.markdown("**Tool arguments**")

            st.json(
                execution.get("arguments", {})
            )

            if success:

                st.markdown("**Engineering evidence**")

                st.json(
                    execution.get("result", {})
                )

            else:

                st.error(
                    execution.get(
                        "error",
                        "Unknown error",
                    )
                )


# --------------------------------------------------
# Verification results
# --------------------------------------------------

def render_verification(experiment):

    st.subheader("Engineering verification")

    evaluation = experiment.get(
        "engineering_evaluation",
        {},
    )

    passed = evaluation.get(
        "passed_checks",
        0,
    )

    total = evaluation.get(
        "num_checks",
        0,
    )

    success = evaluation.get(
        "engineering_task_success",
        False,
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Passed checks",
        f"{passed}/{total}",
    )

    c2.metric(
        "Failed checks",
        evaluation.get(
            "failed_checks",
            0,
        ),
    )

    c3.metric(
        "Validator approved",
        "Yes"
        if evaluation.get(
            "validator_approved",
            False,
        )
        else "No",
    )

    if success:

        st.success(
            "All required engineering checks passed."
        )

    else:

        st.error(
            "The recommendation has not passed "
            "engineering verification."
        )

    if total > 0:

        st.progress(
            min(passed / total, 1.0)
        )

    checks = evaluation.get(
        "checks",
        [],
    )

    if checks:

        records = []

        for check in checks:

            records.append({
                "Engineering criterion":
                    check.get("criterion"),

                "Status":
                    "PASS"
                    if check.get("passed")
                    else "FAIL",

                "Actual":
                    str(check.get("actual")),

                "Expected":
                    str(check.get("expected")),
            })

        with st.expander(
            "Inspect individual engineering checks"
        ):

            st.dataframe(
                pd.DataFrame(records),
                hide_index=True,
                use_container_width=True,
            )


# --------------------------------------------------
# Recommendation visualization
# --------------------------------------------------

def render_agent_recommendation(
    experiment,
    cache,
    config,
    topology_function,
):

    evaluation = experiment.get(
        "engineering_evaluation",
        {},
    )

    if not evaluation.get(
        "engineering_task_success",
        False,
    ):

        st.warning(
            "No verified deployment recommendation "
            "is available for this experiment."
        )

        return

    optimization = get_latest_tool_result(
        experiment,
        "optimize_deployment",
    )

    if not optimization:

        st.warning(
            "Optimization evidence is unavailable."
        )

        return

    recommendation = optimization[
        "recommendation"
    ]

    baseline = optimization["baseline"]

    optimized = optimization["optimized"]

    improvements = optimization[
        "improvements"
    ]

    selected_sites = recommendation[
        "selected_small_cells"
    ]

    st.subheader("Verified infrastructure recommendation")

    st.caption(
        f"Allocation policy: "
        f"{optimization['allocation_policy']} | "
        f"Strategy: {optimization['strategy']}"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Recommended sites",
        ", ".join(selected_sites)
        if selected_sites
        else "None",
    )

    c2.metric(
        "Optimized throughput",
        f"{optimized['total_throughput_mbps']:.2f} Mbps",
        delta=(
            f"{improvements['throughput_gain_percent']:.2f}%"
        ),
    )

    c3.metric(
        "Traffic satisfaction",
        f"{optimized['traffic_satisfaction_percent']:.2f}%",
    )

    c4.metric(
        "User satisfaction",
        f"{optimized['user_satisfaction_percent']:.2f}%",
    )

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

    metrics = [
        (
            "Throughput (Mbps)",
            "total_throughput_mbps",
        ),
        (
            "Unmet demand (Mbps)",
            "unmet_demand_mbps",
        ),
        (
            "Traffic satisfaction (%)",
            "traffic_satisfaction_percent",
        ),
        (
            "User satisfaction (%)",
            "user_satisfaction_percent",
        ),
        (
            "Satisfaction fairness",
            "satisfaction_fairness",
        ),
        (
            "5th-percentile throughput (Mbps)",
            "fifth_percentile_throughput_mbps",
        ),
        (
            "Overloaded cells",
            "num_overloaded_cells",
        ),
    ]

    comparison = []

    for label, key in metrics:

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
# Main experiment results
# --------------------------------------------------

def render_experiment(
    experiment,
    cache,
    config,
    topology_function,
):

    st.divider()

    st.subheader("Agent execution summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Agent status",
        experiment.get(
            "status",
            "Unknown",
        ).replace("_", " ").title(),
    )

    c2.metric(
        "LLM calls",
        experiment.get("num_llm_calls", 0),
    )

    c3.metric(
        "Engineering calls",
        experiment.get("num_tool_calls", 0),
    )

    c4.metric(
        "Total runtime",
        f"{experiment.get('total_runtime_seconds', 0):.2f} s",
    )

    if experiment.get(
        "early_termination",
        False,
    ):

        st.success(
            "Engineering verification completed. "
            "Agent inference terminated early."
        )

    with st.expander("Original operator request"):

        st.write(
            experiment.get("user_request", "")
        )

        st.json(
            experiment.get("requirements", {})
        )

    left, right = st.columns(2)

    with left:

        st.subheader("Runtime breakdown")

        st.plotly_chart(
            create_runtime_figure(experiment),
            use_container_width=True,
        )

    with right:

        st.subheader("Execution statistics")

        evaluation = experiment.get(
            "engineering_evaluation",
            {},
        )

        st.metric(
            "Digital twin simulations",
            evaluation.get(
                "total_digital_twin_simulations",
                0,
            ),
        )

        st.metric(
            "Engineering runtime",
            f"{experiment.get('tool_runtime_seconds', 0):.4f} s",
        )

        st.metric(
            "LLM runtime",
            f"{experiment.get('llm_runtime_seconds', 0):.2f} s",
        )

        st.metric(
            "Generated tokens",
            experiment.get(
                "generated_tokens",
                0,
            ),
        )

    st.divider()

    render_execution_trace(experiment)

    st.divider()

    render_verification(experiment)

    st.divider()

    render_agent_recommendation(
        experiment,
        cache,
        config,
        topology_function,
    )

    st.divider()

    st.subheader("Engineering report")

    report = experiment.get(
        "final_response",
        "No report available.",
    )

    st.markdown(report)

    st.download_button(
        "Download engineering report",
        data=report,
        file_name="ran_gpt_engineering_report.md",
        mime="text/markdown",
    )

    st.download_button(
        "Download complete experiment evidence",
        data=json.dumps(
            experiment,
            indent=2,
            default=str,
        ),
        file_name="ran_gpt_agent_experiment.json",
        mime="application/json",
    )


# --------------------------------------------------
# AI Agent dashboard page
# --------------------------------------------------

def render_ai_agent(
    cache,
    config,
    topology_function,
):

    st.title("Autonomous RAN Planning Agent")

    st.caption(
        "Local Qwen3-8B reasoning with constrained "
        "engineering tools and deterministic verification."
    )

    mode = st.radio(
        "Execution mode",
        [
            "Recorded experiment",
            "Live autonomous agent",
        ],
        horizontal=True,
    )

    # --------------------------------------------------
    # Recorded mode
    # --------------------------------------------------

    if mode == "Recorded experiment":

        st.info(
            "Replaying a previously executed experiment. "
            "No new LLM inference or engineering "
            "simulation is performed."
        )

        experiments = load_recorded_experiments()

        if not experiments:

            st.warning(
                "No recorded agent experiments found."
            )

            return

        options = list(
            range(len(experiments))
        )

        successful_indices = [
            index
            for index, (_, experiment)
            in enumerate(experiments)
            if experiment.get(
                "engineering_evaluation", {}
            ).get(
                "engineering_task_success",
                False,
            )
        ]

        default_index = (
            successful_indices[0]
            if successful_indices
            else 0
        )

        selected_index = st.selectbox(
            "Select recorded experiment",
            options,
            index=default_index,
            format_func=lambda index: (
                experiments[index][0].stem
                + " | "
                + experiments[index][1].get(
                    "status",
                    "unknown",
                )
            ),
        )

        path, experiment = experiments[
            selected_index
        ]

        st.caption(
            f"Source: {path.name}"
        )

        render_experiment(
            experiment,
            cache,
            config,
            topology_function,
        )

        return

    # --------------------------------------------------
    # Live mode
    # --------------------------------------------------

    st.warning(
        "Live execution requires Ollama and Qwen3-8B. "
        "Inference may take a minute or longer."
    )

    timestamps = load_available_timestamps()

    default_timestamp = pd.Timestamp(
        "2026-11-23 18:00:00"
    )

    default_index = (
        timestamps.index(default_timestamp)
        if default_timestamp in timestamps
        else 0
    )

    with st.form("agent_planning_form"):

        request = st.text_area(
            "Describe the planning problem",
            value=DEFAULT_REQUEST,
            height=150,
        )

        left, right = st.columns(2)

        with left:

            timestamp = st.selectbox(
                "Forecast timestamp",
                timestamps,
                index=default_index,
                format_func=lambda value:
                    value.strftime(
                        "%d %b %Y — %H:%M"
                    ),
            )

            budget = st.slider(
                "Maximum additional small cells",
                1,
                3,
                3,
            )

            strategy = st.selectbox(
                "Optimization strategy",
                ["greedy", "exhaustive"],
            )

        with right:

            min_traffic = st.slider(
                "Minimum traffic satisfaction (%)",
                0,
                100,
                50,
            )

            min_users = st.slider(
                "Minimum user satisfaction (%)",
                0,
                100,
                10,
            )

            policy = st.selectbox(
                "Allocation policy",
                [
                    "Agent decides",
                    "proportional",
                    "max_min",
                    "max_throughput",
                ],
            )

        require_improvement = st.checkbox(
            "Require positive performance improvement",
            value=True,
        )

        submitted = st.form_submit_button(
            "Run autonomous planning agent",
            type="primary",
            use_container_width=True,
        )

    st.caption(
        "Structured operator requirements are "
        "authoritative. The agent cannot relax them."
    )

    if submitted:

        requirements = PlanningRequirements(
            timestamp=timestamp.isoformat(),
            max_deployments=budget,
            strategy=strategy,
            min_traffic_satisfaction_percent=float(
                min_traffic
            ),
            min_user_satisfaction_percent=float(
                min_users
            ),
            require_improvement=require_improvement,
            allocation_policy=(
                None
                if policy == "Agent decides"
                else policy
            ),
        )

        full_request = (
            request.strip()
            + "\n\nUse the structured operator "
            "requirements supplied to the agent. "
            "Do not change or relax these constraints."
        )

        st.session_state.pop(
            "live_agent_result",
            None,
        )

        with st.spinner(
            "Agent reasoning and engineering "
            "verification in progress..."
        ):

            try:

                agent = EfficientVerifiedRANAgent(
                    requirements=requirements,
                    model="qwen3:8b",
                    max_iterations=6,
                    max_tool_calls=12,
                    context_window=8192,
                    max_output_tokens=512,
                    temperature=0.0,
                    verbose=True,
                )

                result = agent.run(
                    full_request
                )

                experiment = result.to_dict()

                experiment[
                    "efficiency_statistics"
                ] = agent.get_efficiency_statistics()

                experiment[
                    "locked_configuration"
                ] = (
                    agent.registry
                    .get_locked_configuration()
                )

                EXPERIMENT_DIR.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                run_id = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                output_path = (
                    EXPERIMENT_DIR
                    / f"verified_agent_run_dashboard_{run_id}.json"
                )

                output_path.write_text(
                    json.dumps(
                        experiment,
                        indent=2,
                        default=str,
                    )
                )

                st.session_state[
                    "live_agent_result"
                ] = experiment

            except Exception as error:

                st.error(
                    f"Agent execution failed: {error}"
                )

                return

    if "live_agent_result" in st.session_state:

        render_experiment(
            st.session_state[
                "live_agent_result"
            ],
            cache,
            config,
            topology_function,
        )

    else:

        st.info(
            "Configure the operator requirements "
            "and start the autonomous agent."
        )