from src.agent.evaluation import (
    PlanningRequirements,
    evaluate_agent_run,
)


def format_sites(sites: list[str]) -> str:

    return ", ".join(sites) if sites else "None"


def latest_successful_tool(
    experiment: dict,
    tool_name: str,
) -> dict | None:

    matches = [
        record
        for record in experiment["execution_history"]
        if record["tool_name"] == tool_name
        and record["success"]
    ]

    return matches[-1] if matches else None


def generate_verified_report(
    experiment: dict,
    requirements: PlanningRequirements,
) -> str:

    """
    Generate an authoritative engineering report
    directly from verified tool execution evidence.

    No LLM inference is required.
    """

    evaluation = evaluate_agent_run(
        experiment,
        requirements,
    )

    lines = [
        "# RAN-GPT Verified Capacity Planning Report",
        "",
        "## 1. Engineering verification",
        "",
    ]

    # Fail closed when the original task
    # requirements have not been satisfied.

    if not evaluation["engineering_task_success"]:

        lines.extend([
            "**Status: NOT VERIFIED**",
            "",
            "No approved infrastructure recommendation "
            "can be issued for this experiment.",
            "",
            "### Failed engineering checks",
            "",
        ])

        for item in evaluation["checks"]:

            if not item["passed"]:

                lines.append(
                    f"- {item['criterion']}: "
                    f"actual={item['actual']}, "
                    f"expected={item['expected']}"
                )

        lines.extend([
            "",
            "This result does not establish that "
            "all possible deployments are infeasible.",
            "",
        ])

        return "\n".join(lines)

    optimization_record = latest_successful_tool(
        experiment,
        "optimize_deployment",
    )

    validation_record = latest_successful_tool(
        experiment,
        "validate_recommendation",
    )

    optimization = optimization_record["result"]
    validation = validation_record["result"]

    baseline = validation["baseline"]
    proposed = validation["proposed"]
    improvements = validation["improvements"]

    recommendation = optimization["recommendation"]
    search = optimization["search_statistics"]

    sites = recommendation["selected_small_cells"]

    lines.extend([
        "**Status: VERIFIED — simulation only**",
        "",
        f"- Engineering checks passed: "
        f"{evaluation['passed_checks']}/"
        f"{evaluation['num_checks']}",

        f"- Independent validator: "
        f"{validation['validation_status']}",

        f"- Failed constraints: "
        f"{len(validation['failed_constraints'])}",

        "- Human authorization is required before "
        "any real infrastructure action.",
        "",
        "## 2. Simulation configuration",
        "",
        f"- Timestamp: {optimization['timestamp']}",

        f"- Forecasting model: "
        f"{optimization['forecasting_model']}",

        f"- Propagation model: "
        f"{optimization['propagation_model']}",

        f"- Resource allocation policy: "
        f"{optimization['allocation_policy']}",

        f"- Small-cell association bias: "
        f"{optimization['small_cell_bias_db']:.2f} dB",

        f"- Search strategy: "
        f"{optimization['strategy']}",

        f"- Forecast mode: "
        f"{optimization['forecast_mode']}",

        f"- Demand reconstruction: "
        f"{optimization['demand_reconstruction']}",
        "",
        "## 3. Infrastructure recommendation",
        "",
        f"**Selected sites: {format_sites(sites)}**",
        "",
        f"- Additional small cells: {len(sites)}",

        f"- Permitted budget: "
        f"{requirements.max_deployments}",

        f"- Existing macro cells: "
        f"{baseline['total_cells']}",

        f"- Total cells after deployment: "
        f"{proposed['total_cells']}",

        f"- Available PRBs after deployment: "
        f"{proposed['total_available_prbs']}",
        "",
        "| Site | X (m) | Y (m) | Height (m) |",
        "|---|---:|---:|---:|",
    ])

    for site in recommendation["selected_site_details"]:

        lines.append(
            f"| {site['station_id']} "
            f"| {site['x_m']:.2f} "
            f"| {site['y_m']:.2f} "
            f"| {site['height_m']:.2f} |"
        )

    lines.extend([
        "",
        "## 4. Verified network performance",
        "",
        "| Metric | Baseline | Proposed |",
        "|---|---:|---:|",
    ])

    metrics = [
        (
            "Predicted demand (Mbps)",
            "total_demand_mbps",
            2,
        ),
        (
            "Throughput (Mbps)",
            "total_throughput_mbps",
            2,
        ),
        (
            "Unmet demand (Mbps)",
            "unmet_demand_mbps",
            2,
        ),
        (
            "Traffic satisfaction (%)",
            "traffic_satisfaction_percent",
            2,
        ),
        (
            "User satisfaction (%)",
            "user_satisfaction_percent",
            2,
        ),
        (
            "Satisfaction fairness",
            "satisfaction_fairness",
            4,
        ),
        (
            "5th-percentile throughput (Mbps)",
            "fifth_percentile_throughput_mbps",
            4,
        ),
        (
            "Overloaded cells",
            "num_overloaded_cells",
            0,
        ),
        (
            "Resource deficit (PRBs)",
            "resource_deficit_prbs",
            2,
        ),
        (
            "Maximum offered load (%)",
            "maximum_offered_load_percent",
            2,
        ),
        (
            "Median SINR (dB)",
            "median_sinr_db",
            2,
        ),
    ]

    for label, key, precision in metrics:

        lines.append(
            f"| {label} "
            f"| {baseline[key]:.{precision}f} "
            f"| {proposed[key]:.{precision}f} |"
        )

    lines.extend([
        "",
        "## 5. Quantitative improvements",
        "",
        f"- Throughput gain: "
        f"{improvements['throughput_gain_mbps']:.2f} Mbps "
        f"({improvements['throughput_gain_percent']:.2f}%)",

        f"- Unmet demand reduction: "
        f"{improvements['unmet_demand_reduction_mbps']:.2f} "
        f"Mbps "
        f"({improvements['unmet_demand_reduction_percent']:.2f}%)",

        f"- Traffic satisfaction gain: "
        f"{improvements['traffic_satisfaction_gain_pp']:.2f} "
        f"percentage points",

        f"- User satisfaction gain: "
        f"{improvements['user_satisfaction_gain_pp']:.2f} "
        f"percentage points",

        f"- Resource deficit reduction: "
        f"{improvements['resource_deficit_reduction_prbs']:.2f} "
        f"PRBs",
        "",
        "## 6. Remaining congestion and trade-offs",
        "",
        f"- Relieved overloaded cells: "
        f"{format_sites(improvements['relieved_overloaded_cells'])}",

        f"- Remaining overloaded cells: "
        f"{format_sites(proposed['overloaded_cells'])}",

        f"- Newly overloaded cells: "
        f"{format_sites(improvements['newly_overloaded_cells'])}",
        "",
    ])

    if proposed["num_overloaded_cells"] > 0:

        lines.append(
            "The deployment improves network capacity "
            "but does not eliminate all congestion."
        )

    else:

        lines.append(
            "No overloaded cells remain in the "
            "evaluated simulation."
        )

    if proposed["fifth_percentile_throughput_mbps"] <= 1e-9:

        lines.extend([
            "",
            "**Lower-tail performance warning:** "
            "The fifth-percentile throughput remains "
            "zero. Aggregate throughput improvements "
            "do not guarantee adequate service for "
            "the lowest-performing users.",
        ])

    if proposed["median_sinr_db"] < baseline["median_sinr_db"]:

        lines.extend([
            "",
            "Median SINR decreases despite improved "
            "aggregate throughput. Infrastructure "
            "capacity and radio-link quality should "
            "therefore be evaluated separately.",
        ])

    if optimization["allocation_policy"] == "max_throughput":

        lines.extend([
            "",
            "Maximum-throughput allocation prioritizes "
            "resource-efficient traffic service and "
            "does not guarantee per-user fairness.",
        ])

    lines.extend([
        "",
        "## 7. Constraint validation",
        "",
        "| Constraint | Actual | Required | Status |",
        "|---|---|---|---|",
    ])

    for item in (
        validation["structural_checks"]
        + validation["performance_checks"]
    ):

        status = "PASS" if item["passed"] else "FAIL"

        lines.append(
            f"| {item['constraint']} "
            f"| {item['actual']} "
            f"| {item['required']} "
            f"| {status} |"
        )

    lines.extend([
        "",
        "## 8. Computational efficiency",
        "",
        f"- Evaluated configurations: "
        f"{search['evaluated_configurations']}",

        f"- Possible configurations: "
        f"{search['total_possible_configurations']}",

        f"- Search-space reduction: "
        f"{search['simulation_reduction_percent']:.2f}%",

        f"- Search runtime: "
        f"{search['search_runtime_seconds']:.4f} s",

        f"- Optimization tool runtime: "
        f"{optimization['total_runtime_seconds']:.4f} s",

        f"- Optimization verification simulations: "
        f"{search['verification_simulations']}",

        f"- Optimization simulations: "
        f"{search['total_simulations']}",

        f"- Total workflow simulations: "
        f"{evaluation['total_digital_twin_simulations']}",

        f"- LLM calls: {experiment['num_llm_calls']}",

        f"- Engineering tool calls: "
        f"{experiment['num_tool_calls']}",

        f"- LLM runtime: "
        f"{experiment['llm_runtime_seconds']:.4f} s",

        f"- Engineering runtime: "
        f"{experiment['tool_runtime_seconds']:.4f} s",

        f"- End-to-end agent runtime: "
        f"{experiment['total_runtime_seconds']:.4f} s",
        "",
    ])

    if search["global_optimality_guaranteed"]:

        lines.append(
            "Global optimality is established only "
            "within the enumerated candidate search "
            "space and modeled assumptions."
        )

    else:

        lines.append(
            "The search does not guarantee "
            "global optimality."
        )

    lines.extend([
        "",
        "## 9. Simulation limitations",
        "",
        "- The network and traffic data are synthetic.",
        "- Forecasts are retrospective held-out "
        "predictions, not live forecasts.",
        "- User demand is reconstructed from "
        "historical spatial demand profiles.",
        "- The simulator includes load-dependent "
        "inter-cell interference.",
        "- Detailed time-varying mobility and "
        "radio-channel evolution are not modeled.",
        "- Resource allocation uses simplified "
        "fractional PRB scheduling.",
        "- No real-world network deployment "
        "or measurement validation has been performed.",
        "- Results are conditional on the selected "
        "allocation policy and simulation assumptions.",
        "",
        "## 10. Final engineering decision",
        "",
        f"The proposed deployment of "
        f"{format_sites(sites)} satisfies the "
        f"specified constraints for the evaluated "
        f"synthetic traffic snapshot.",
        "",
        "This is a simulation-based recommendation, "
        "not authorization to deploy infrastructure.",
        "",
        "---",
        "",
        "Report generated deterministically from "
        "verified engineering tool results.",
    ])

    return "\n".join(lines)