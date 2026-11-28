def select_fields(source, fields):

    return {
        field: source[field]
        for field in fields
        if field in source
    }


def compact_metrics(metrics):

    return select_fields(
        metrics,
        [
            "total_demand_mbps",
            "total_throughput_mbps",
            "unmet_demand_mbps",
            "traffic_satisfaction_percent",
            "user_satisfaction_percent",
            "num_overloaded_cells",
            "overloaded_cells",
            "converged",
        ],
    )


def compact_engineering_response(response):
    """
    Reduce the evidence sent to the LLM without
    modifying the original engineering results.
    """

    compact = select_fields(
        response,
        [
            "tool_name",
            "success",
            "error",
            "remaining_tool_calls",
            "cache_hit",
            "duplicate_call",
            "message",
        ],
    )

    if not response["success"]:

        return compact

    name = response["tool_name"]

    result = response["result"]

    common = select_fields(
        result,
        [
            "timestamp",
            "forecasting_model",
            "propagation_model",
            "allocation_policy",
            "small_cell_bias_db",
        ],
    )

    if name == "analyze_congestion":

        common["network_summary"] = select_fields(
            result["network_summary"],
            [
                "total_demand_mbps",
                "total_throughput_mbps",
                "total_unmet_demand_mbps",
                "traffic_satisfaction_percent",
                "user_satisfaction_percent",
                "num_overloaded_cells",
                "most_congested_cell",
                "converged",
            ],
        )

        common["overloaded_cells"] = (
            result["congestion_classification"][
                "overloaded_cells"
            ]
        )

        common["next_required_stage"] = (
            "optimize_deployment"
        )

    elif name == "optimize_deployment":

        common["strategy"] = result["strategy"]

        common["recommendation"] = select_fields(
            result["recommendation"],
            [
                "selected_small_cells",
                "num_selected_small_cells",
                "budget_satisfied",
                "independently_verified",
            ],
        )

        common["baseline"] = compact_metrics(
            result["baseline"]
        )

        common["optimized"] = compact_metrics(
            result["optimized"]
        )

        common["search_statistics"] = select_fields(
            result["search_statistics"],
            [
                "evaluated_configurations",
                "total_possible_configurations",
                "global_optimality_guaranteed",
            ],
        )

        common["next_required_stage"] = (
            "validate_recommendation"
        )

    elif name == "validate_recommendation":

        common.update(
            select_fields(
                result,
                [
                    "approved",
                    "validation_status",
                    "proposed_small_cells",
                    "failed_constraints",
                    "structurally_valid",
                    "operationally_feasible",
                ],
            )
        )

        if "proposed" in result:

            common["proposed"] = compact_metrics(
                result["proposed"]
            )

        if result["approved"]:

            common["next_required_stage"] = (
                "engineering_completion_check"
            )

        else:

            common["next_required_stage"] = (
                "investigate_failed_constraints"
            )

    elif name == "simulate_deployment":

        common["baseline"] = compact_metrics(
            result["baseline"]
        )

        common["proposed"] = compact_metrics(
            result["proposed"]
        )

        common["improvements"] = select_fields(
            result["improvements"],
            [
                "throughput_gain_mbps",
                "unmet_demand_reduction_mbps",
                "traffic_satisfaction_gain_pp",
                "user_satisfaction_gain_pp",
            ],
        )

    elif name == "forecast_traffic":

        common.update(
            select_fields(
                result,
                [
                    "total_predicted_demand_mbps",
                    "predicted_demand_per_zone_mbps",
                    "highest_demand_zone",
                    "forecast_mode",
                ],
            )
        )

    elif name == "get_network_overview":

        common.update(
            select_fields(
                result,
                [
                    "network_name",
                    "area",
                    "radio_configuration",
                    "population",
                ],
            )
        )

        infrastructure = result["infrastructure"]

        common["infrastructure"] = select_fields(
            infrastructure,
            [
                "active_macro_cells",
                "candidate_small_cells",
                "baseline_total_prbs",
            ],
        )

    else:

        common = result

    compact["result"] = common

    return compact