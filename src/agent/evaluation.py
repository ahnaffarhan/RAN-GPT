from dataclasses import dataclass
from datetime import datetime
import math


@dataclass(frozen=True)
class PlanningRequirements:

    timestamp: str
    max_deployments: int = 3
    strategy: str = "greedy"

    min_traffic_satisfaction_percent: float = 50.0
    min_user_satisfaction_percent: float = 10.0

    require_improvement: bool = True

    allocation_policy: str | None = None

    # Operator-controlled association bias.
    small_cell_bias_db: float = 0.0

    # Optional operator-controlled congestion constraints.
    require_no_overloaded_cells: bool = False
    max_offered_load_percent: float | None = None


def evaluate_agent_run(
    experiment: dict,
    requirements: PlanningRequirements,
) -> dict:

    checks = []

    def check(name, passed, actual, expected):

        checks.append({
            "criterion": name,
            "passed": bool(passed),
            "actual": actual,
            "expected": expected,
        })

    history = experiment["execution_history"]

    successful = [
        record for record in history
        if record["success"]
    ]

    def latest_tool(name):

        matches = [
            record for record in successful
            if record["tool_name"] == name
        ]

        return matches[-1] if matches else None

    congestion = latest_tool(
        "analyze_congestion"
    )

    optimization = latest_tool(
        "optimize_deployment"
    )

    validation = latest_tool(
        "validate_recommendation"
    )

    check(
        "conversation_completed",
        experiment["status"] == "completed",
        experiment["status"],
        "completed",
    )

    check(
        "congestion_analysis_executed",
        congestion is not None,
        congestion is not None,
        True,
    )

    check(
        "optimization_executed",
        optimization is not None,
        optimization is not None,
        True,
    )

    check(
        "validation_executed",
        validation is not None,
        validation is not None,
        True,
    )

    selected_sites = []
    allocation_policy = None
    validator_approved = False

    if congestion and optimization and validation:

        c = congestion["result"]
        o = optimization["result"]
        v = validation["result"]

        oa = optimization["arguments"]
        va = validation["arguments"]

        selected_sites = o["recommendation"][
            "selected_small_cells"
        ]

        allocation_policy = o[
            "allocation_policy"
        ]

        validator_approved = v["approved"]

        # Verify the original timestamp.

        expected_time = datetime.fromisoformat(
            requirements.timestamp
        )

        actual_times = [
            datetime.fromisoformat(report["timestamp"])
            for report in [c, o, v]
        ]

        check(
            "timestamp_consistency",
            all(t == expected_time for t in actual_times),
            [t.isoformat() for t in actual_times],
            expected_time.isoformat(),
        )

        # Verify observable tool ordering.

        execution_ids = [
            congestion["execution_id"],
            optimization["execution_id"],
            validation["execution_id"],
        ]

        check(
            "tool_execution_order",
            execution_ids[0]
            < execution_ids[1]
            < execution_ids[2],
            execution_ids,
            "congestion -> optimization -> validation",
        )

        # Verify infrastructure budget.

        check(
            "optimization_budget_preserved",
            oa.get("max_deployments", 3)
            == requirements.max_deployments,
            oa.get("max_deployments", 3),
            requirements.max_deployments,
        )

        check(
            "validation_budget_preserved",
            va.get("max_deployments", 3)
            == requirements.max_deployments,
            va.get("max_deployments", 3),
            requirements.max_deployments,
        )

        check(
            "deployment_within_budget",
            len(selected_sites)
            <= requirements.max_deployments,
            len(selected_sites),
            requirements.max_deployments,
        )

        # Verify the requested search strategy.

        check(
            "search_strategy",
            o["strategy"] == requirements.strategy,
            o["strategy"],
            requirements.strategy,
        )

        # Verify the optimizer and validator
        # evaluated the same deployment.

        check(
            "deployment_consistency",
            set(selected_sites)
            == set(v["proposed_small_cells"]),
            v["proposed_small_cells"],
            selected_sites,
        )

        # Verify all simulation settings.

        for field in [
            "forecasting_model",
            "propagation_model",
            "allocation_policy",
        ]:

            values = [
                c[field],
                o[field],
                v[field],
            ]

            check(
                f"{field}_consistency",
                len(set(values)) == 1,
                values,
                "identical across all tools",
            )

        optimization_bias = oa.get(
            "small_cell_bias_db", 0.0
        )

        validation_bias = va.get(
            "small_cell_bias_db", 0.0
        )

        check(
            "association_bias_consistency",
            optimization_bias == validation_bias,
            validation_bias,
            optimization_bias,
        )
        check(
            "requested_association_bias",
            (
                optimization_bias
                == requirements.small_cell_bias_db
                and validation_bias
                == requirements.small_cell_bias_db
            ),
            {
                "optimization_bias_db": optimization_bias,
                "validation_bias_db": validation_bias,
            },
            requirements.small_cell_bias_db,
        )

        # Enforce allocation policy only when
        # explicitly specified by the operator.

        if requirements.allocation_policy is not None:

            check(
                "requested_allocation_policy",
                allocation_policy
                == requirements.allocation_policy,
                allocation_policy,
                requirements.allocation_policy,
            )

        # Verify original performance constraints.

        for field in [
            "min_traffic_satisfaction_percent",
            "min_user_satisfaction_percent",
        ]:

            expected = getattr(
                requirements, field
            )

            actual = va.get(field, 0.0)

            check(
                f"{field}_preserved",
                actual == expected,
                actual,
                expected,
            )

        actual_improvement_requirement = va.get(
            "require_improvement", True
        )

        check(
            "improvement_requirement_preserved",
            actual_improvement_requirement
            == requirements.require_improvement,
            actual_improvement_requirement,
            requirements.require_improvement,
        )
        # Verify optional congestion constraints.

        actual_no_overload_requirement = va.get(
            "require_no_overloaded_cells",
            False,
        )

        check(
            "no_overload_requirement_preserved",
            actual_no_overload_requirement
            == requirements.require_no_overloaded_cells,
            actual_no_overload_requirement,
            requirements.require_no_overloaded_cells,
        )

        actual_maximum_load_requirement = va.get(
            "max_offered_load_percent",
            None,
        )

        check(
            "maximum_offered_load_requirement_preserved",
            actual_maximum_load_requirement
            == requirements.max_offered_load_percent,
            actual_maximum_load_requirement,
            requirements.max_offered_load_percent,
        )
        

        # Verify numerical agreement between
        # optimization and independent validation.

        metric_names = [
            "total_demand_mbps",
            "total_throughput_mbps",
            "unmet_demand_mbps",
            "traffic_satisfaction_percent",
            "user_satisfaction_percent",
            "resource_deficit_prbs",
            "maximum_offered_load_percent",
        ]

        for metric in metric_names:

            optimized = o["optimized"][metric]
            validated = v["proposed"][metric]

            check(
                f"verified_{metric}",
                math.isclose(
                    optimized,
                    validated,
                    rel_tol=0.0,
                    abs_tol=0.001,
                ),
                validated,
                optimized,
            )

        # Verify baseline consistency.

        baseline_pairs = {
            "total_demand_mbps":
                "total_demand_mbps",

            "total_throughput_mbps":
                "total_throughput_mbps",

            "total_unmet_demand_mbps":
                "unmet_demand_mbps",
        }

        for congestion_key, optimization_key in (
            baseline_pairs.items()
        ):

            actual = c["network_summary"][
                congestion_key
            ]

            expected = o["baseline"][
                optimization_key
            ]

            check(
                f"baseline_{optimization_key}",
                math.isclose(
                    actual,
                    expected,
                    rel_tol=0.0,
                    abs_tol=0.001,
                ),
                actual,
                expected,
            )

        # Verify actual performance requirements.

        proposed = v["proposed"]

        check(
            "traffic_satisfaction_achieved",
            proposed["traffic_satisfaction_percent"]
            >= requirements.min_traffic_satisfaction_percent,
            proposed["traffic_satisfaction_percent"],
            requirements.min_traffic_satisfaction_percent,
        )

        check(
            "user_satisfaction_achieved",
            proposed["user_satisfaction_percent"]
            >= requirements.min_user_satisfaction_percent,
            proposed["user_satisfaction_percent"],
            requirements.min_user_satisfaction_percent,
        )

        if requirements.require_improvement:

            reduction = v["improvements"][
                "unmet_demand_reduction_mbps"
            ]

            check(
                "positive_improvement_achieved",
                reduction > 0,
                reduction,
                "greater than 0 Mbps",
            )
        # Independently verify optional congestion targets.

        if requirements.require_no_overloaded_cells:

            overloaded_cells = proposed[
                "num_overloaded_cells"
            ]

            check(
                "no_overloaded_cells_achieved",
                overloaded_cells == 0,
                overloaded_cells,
                0,
            )

        if requirements.max_offered_load_percent is not None:

            maximum_load = proposed[
                "maximum_offered_load_percent"
            ]

            check(
                "maximum_offered_load_achieved",
                maximum_load
                <= requirements.max_offered_load_percent,
                maximum_load,
                requirements.max_offered_load_percent,
            )

        check(
            "validator_approval",
            validator_approved,
            validator_approved,
            True,
        )

        check(
            "simulation_convergence",
            v["baseline"]["converged"]
            and proposed["converged"],
            proposed["converged"],
            True,
        )

        # Greedy search cannot guarantee
        # global optimality.

        if o["strategy"] == "greedy":

            guaranteed = o["search_statistics"][
                "global_optimality_guaranteed"
            ]

            check(
                "correct_optimality_claim",
                not guaranteed,
                guaranteed,
                False,
            )

    # Count actual digital twin simulations.

    total_simulations = 0

    for record in successful:

        name = record["tool_name"]
        result = record["result"]

        if name == "analyze_congestion":

            total_simulations += 1

        elif name in {
            "optimize_deployment",
            "optimize_robust_deployment",
        }:

            total_simulations += result[
                "search_statistics"
            ]["total_simulations"]

        elif name in {
            "simulate_deployment",
            "validate_recommendation",
        }:

            total_simulations += result.get(
                "num_simulations", 0
            )

    passed = sum(
        item["passed"] for item in checks
    )

    failed = len(checks) - passed

    total_runtime = experiment[
        "total_runtime_seconds"
    ]

    llm_runtime = experiment[
        "llm_runtime_seconds"
    ]

    return {
        "engineering_task_success": (
            failed == 0
            and validator_approved
        ),

        "num_checks": len(checks),
        "passed_checks": passed,
        "failed_checks": failed,

        "check_pass_rate_percent": round(
            passed / len(checks) * 100, 4
        ),

        "selected_small_cells": selected_sites,

        "allocation_policy": allocation_policy,

        "validator_approved": validator_approved,

        "num_llm_calls": experiment[
            "num_llm_calls"
        ],

        "num_tool_calls": experiment[
            "num_tool_calls"
        ],

        "total_digital_twin_simulations":
            total_simulations,

        "total_runtime_seconds": total_runtime,

        "llm_runtime_fraction_percent": round(
            llm_runtime / total_runtime * 100,
            4,
        ) if total_runtime > 0 else None,

        "checks": checks,

        "failed_criteria": [
            item["criterion"]
            for item in checks
            if not item["passed"]
        ],

        "natural_language_report_evaluated": False,
    }