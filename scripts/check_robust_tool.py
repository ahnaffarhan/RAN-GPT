import json
import math

from src.agent.robust_tools import (
    RobustEngineeringTools,
)


TIMESTAMPS = [
    "2026-11-23 03:00:00",
    "2026-11-23 08:00:00",
    "2026-11-23 12:00:00",
    "2026-11-23 18:00:00",
    "2026-11-23 21:00:00",
    "2026-11-21 12:00:00",
]


def main():

    print("=" * 65)
    print("RAN-GPT ROBUST OPTIMIZATION TOOL VALIDATION")
    print("=" * 65)

    tools = RobustEngineeringTools()

    print("\nRunning robust optimization...")
    print("Traffic scenarios: 6")
    print("Deployment budget: 3")
    print("Risk weight: 0.5")

    report = tools.optimize_robust_deployment(
        timestamps=TIMESTAMPS,
        max_deployments=3,
        risk_weight=0.5,
    )

    recommendation = report["recommendation"]
    statistics = report["search_statistics"]
    baseline = report["baseline"]
    optimized = report["optimized"]
    improvements = report["improvements"]

    print("\nRECOMMENDATION")

    print(
        json.dumps(
            recommendation,
            indent=2,
            allow_nan=False,
        )
    )

    print("\nSEARCH STATISTICS")

    print(
        json.dumps(
            statistics,
            indent=2,
            allow_nan=False,
        )
    )

    print("\nBASELINE PERFORMANCE")

    print(
        json.dumps(
            baseline,
            indent=2,
            allow_nan=False,
        )
    )

    print("\nOPTIMIZED PERFORMANCE")

    print(
        json.dumps(
            optimized,
            indent=2,
            allow_nan=False,
        )
    )

    print("\nIMPROVEMENTS")

    print(
        json.dumps(
            improvements,
            indent=2,
            allow_nan=False,
        )
    )

    # Validate selected deployment.

    assert recommendation[
        "selected_small_cells"
    ] == ["S1", "S6", "S13"]

    assert recommendation["budget_satisfied"]

    assert recommendation["candidate_sites_valid"]

    assert recommendation["independently_verified"]

    # Validate search space.

    assert statistics[
        "num_traffic_scenarios"
    ] == 6

    assert statistics[
        "total_possible_configurations"
    ] == 576

    assert statistics[
        "evaluated_configurations"
    ] == 576

    assert statistics[
        "search_simulations"
    ] == 3456

    assert statistics[
        "verification_simulations"
    ] == 6

    assert statistics[
        "total_simulations"
    ] == 3462

    assert statistics[
        "failed_configurations"
    ] == 0

    assert statistics[
        "global_optimality_guaranteed"
    ]

    # Validate robust objective.

    expected_objective = (
        0.5 * optimized["mean_unmet_demand_mbps"]
        + 0.5 * optimized["worst_unmet_demand_mbps"]
    )

    assert math.isclose(
        optimized["robust_objective"],
        expected_objective,
        abs_tol=0.001,
    )

    assert (
        optimized["robust_objective"]
        <= baseline["robust_objective"]
    )

    assert improvements[
        "robust_objective_reduction"
    ] > 0

    # Validate scenario-level performance.

    scenarios = report["scenario_performance"]

    assert len(scenarios) == 6

    print("\nSCENARIO PERFORMANCE")

    print(
        f"{'Timestamp':<22}"
        f"{'Demand':>12}"
        f"{'Base unmet':>14}"
        f"{'Opt unmet':>14}"
    )

    print("-" * 62)

    for scenario in scenarios:

        assert scenario["converged"]

        assert math.isclose(
            scenario["predicted_demand_mbps"],
            scenario["optimized_throughput_mbps"]
            + scenario["optimized_unmet_demand_mbps"],
            abs_tol=0.001,
        )

        print(
            f"{scenario['timestamp']:<22}"
            f"{scenario['predicted_demand_mbps']:>12.2f}"
            f"{scenario['baseline_unmet_demand_mbps']:>14.2f}"
            f"{scenario['optimized_unmet_demand_mbps']:>14.2f}"
        )

    # Validate risk sensitivity.

    sensitivity = report["risk_sensitivity"]

    assert len(sensitivity) == 5

    assert [
        item["risk_weight"]
        for item in sensitivity
    ] == [
        0.0, 0.25, 0.5, 0.75, 1.0
    ]

    print("\nRISK SENSITIVITY")

    for item in sensitivity:

        print(
            f"Risk={item['risk_weight']:.2f} | "
            f"Sites={item['selected_small_cells']} | "
            f"Objective={item['robust_objective']:.4f}"
        )

    balanced = next(
        item
        for item in sensitivity
        if item["risk_weight"] == 0.5
    )

    assert balanced[
        "selected_small_cells"
    ] == recommendation[
        "selected_small_cells"
    ]

    # Validate zero deployment budget.

    zero = tools.optimize_robust_deployment(
        timestamps=TIMESTAMPS[:2],
        max_deployments=0,
    )

    assert zero["recommendation"][
        "selected_small_cells"
    ] == []

    assert math.isclose(
        zero["improvements"][
            "robust_objective_reduction"
        ],
        0.0,
        abs_tol=1e-8,
    )

    # Validate invalid requests.

    invalid_requests = [
        {"risk_weight": -0.1},
        {"risk_weight": 1.1},
        {"max_deployments": 4},
        {"max_deployments": -1},
        {"timestamps": [TIMESTAMPS[0]]},
        {
            "timestamps": [
                TIMESTAMPS[0],
                TIMESTAMPS[0],
            ]
        },
        {"forecasting_model": "unknown"},
    ]

    for invalid in invalid_requests:

        arguments = {
            "timestamps": TIMESTAMPS,
            "max_deployments": 3,
            "risk_weight": 0.5,
        }

        arguments.update(invalid)

        try:
            tools.optimize_robust_deployment(
                **arguments
            )
        except ValueError as error:
            print(
                f"\nCorrectly rejected: {error}"
            )
        else:
            raise AssertionError(
                "Invalid request was accepted."
            )

    # Verify inherited tools.

    assert tools.get_network_overview()[
        "population"
    ]["total_users"] == 500

    single_snapshot = tools.optimize_deployment(
        timestamp=TIMESTAMPS[3],
        max_deployments=3,
        strategy="greedy",
    )

    assert single_snapshot["recommendation"][
        "budget_satisfied"
    ]

    # Validate JSON serialization.

    serialized = json.dumps(
        report,
        allow_nan=False,
    )

    json.loads(serialized)

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print("Robust optimization: PASS")
    print("Deployment budget enforcement: PASS")
    print("Search space validation: PASS")
    print("Simulation count validation: PASS")
    print("Robust objective validation: PASS")
    print("Independent verification: PASS")
    print("Scenario demand conservation: PASS")
    print("Risk sensitivity: PASS")
    print("Zero deployment budget: PASS")
    print("Invalid request rejection: PASS")
    print("Inherited engineering tools: PASS")
    print("JSON serialization: PASS")

    print(
        f"\nSearch runtime: "
        f"{statistics['search_runtime_seconds']:.4f} s"
    )

    print(
        f"Total runtime: "
        f"{report['total_runtime_seconds']:.4f} s"
    )

    print(
        f"JSON response size: "
        f"{len(serialized.encode('utf-8'))} bytes"
    )

    print("\nALL ROBUST TOOL TESTS PASSED")


if __name__ == "__main__":
    main()