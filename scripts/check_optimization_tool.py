import json
import math

from src.agent.optimization_tools import (
    OptimizationEngineeringTools,
)


def main():

    print("=" * 65)
    print("RAN-GPT OPTIMIZATION TOOL VALIDATION")
    print("=" * 65)

    tools = OptimizationEngineeringTools()

    timestamp = "2026-11-23 18:00:00"

    print("\nRunning greedy optimization...")

    greedy = tools.optimize_deployment(
        timestamp=timestamp,
        max_deployments=3,
        strategy="greedy",
    )

    print(
        json.dumps(
            greedy,
            indent=2,
            allow_nan=False,
        )
    )

    print("\nRunning exhaustive optimization...")

    exhaustive = tools.optimize_deployment(
        timestamp=timestamp,
        max_deployments=3,
        strategy="exhaustive",
    )

    print(
        json.dumps(
            exhaustive,
            indent=2,
            allow_nan=False,
        )
    )

    g_rec = greedy["recommendation"]
    e_rec = exhaustive["recommendation"]

    g_stats = greedy["search_statistics"]
    e_stats = exhaustive["search_statistics"]

    # Validate selected deployment.

    assert g_rec["selected_small_cells"] == [
        "S1", "S6", "S13"
    ]

    assert e_rec["selected_small_cells"] == [
        "S1", "S6", "S13"
    ]

    assert g_rec["budget_satisfied"]
    assert e_rec["budget_satisfied"]

    assert g_rec["independently_verified"]
    assert e_rec["independently_verified"]

    # Validate search space.

    assert (
        e_stats["total_possible_configurations"]
        == 576
    )

    assert (
        e_stats["evaluated_configurations"]
        == 576
    )

    assert (
        g_stats["evaluated_configurations"]
        == 43
    )

    assert g_stats["failed_evaluations"] == 0
    assert e_stats["failed_evaluations"] == 0

    # Validate optimality claims.

    assert not g_stats[
        "global_optimality_guaranteed"
    ]

    assert e_stats[
        "global_optimality_guaranteed"
    ]

    # Validate performance consistency.

    assert math.isclose(
        greedy["optimized"][
            "total_throughput_mbps"
        ],
        exhaustive["optimized"][
            "total_throughput_mbps"
        ],
        abs_tol=0.001,
    )

    assert math.isclose(
        greedy["optimized"][
            "total_throughput_mbps"
        ],
        612.29,
        abs_tol=0.1,
    )

    # Validate smaller infrastructure budget.

    budget_one = tools.optimize_deployment(
        timestamp=timestamp,
        max_deployments=1,
        strategy="greedy",
    )

    assert (
        budget_one["recommendation"][
            "num_selected_small_cells"
        ]
        <= 1
    )

    # Validate zero deployment budget.

    budget_zero = tools.optimize_deployment(
        timestamp=timestamp,
        max_deployments=0,
        strategy="exhaustive",
    )

    assert (
        budget_zero["recommendation"][
            "selected_small_cells"
        ]
        == []
    )

    assert math.isclose(
        budget_zero["improvements"][
            "throughput_gain_mbps"
        ],
        0.0,
        abs_tol=1e-8,
    )

    # Validate invalid requests.

    invalid_requests = [
        {"max_deployments": -1},
        {"max_deployments": 4},
        {"max_deployments": 1.5},
        {"strategy": "unknown"},
        {"small_cell_bias_db": 100.0},
        {"propagation_model": "unknown"},
    ]

    for kwargs in invalid_requests:

        try:
            tools.optimize_deployment(
                timestamp=timestamp,
                **kwargs,
            )
        except ValueError as error:
            print(
                f"\nCorrectly rejected: {error}"
            )
        else:
            raise AssertionError(
                "Invalid optimization request "
                "was accepted."
            )

    # Validate inherited engineering tools.

    assert tools.get_network_overview()[
        "population"
    ]["total_users"] == 500

    assert tools.forecast_traffic(
        timestamp
    )["num_zones"] == 5

    assert tools.analyze_congestion(
        timestamp
    )["network_summary"][
        "num_overloaded_cells"
    ] == 6

    assert tools.simulate_deployment(
        timestamp=timestamp,
        small_cell_ids=["S1"],
    )["proposed"]["total_cells"] == 8

    # Compare search strategies.

    greedy_runtime = g_stats[
        "search_runtime_seconds"
    ]

    exhaustive_runtime = e_stats[
        "search_runtime_seconds"
    ]

    speedup = (
        exhaustive_runtime / greedy_runtime
        if greedy_runtime > 0
        else None
    )

    print("\n" + "=" * 65)
    print("SEARCH STRATEGY COMPARISON")
    print("=" * 65)

    print(
        f"{'Metric':<30}"
        f"{'Greedy':>15}"
        f"{'Exhaustive':>15}"
    )

    print("-" * 60)

    print(
        f"{'Evaluated configurations':<30}"
        f"{g_stats['evaluated_configurations']:>15}"
        f"{e_stats['evaluated_configurations']:>15}"
    )

    print(
        f"{'Search runtime (s)':<30}"
        f"{greedy_runtime:>15.6f}"
        f"{exhaustive_runtime:>15.6f}"
    )

    print(
        f"{'Throughput (Mbps)':<30}"
        f"{greedy['optimized']['total_throughput_mbps']:>15.4f}"
        f"{exhaustive['optimized']['total_throughput_mbps']:>15.4f}"
    )

    print(
        f"{'Unmet demand (Mbps)':<30}"
        f"{greedy['optimized']['unmet_demand_mbps']:>15.4f}"
        f"{exhaustive['optimized']['unmet_demand_mbps']:>15.4f}"
    )

    if speedup is not None:
        print(
            f"\nGreedy search speedup: "
            f"{speedup:.2f}x"
        )

    print(
        f"Simulation reduction: "
        f"{g_stats['simulation_reduction_percent']:.4f}%"
    )

    serialized = json.dumps(
        greedy,
        allow_nan=False,
    )

    json.loads(serialized)

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print("Greedy optimization: PASS")
    print("Exhaustive optimization: PASS")
    print("Deployment budget enforcement: PASS")
    print("Search space validation: PASS")
    print("Optimality claims: PASS")
    print("Independent verification: PASS")
    print("Performance consistency: PASS")
    print("Single-cell budget: PASS")
    print("Zero deployment budget: PASS")
    print("Invalid request rejection: PASS")
    print("Inherited engineering tools: PASS")
    print("JSON serialization: PASS")

    print(
        f"\nJSON response size: "
        f"{len(serialized.encode('utf-8'))} bytes"
    )

    print("\nALL OPTIMIZATION TOOL TESTS PASSED")


if __name__ == "__main__":
    main()