import json
import math
import time

from src.agent.deployment_tools import (
    DeploymentEngineeringTools,
)


def main():

    print("=" * 65)
    print("RAN-GPT DEPLOYMENT TOOL VALIDATION")
    print("=" * 65)

    tools = DeploymentEngineeringTools()

    timestamp = "2026-11-23 18:00:00"

    start = time.perf_counter()

    report = tools.simulate_deployment(
        timestamp=timestamp,
        small_cell_ids=["S1", "S6", "S13"],
    )

    runtime = time.perf_counter() - start

    print("\nDEPLOYMENT COMPARISON")

    print(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        )
    )

    baseline = report["baseline"]
    proposed = report["proposed"]
    improvements = report["improvements"]

    # Validate infrastructure.

    assert baseline["total_cells"] == 7

    assert proposed["total_cells"] == 10

    assert proposed["num_deployed_small_cells"] == 3

    assert proposed["total_available_prbs"] == 1060

    assert proposed["deployed_small_cells"] == [
        "S1", "S6", "S13"
    ]

    # Validate identical traffic.

    assert math.isclose(
        baseline["total_demand_mbps"],
        proposed["total_demand_mbps"],
        abs_tol=0.0001,
    )

    # Validate against previous optimization results.

    assert math.isclose(
        baseline["total_throughput_mbps"],
        474.9981,
        abs_tol=0.01,
    )

    assert math.isclose(
        proposed["total_throughput_mbps"],
        612.29,
        abs_tol=0.1,
    )

    assert improvements["throughput_gain_mbps"] > 0

    assert (
        improvements["unmet_demand_reduction_mbps"]
        > 0
    )

    assert baseline["converged"]

    assert proposed["converged"]

    # Validate demand conservation.

    for scenario in [baseline, proposed]:

        assert math.isclose(
            scenario["total_demand_mbps"],
            scenario["total_throughput_mbps"]
            + scenario["unmet_demand_mbps"],
            abs_tol=0.001,
        )

    # Validate empty deployment.

    empty = tools.simulate_deployment(
        timestamp=timestamp,
        small_cell_ids=[],
    )

    assert math.isclose(
        empty["improvements"]["throughput_gain_mbps"],
        0.0,
        abs_tol=1e-8,
    )

    assert (
        empty["improvements"][
            "throughput_gain_per_deployed_cell_mbps"
        ]
        is None
    )

    # Validate deterministic candidate ordering.

    reordered = tools.simulate_deployment(
        timestamp=timestamp,
        small_cell_ids=["S13", "S1", "S6"],
    )

    assert math.isclose(
        reordered["proposed"]["total_throughput_mbps"],
        proposed["total_throughput_mbps"],
        abs_tol=1e-8,
    )

    # Validate single-cell deployment.

    single = tools.simulate_deployment(
        timestamp=timestamp,
        small_cell_ids=["S1"],
    )

    assert single["proposed"]["total_cells"] == 8

    # Validate association bias.

    biased = tools.simulate_deployment(
        timestamp=timestamp,
        small_cell_ids=["S1", "S6", "S13"],
        small_cell_bias_db=6.0,
    )

    assert biased["small_cell_bias_db"] == 6.0

    assert biased["proposed"]["converged"]

    # Validate invalid deployment requests.

    invalid_deployments = [
        ["S99"],
        ["M1"],
        ["S1", "S1"],
    ]

    for invalid_sites in invalid_deployments:

        try:
            tools.simulate_deployment(
                timestamp=timestamp,
                small_cell_ids=invalid_sites,
            )
        except ValueError as error:
            print(f"\nCorrectly rejected: {error}")
        else:
            raise AssertionError(
                "Invalid deployment was accepted."
            )

    try:
        tools.simulate_deployment(
            timestamp=timestamp,
            small_cell_ids=["S1"],
            small_cell_bias_db=100.0,
        )
    except ValueError as error:
        print(f"\nCorrectly rejected: {error}")
    else:
        raise AssertionError(
            "Invalid bias was accepted."
        )

    # Validate inherited tools.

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

    print("\nSCENARIO COMPARISON")

    print(
        f"{'Scenario':<25}"
        f"{'Throughput':>15}"
        f"{'Unmet demand':>18}"
    )

    print("-" * 58)

    scenarios = [
        ("Baseline", baseline),
        ("S1", single["proposed"]),
        ("S1+S6+S13", proposed),
        ("S1+S6+S13, +6 dB", biased["proposed"]),
    ]

    for name, metrics in scenarios:

        print(
            f"{name:<25}"
            f"{metrics['total_throughput_mbps']:>15.2f}"
            f"{metrics['unmet_demand_mbps']:>18.2f}"
        )

    serialized = json.dumps(
        report,
        allow_nan=False,
    )

    json.loads(serialized)

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print("Infrastructure validation: PASS")
    print("Identical traffic comparison: PASS")
    print("Previous optimization consistency: PASS")
    print("Demand conservation: PASS")
    print("Empty deployment: PASS")
    print("Candidate ordering: PASS")
    print("Single-cell deployment: PASS")
    print("Association bias: PASS")
    print("Invalid deployment rejection: PASS")
    print("Inherited engineering tools: PASS")
    print("JSON serialization: PASS")

    print(
        f"\nDeployment comparison time: "
        f"{runtime:.6f} s"
    )

    print(
        f"JSON response size: "
        f"{len(serialized.encode('utf-8'))} bytes"
    )

    print("\nALL DEPLOYMENT TOOL TESTS PASSED")


if __name__ == "__main__":
    main()
    