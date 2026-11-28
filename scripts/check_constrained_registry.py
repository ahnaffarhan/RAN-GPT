import json

from src.agent.evaluation import PlanningRequirements

from src.agent.constrained_registry import (
    ConstrainedToolRegistry,
)


TIMESTAMP = "2026-11-23 18:00:00"


def main():

    print("=" * 65)
    print("RAN-GPT RUNTIME CONSTRAINT ENFORCEMENT")
    print("=" * 65)

    requirements = PlanningRequirements(
        timestamp=TIMESTAMP,
        max_deployments=3,
        strategy="greedy",
        min_traffic_satisfaction_percent=50.0,
        min_user_satisfaction_percent=10.0,
        require_improvement=True,
        allocation_policy=None,
    )

    registry = ConstrainedToolRegistry(
        requirements=requirements,
        max_tool_calls=20,
    )

    # Test 1: Valid congestion analysis.

    congestion = registry.execute(
        tool_name="analyze_congestion",
        arguments={
            "timestamp": TIMESTAMP,
            "allocation_policy": "max_throughput",
        },
    )

    assert congestion["success"], congestion["error"]

    print("Valid congestion analysis: PASS")

    # Test 2: Valid autonomous optimization.

    optimization = registry.execute(
        tool_name="optimize_deployment",
        arguments={
            "timestamp": TIMESTAMP,
            "max_deployments": 3,
            "strategy": "greedy",
            "allocation_policy": "max_throughput",
        },
    )

    assert optimization["success"], optimization["error"]

    sites = optimization["result"][
        "recommendation"
    ]["selected_small_cells"]

    print("Valid autonomous optimization: PASS")

    print(f"Selected sites: {sites}")

    # Test 3: Valid recommendation validation.

    valid_arguments = {
        "timestamp": TIMESTAMP,
        "small_cell_ids": sites,
        "max_deployments": 3,
        "allocation_policy": "max_throughput",
        "min_traffic_satisfaction_percent": 50.0,
        "min_user_satisfaction_percent": 10.0,
        "require_improvement": True,
    }

    validation = registry.execute(
        tool_name="validate_recommendation",
        arguments=valid_arguments,
    )

    assert validation["success"], validation["error"]

    assert validation["result"]["approved"]

    print("Valid recommendation validation: PASS")

    def expect_rejection(
        label,
        tool_name,
        arguments,
        expected_error,
    ):

        response = registry.execute(
            tool_name=tool_name,
            arguments=arguments,
        )

        assert not response["success"], label

        assert expected_error in response["error"], (
            response["error"]
        )

        print(f"{label}: PASS")

        print(f"  Rejected: {response['error']}")

    # Test 4: Changed timestamp.

    expect_rejection(
        "Timestamp constraint",
        "forecast_traffic",
        {
            "timestamp": "2026-11-23 12:00:00",
        },
        "timestamp",
    )

    # Test 5: Changed optimization budget.

    expect_rejection(
        "Optimization budget constraint",
        "optimize_deployment",
        {
            "timestamp": TIMESTAMP,
            "max_deployments": 2,
        },
        "max_deployments",
    )

    # Test 6: Oversized deployment.

    expect_rejection(
        "Deployment size constraint",
        "simulate_deployment",
        {
            "timestamp": TIMESTAMP,
            "small_cell_ids": [
                "S1", "S2", "S3", "S4"
            ],
        },
        "deployment budget",
    )

    # Test 7: Changed search strategy.

    expect_rejection(
        "Search strategy constraint",
        "optimize_deployment",
        {
            "timestamp": TIMESTAMP,
            "max_deployments": 3,
            "strategy": "exhaustive",
        },
        "strategy",
    )

    # Test 8: Relaxed traffic satisfaction.

    expect_rejection(
        "Traffic satisfaction constraint",
        "validate_recommendation",
        {
            **valid_arguments,
            "min_traffic_satisfaction_percent": 30.0,
        },
        "min_traffic_satisfaction_percent",
    )

    # Test 9: Relaxed user satisfaction.

    expect_rejection(
        "User satisfaction constraint",
        "validate_recommendation",
        {
            **valid_arguments,
            "min_user_satisfaction_percent": 0.0,
        },
        "min_user_satisfaction_percent",
    )

    # Test 10: Disabled improvement requirement.

    expect_rejection(
        "Improvement constraint",
        "validate_recommendation",
        {
            **valid_arguments,
            "require_improvement": False,
        },
        "require_improvement",
    )

    # Test 11: Changed validation budget.

    expect_rejection(
        "Validation budget constraint",
        "validate_recommendation",
        {
            **valid_arguments,
            "max_deployments": 4,
        },
        "max_deployments",
    )

    # Test 12: Duplicate candidate IDs.

    expect_rejection(
        "Duplicate deployment rejection",
        "simulate_deployment",
        {
            "timestamp": TIMESTAMP,
            "small_cell_ids": ["S1", "S1"],
        },
        "Duplicate",
    )

    # Test 13: Unauthorized multi-scenario task.

    expect_rejection(
        "Task scope constraint",
        "optimize_robust_deployment",
        {
            "timestamps": [
                TIMESTAMP,
                "2026-11-23 12:00:00",
            ],
            "max_deployments": 3,
        },
        "outside",
    )

    # Test 14: Explicit allocation policy.

    fixed_policy_requirements = PlanningRequirements(
        timestamp=TIMESTAMP,
        allocation_policy="proportional",
    )

    fixed_registry = ConstrainedToolRegistry(
        requirements=fixed_policy_requirements,
        engineering_tools=registry.engineering_tools,
    )

    response = fixed_registry.execute(
        tool_name="analyze_congestion",
        arguments={
            "timestamp": TIMESTAMP,
            "allocation_policy": "max_throughput",
        },
    )

    assert not response["success"]

    assert "allocation_policy" in response["error"]

    print("Explicit allocation policy constraint: PASS")

    # Test 15: Inherited execution statistics.

    summary = registry.get_execution_summary()

    assert summary["successful_executions"] == 3

    assert summary["failed_executions"] == 10

    assert summary["total_executions"] == 13

    print("Inherited execution statistics: PASS")

    # Test 16: JSON serialization.

    json.dumps(
        registry.get_execution_history(),
        allow_nan=False,
    )

    print("JSON serialization: PASS")

    print("\n" + "=" * 65)
    print("EXECUTION SUMMARY")
    print("=" * 65)

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print(
        "\nALL RUNTIME CONSTRAINT "
        "ENFORCEMENT TESTS PASSED"
    )


if __name__ == "__main__":
    main()