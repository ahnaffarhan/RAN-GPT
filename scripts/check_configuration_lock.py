import json

from src.agent.evaluation import PlanningRequirements

from src.agent.constrained_registry import (
    ConstrainedToolRegistry,
)


TIMESTAMP = "2026-11-23 18:00:00"


def main():

    print("=" * 65)
    print("RAN-GPT STATEFUL CONFIGURATION TEST")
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

    # Reproduce iteration 1 of the failed agent run.

    congestion = registry.execute(
        tool_name="analyze_congestion",
        arguments={
            "timestamp": TIMESTAMP,
            "forecasting_model": "xgboost",
            "propagation_model": "sionna",
            "allocation_policy": "max_throughput",
        },
    )

    assert congestion["success"], congestion["error"]

    configuration = registry.get_locked_configuration()

    assert (
        configuration["allocation_policy"]
        == "max_throughput"
    )

    print("Initial configuration locking: PASS")

    print(
        json.dumps(
            configuration,
            indent=2,
        )
    )

    # Reproduce iteration 2.
    # Deliberately omit allocation policy.

    optimization = registry.execute(
        tool_name="optimize_deployment",
        arguments={
            "timestamp": TIMESTAMP,
            "max_deployments": 3,
            "strategy": "greedy",
            "forecasting_model": "xgboost",
            "propagation_model": "sionna",
        },
    )

    assert optimization["success"], optimization["error"]

    result = optimization["result"]

    assert (
        result["allocation_policy"]
        == "max_throughput"
    )

    print("Missing allocation policy inheritance: PASS")

    sites = result["recommendation"][
        "selected_small_cells"
    ]

    print(f"Selected sites: {sites}")

    assert sites == ["S1", "S6", "S9"]

    print("Expected deployment recovered: PASS")

    # Reproduce iteration 3.
    # Again omit the allocation policy.

    validation_arguments = {
        "timestamp": TIMESTAMP,
        "small_cell_ids": sites,
        "max_deployments": 3,
        "min_traffic_satisfaction_percent": 50.0,
        "min_user_satisfaction_percent": 10.0,
        "require_improvement": True,
    }

    validation = registry.execute(
        tool_name="validate_recommendation",
        arguments=validation_arguments,
    )

    assert validation["success"], validation["error"]

    assert validation["result"]["approved"]

    assert (
        validation["result"]["allocation_policy"]
        == "max_throughput"
    )

    print("Validation configuration inheritance: PASS")

    # Check numerical agreement.

    optimized = result["optimized"]

    verified = validation["result"]["proposed"]

    for field in [
        "total_throughput_mbps",
        "unmet_demand_mbps",
        "traffic_satisfaction_percent",
        "user_satisfaction_percent",
    ]:

        assert abs(
            optimized[field] - verified[field]
        ) < 0.001

    print("Optimization-validation agreement: PASS")

    # Reject an explicitly conflicting policy.

    conflict = registry.execute(
        tool_name="validate_recommendation",
        arguments={
            **validation_arguments,
            "allocation_policy": "proportional",
        },
    )

    assert not conflict["success"]

    assert (
        "configuration conflict"
        in conflict["error"]
    )

    print("Conflicting allocation policy rejection: PASS")

    # Reject an explicitly conflicting propagation model.

    conflict = registry.execute(
        tool_name="optimize_deployment",
        arguments={
            "timestamp": TIMESTAMP,
            "max_deployments": 3,
            "strategy": "greedy",
            "propagation_model": "analytical",
        },
    )

    assert not conflict["success"]

    print("Conflicting propagation model rejection: PASS")

    # Confirm that effective arguments are logged.

    history = registry.get_execution_history()

    optimization_record = next(
        record
        for record in history
        if record["tool_name"] == "optimize_deployment"
        and record["success"]
    )

    assert (
        optimization_record["arguments"][
            "allocation_policy"
        ]
        == "max_throughput"
    )

    print("Effective argument logging: PASS")

    # Confirm that a new session clears the lock.

    registry.reset_execution_history()

    assert registry.get_locked_configuration() == {}

    assert registry.num_executions == 0

    print("Session configuration reset: PASS")

    print("\n" + "=" * 65)
    print("RECOVERED ENGINEERING PERFORMANCE")
    print("=" * 65)

    print(
        f"Baseline throughput: "
        f"{result['baseline']['total_throughput_mbps']:.2f} Mbps"
    )

    print(
        f"Optimized throughput: "
        f"{optimized['total_throughput_mbps']:.2f} Mbps"
    )

    print(
        f"Traffic satisfaction: "
        f"{optimized['traffic_satisfaction_percent']:.2f}%"
    )

    print(
        f"User satisfaction: "
        f"{optimized['user_satisfaction_percent']:.2f}%"
    )

    print(
        f"Validator approval: "
        f"{validation['result']['approved']}"
    )

    print("\nALL CONFIGURATION LOCK TESTS PASSED")


if __name__ == "__main__":
    main()