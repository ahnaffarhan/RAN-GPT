import json
import time

from src.agent.evaluation import (
    PlanningRequirements,
    evaluate_agent_run,
)

from src.agent.efficient_registry import (
    EfficientToolRegistry,
)

from src.agent.compact_evidence import (
    compact_engineering_response,
)


TIMESTAMP = "2026-11-23 18:00:00"


def main():

    requirements = PlanningRequirements(
        timestamp=TIMESTAMP,
        max_deployments=3,
        strategy="greedy",
        min_traffic_satisfaction_percent=50.0,
        min_user_satisfaction_percent=10.0,
        require_improvement=True,
    )

    registry = EfficientToolRegistry(
        requirements=requirements,
    )

    start = time.perf_counter()

    print("=" * 65)
    print("RAN-GPT EFFICIENT EXECUTION TEST")
    print("=" * 65)

    # Stage 1: Congestion analysis.

    congestion_arguments = {
        "timestamp": TIMESTAMP,
        "allocation_policy": "max_throughput",
    }

    congestion = registry.execute(
        "analyze_congestion",
        congestion_arguments,
    )

    assert congestion["success"]

    assert not congestion["cache_hit"]

    print("Initial congestion analysis: PASS")

    # Stage 2: Optimization with omitted policy.

    optimization_arguments = {
        "timestamp": TIMESTAMP,
        "max_deployments": 3,
        "strategy": "greedy",
    }

    optimization = registry.execute(
        "optimize_deployment",
        optimization_arguments,
    )

    assert optimization["success"]

    assert (
        optimization["result"]["allocation_policy"]
        == "max_throughput"
    )

    print("Configuration inheritance: PASS")

    sites = optimization["result"][
        "recommendation"
    ]["selected_small_cells"]

    # Stage 3: Independent validation.

    validation_arguments = {
        "timestamp": TIMESTAMP,
        "small_cell_ids": sites,
        "max_deployments": 3,
        "min_traffic_satisfaction_percent": 50.0,
        "min_user_satisfaction_percent": 10.0,
        "require_improvement": True,
    }

    validation = registry.execute(
        "validate_recommendation",
        validation_arguments,
    )

    assert validation["success"]

    assert validation["result"]["approved"]

    print("Independent validation: PASS")

    assert registry.num_executions == 3

    # Repeat optimization with explicit settings.

    repeated = registry.execute(
        "optimize_deployment",
        {
            **optimization_arguments,
            "allocation_policy": "max_throughput",
            "forecasting_model": "xgboost",
            "propagation_model": "sionna",
        },
    )

    assert repeated["cache_hit"]

    assert repeated["duplicate_call"]

    assert registry.num_executions == 3

    print("Equivalent optimization detection: PASS")

    # Repeat validation with reordered sites.

    repeated = registry.execute(
        "validate_recommendation",
        {
            **validation_arguments,
            "small_cell_ids": list(reversed(sites)),
        },
    )

    assert repeated["cache_hit"]

    assert registry.num_executions == 3

    print("Reordered deployment detection: PASS")

    # Repeat congestion with equivalent timestamp.

    repeated = registry.execute(
        "analyze_congestion",
        {
            "timestamp": "2026-11-23T18:00:00",
            "allocation_policy": "max_throughput",
        },
    )

    assert repeated["cache_hit"]

    print("Timestamp normalization: PASS")

    # Cached results must not bypass constraints.

    conflict = registry.execute(
        "validate_recommendation",
        {
            **validation_arguments,
            "min_traffic_satisfaction_percent": 0.0,
        },
    )

    assert not conflict["success"]

    print("Constraint enforcement before caching: PASS")

    # Compare complete and compact evidence.

    print("\nEVIDENCE SIZE COMPARISON")

    full_total = 0

    compact_total = 0

    for response in [
        congestion,
        optimization,
        validation,
    ]:

        compact = compact_engineering_response(
            response
        )

        full_size = len(
            json.dumps(
                response,
                allow_nan=False,
            ).encode("utf-8")
        )

        compact_size = len(
            json.dumps(
                compact,
                allow_nan=False,
            ).encode("utf-8")
        )

        full_total += full_size

        compact_total += compact_size

        reduction = (
            1 - compact_size / full_size
        ) * 100

        print(
            f"{response['tool_name']}: "
            f"{full_size} -> {compact_size} bytes "
            f"({reduction:.2f}% reduction)"
        )

        assert compact_size < full_size

    # Verify the full engineering evidence
    # remains available to the evaluator.

    summary = registry.get_execution_summary()

    experiment = {
        "status": "completed",

        "execution_history":
            registry.get_execution_history(),

        "num_llm_calls": 0,

        "num_tool_calls":
            registry.num_executions,

        "llm_runtime_seconds": 0.0,

        "total_runtime_seconds":
            time.perf_counter() - start,

        "tool_runtime_seconds": summary[
            "total_tool_runtime_seconds"
        ],
    }

    evaluation = evaluate_agent_run(
        experiment,
        requirements,
    )

    assert evaluation["engineering_task_success"]

    print("\nFull engineering evidence preserved: PASS")

    print(
        f"Engineering checks: "
        f"{evaluation['passed_checks']}/"
        f"{evaluation['num_checks']}"
    )

    print("\nCACHE STATISTICS")

    statistics = registry.get_cache_statistics()

    print(
        json.dumps(
            statistics,
            indent=2,
        )
    )

    assert statistics["cache_hits"] == 3

    assert statistics["cached_results"] == 3

    assert registry.num_executions == 4

    reduction = (
        1 - compact_total / full_total
    ) * 100

    print("\nOVERALL EVIDENCE REDUCTION")

    print(f"Original evidence: {full_total} bytes")

    print(f"Compact evidence: {compact_total} bytes")

    print(f"Reduction: {reduction:.2f}%")

    # Verify session isolation.

    registry.reset_execution_history()

    assert registry.get_cache_statistics()[
        "cached_results"
    ] == 0

    assert registry.get_locked_configuration() == {}

    print("\nSession cache reset: PASS")

    print(
        "\nALL EFFICIENT EXECUTION TESTS PASSED"
    )


if __name__ == "__main__":
    main()