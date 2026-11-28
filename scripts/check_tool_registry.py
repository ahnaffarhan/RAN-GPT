import json

from src.agent.tool_registry import ToolRegistry


TIMESTAMP = "2026-11-23 18:00:00"


def main():

    print("=" * 65)
    print("RAN-GPT TOOL REGISTRY VALIDATION")
    print("=" * 65)

    registry = ToolRegistry(
        max_tool_calls=20,
    )

    # Test 1: Registered tool allowlist.

    expected_tools = {
        "get_network_overview",
        "forecast_traffic",
        "analyze_congestion",
        "simulate_deployment",
        "optimize_deployment",
        "optimize_robust_deployment",
        "validate_recommendation",
    }

    assert registry.num_tools == 7

    assert set(registry.tool_names) == expected_tools

    print("\nREGISTERED ENGINEERING TOOLS")

    for index, name in enumerate(
        registry.tool_names,
        start=1,
    ):

        print(f"{index}. {name}")

    # Test 2: Callable tool exposure.

    callable_tools = (
        registry.get_callable_tools()
    )

    assert len(callable_tools) == 7

    assert all(
        callable(function)
        for function in callable_tools
    )

    # Test 3: Tool descriptions.

    descriptions = registry.describe_tools()

    assert len(descriptions) == 7

    assert all(
        item["description"]
        for item in descriptions
    )

    # Test 4: Execute network overview.

    overview = registry.execute(
        tool_name="get_network_overview",
        arguments={},
    )

    assert overview["success"]

    assert overview["result"][
        "population"
    ]["total_users"] == 500

    # Test 5: Execute forecasting tool.

    forecast = registry.execute(
        tool_name="forecast_traffic",
        arguments={
            "timestamp": TIMESTAMP,
        },
    )

    assert forecast["success"]

    assert forecast["result"]["num_zones"] == 5

    # Test 6: Execute congestion analysis.

    congestion = registry.execute(
        tool_name="analyze_congestion",
        arguments={
            "timestamp": TIMESTAMP,
        },
    )

    assert congestion["success"]

    assert congestion["result"][
        "network_summary"
    ]["num_overloaded_cells"] == 6

    # Test 7: Execute deployment simulation.

    deployment = registry.execute(
        tool_name="simulate_deployment",
        arguments={
            "timestamp": TIMESTAMP,
            "small_cell_ids": [
                "S1", "S6", "S13"
            ],
        },
    )

    assert deployment["success"]

    assert deployment["result"][
        "proposed"
    ]["total_cells"] == 10

    # Test 8: Execute optimization.

    optimization = registry.execute(
        tool_name="optimize_deployment",
        arguments={
            "timestamp": TIMESTAMP,
            "max_deployments": 3,
            "strategy": "greedy",
        },
    )

    assert optimization["success"]

    selected_sites = optimization[
        "result"
    ]["recommendation"][
        "selected_small_cells"
    ]

    assert selected_sites == [
        "S1", "S6", "S13"
    ]

    # Test 9: Execute robust optimization.
    # Use a small budget for a fast smoke test.

    robust = registry.execute(
        tool_name="optimize_robust_deployment",
        arguments={
            "timestamps": [
                "2026-11-23 08:00:00",
                TIMESTAMP,
            ],
            "max_deployments": 1,
            "risk_weight": 0.5,
        },
    )

    assert robust["success"]

    assert robust["result"][
        "recommendation"
    ]["budget_satisfied"]

    # Test 10: Execute recommendation validation.

    validation = registry.execute(
        tool_name="validate_recommendation",
        arguments={
            "timestamp": TIMESTAMP,
            "small_cell_ids": selected_sites,
            "max_deployments": 3,
            "min_traffic_satisfaction_percent": 50.0,
        },
    )

    assert validation["success"]

    assert validation["result"]["approved"]

    # Test 11: Reject unregistered tools.

    unknown = registry.execute(
        tool_name="execute_shell_command",
        arguments={
            "command": "ls",
        },
    )

    assert not unknown["success"]

    # Test 12: Reject private methods.

    private = registry.execute(
        tool_name="_build_forecast_traffic",
        arguments={
            "timestamp": TIMESTAMP,
        },
    )

    assert not private["success"]

    # Test 13: Reject missing required arguments.

    missing = registry.execute(
        tool_name="forecast_traffic",
        arguments={},
    )

    assert not missing["success"]

    # Test 14: Reject unexpected arguments.

    unexpected = registry.execute(
        tool_name="get_network_overview",
        arguments={
            "unexpected_parameter": 123,
        },
    )

    assert not unexpected["success"]

    # Test 15: Reject incorrect argument types.

    invalid_type = registry.execute(
        tool_name="optimize_deployment",
        arguments={
            "timestamp": TIMESTAMP,
            "max_deployments": "3",
        },
    )

    assert not invalid_type["success"]

    # Test 16: Reject invalid engineering constraints.

    invalid_budget = registry.execute(
        tool_name="optimize_deployment",
        arguments={
            "timestamp": TIMESTAMP,
            "max_deployments": 4,
        },
    )

    assert not invalid_budget["success"]

    # Test 17: Validate execution history.

    history = registry.get_execution_history()

    summary = registry.get_execution_summary()

    assert len(history) == 13

    assert summary["successful_executions"] == 7

    assert summary["failed_executions"] == 6

    assert summary["remaining_tool_calls"] == 7

    assert [
        item["execution_id"]
        for item in history
    ] == list(range(1, 14))

    print("\nEXECUTION TRACE")

    for item in registry.get_execution_history(
        include_results=False,
    ):

        status = (
            "PASS" if item["success"] else "ERROR"
        )

        print(
            f"{item['execution_id']:>2}. "
            f"{item['tool_name']:<30} "
            f"{status:<6} "
            f"{item['runtime_seconds']:.6f} s"
        )

        if item["error"]:

            print(
                f"    Error: {item['error']}"
            )

    print("\nEXECUTION SUMMARY")

    print(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        )
    )

    # Test 18: Validate execution budget.

    limited_registry = ToolRegistry(
        engineering_tools=registry.engineering_tools,
        max_tool_calls=2,
    )

    for _ in range(2):

        response = limited_registry.execute(
            tool_name="get_network_overview",
            arguments={},
        )

        assert response["success"]

    exhausted = limited_registry.execute(
        tool_name="get_network_overview",
        arguments={},
    )

    assert not exhausted["success"]

    assert exhausted["remaining_tool_calls"] == 0

    assert limited_registry.num_executions == 2

    # Test 19: Validate session reset.

    limited_registry.reset_execution_history()

    assert limited_registry.num_executions == 0

    assert limited_registry.remaining_tool_calls == 2

    # Test 20: JSON serialization.

    json.dumps(
        registry.get_execution_history(),
        allow_nan=False,
    )

    json.dumps(
        registry.get_execution_summary(),
        allow_nan=False,
    )

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print("Tool allowlist: PASS")
    print("Callable tool exposure: PASS")
    print("Tool descriptions: PASS")
    print("All seven engineering tools: PASS")
    print("Unknown tool rejection: PASS")
    print("Private method rejection: PASS")
    print("Missing argument rejection: PASS")
    print("Unexpected argument rejection: PASS")
    print("Strict argument validation: PASS")
    print("Engineering constraint validation: PASS")
    print("Execution history: PASS")
    print("Execution statistics: PASS")
    print("Tool execution budget: PASS")
    print("Session reset: PASS")
    print("JSON serialization: PASS")

    print("\nALL TOOL REGISTRY TESTS PASSED")


if __name__ == "__main__":
    main()