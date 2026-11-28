import json

from types import SimpleNamespace
from unittest.mock import patch

from src.agent.evaluation import (
    PlanningRequirements,
)

from src.agent.efficient_agent import (
    EfficientVerifiedRANAgent,
)


TIMESTAMP = "2026-11-23 18:00:00"


def mock_tool_response(
    tool_name,
    arguments,
):

    function = SimpleNamespace(
        name=tool_name,
        arguments=arguments,
    )

    tool_call = SimpleNamespace(
        function=function,
    )

    message = SimpleNamespace(
        role="assistant",
        content="",
        tool_calls=[tool_call],
    )

    message.model_dump = lambda **kwargs: {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "function": {
                    "name": tool_name,
                    "arguments": arguments,
                }
            }
        ],
    }

    return SimpleNamespace(
        message=message,
        prompt_eval_count=100,
        eval_count=25,
    )


def main():

    print("=" * 65)
    print("RAN-GPT MOCK AGENT INTEGRATION TEST")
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

    agent = EfficientVerifiedRANAgent(
        requirements=requirements,
        max_iterations=6,
        verbose=True,
    )

    # Reproduce the original failure sequence.
    #
    # Congestion analysis selects max_throughput.
    # Optimization deliberately omits the policy.
    # Validation also omits the policy.

    responses = [

        mock_tool_response(
            "analyze_congestion",
            {
                "timestamp": TIMESTAMP,
                "forecasting_model": "xgboost",
                "propagation_model": "sionna",
                "allocation_policy": "max_throughput",
            },
        ),

        mock_tool_response(
            "optimize_deployment",
            {
                "timestamp": TIMESTAMP,
                "max_deployments": 3,
                "strategy": "greedy",
            },
        ),

        mock_tool_response(
            "validate_recommendation",
            {
                "timestamp": TIMESTAMP,
                "small_cell_ids": [
                    "S1",
                    "S6",
                    "S9",
                ],
                "max_deployments": 3,
                "min_traffic_satisfaction_percent": 50.0,
                "min_user_satisfaction_percent": 10.0,
                "require_improvement": True,
            },
        ),
    ]

    with patch.object(
        agent,
        "_chat",
        side_effect=responses,
    ) as mocked_chat:

        result = agent.run(
            "Analyze congestion, optimize deployment "
            "and independently validate the result."
        )

        assert mocked_chat.call_count == 3

    evaluation = result.engineering_evaluation

    assert result.status == "completed"

    assert result.early_termination

    assert evaluation[
        "engineering_task_success"
    ]

    assert evaluation[
        "selected_small_cells"
    ] == ["S1", "S6", "S9"]

    assert evaluation[
        "allocation_policy"
    ] == "max_throughput"

    assert result.num_tool_calls == 3

    assert result.num_llm_calls == 3

    assert (
        "Status: VERIFIED"
        in result.final_response
    )

    print("\n" + "=" * 65)
    print("SUCCESSFUL WORKFLOW TEST")
    print("=" * 65)

    print("Configuration inheritance: PASS")
    print("Engineering verification: PASS")
    print("Early termination: PASS")
    print("Deterministic reporting: PASS")
    print("No fourth LLM call: PASS")

    print(
        f"Engineering checks: "
        f"{evaluation['passed_checks']}/"
        f"{evaluation['num_checks']}"
    )

    print(
        f"Selected sites: "
        f"{evaluation['selected_small_cells']}"
    )

    print(
        f"Total runtime: "
        f"{result.total_runtime_seconds:.4f} s"
    )

    # Test repeated tool-call behavior.
    #
    # The mock model keeps requesting identical
    # congestion analysis instead of progressing.

    repeated_responses = [

        mock_tool_response(
            "analyze_congestion",
            {
                "timestamp": TIMESTAMP,
                "allocation_policy": "max_throughput",
            },
        )

        for _ in range(6)
    ]

    with patch.object(
        agent,
        "_chat",
        side_effect=repeated_responses,
    ) as mocked_chat:

        repeated_result = agent.run(
            "Analyze congestion and optimize deployment."
        )

        assert mocked_chat.call_count == 3

    assert (
        repeated_result.status
        == "repeated_tool_loop"
    )

    assert not repeated_result.early_termination

    assert not repeated_result.engineering_evaluation[
        "engineering_task_success"
    ]

    assert repeated_result.num_tool_calls == 1

    assert (
        "Status: NOT VERIFIED"
        in repeated_result.final_response
    )

    statistics = agent.get_efficiency_statistics()

    assert statistics["cache_hits"] == 2

    print("\n" + "=" * 65)
    print("REPEATED TOOL LOOP TEST")
    print("=" * 65)

    print("Duplicate detection: PASS")
    print("Repeated simulation avoidance: PASS")
    print("Loop termination: PASS")
    print("Unverified recommendation rejection: PASS")

    print(
        json.dumps(
            statistics,
            indent=2,
        )
    )

    print(
        "\nALL MOCK AGENT "
        "INTEGRATION TESTS PASSED"
    )


if __name__ == "__main__":
    main()