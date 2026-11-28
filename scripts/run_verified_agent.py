import json

from pathlib import Path
from datetime import datetime

from src.agent.evaluation import (
    PlanningRequirements,
)

from src.agent.efficient_agent import (
    EfficientVerifiedRANAgent,
)


REQUEST = """
Investigate the predicted network congestion on
2026-11-23 at 18:00:00.

Recommend a deployment of at most three small cells
that minimizes unmet traffic demand.

Use greedy search for computational efficiency.

Independently validate the recommended deployment
against the following requirements:

- Maximum of three additional small cells.
- Minimum traffic satisfaction of 50 percent.
- Minimum user satisfaction of 10 percent.
- Positive improvement over the baseline.

Report the recommended sites, baseline and optimized
throughput, unmet demand, traffic satisfaction,
user satisfaction, remaining congestion, search
efficiency and final validation status.

Use the engineering tools to obtain all numerical
results.
"""


def main():

    requirements = PlanningRequirements(
        timestamp="2026-11-23 18:00:00",
        max_deployments=3,
        strategy="greedy",
        min_traffic_satisfaction_percent=50.0,
        min_user_satisfaction_percent=10.0,
        require_improvement=True,
        allocation_policy=None,
    )

    agent = EfficientVerifiedRANAgent(
        requirements=requirements,
        model="qwen3:8b",
        max_iterations=6,
        max_tool_calls=12,
        context_window=8192,
        max_output_tokens=512,
        temperature=0.0,
        verbose=True,
    )

    result = agent.run(REQUEST)
    efficiency_statistics = (
        agent.get_efficiency_statistics()
    )

    print("\n" + "=" * 65)
    print("AGENT EFFICIENCY STATISTICS")
    print("=" * 65)

    print(
        json.dumps(
            efficiency_statistics,
            indent=2,
        )
    )

    print("\nLOCKED ENGINEERING CONFIGURATION")

    print(
        json.dumps(
            agent.registry.get_locked_configuration(),
            indent=2,
        )
    )

    print("\n" + "=" * 65)
    print("VERIFIED ENGINEERING REPORT")
    print("=" * 65)

    print(result.final_response)

    print("\n" + "=" * 65)
    print("VERIFIED AGENT PERFORMANCE")
    print("=" * 65)

    evaluation = result.engineering_evaluation

    print(f"Status: {result.status}")

    print(
        f"Engineering task success: "
        f"{evaluation['engineering_task_success']}"
    )

    print(
        f"Engineering checks: "
        f"{evaluation.get('passed_checks', 0)}/"
        f"{evaluation.get('num_checks', 0)}"
    )

    print(
        f"Selected sites: "
        f"{evaluation.get('selected_small_cells')}"
    )

    print(
        f"Allocation policy: "
        f"{evaluation.get('allocation_policy')}"
    )

    print(
        f"Early termination: "
        f"{result.early_termination}"
    )

    print(
        f"LLM calls: "
        f"{result.num_llm_calls}"
    )

    print(
        f"Tool calls: "
        f"{result.num_tool_calls}"
    )

    print(
        f"LLM runtime: "
        f"{result.llm_runtime_seconds:.4f} s"
    )

    print(
        f"Engineering runtime: "
        f"{result.tool_runtime_seconds:.4f} s"
    )

    print(
        f"Reporting runtime: "
        f"{result.reporting_runtime_seconds:.6f} s"
    )

    print(
        f"Total runtime: "
        f"{result.total_runtime_seconds:.4f} s"
    )

    print(
        f"Prompt tokens: "
        f"{result.prompt_tokens}"
    )

    print(
        f"Generated tokens: "
        f"{result.generated_tokens}"
    )

    print("\nTOOL EXECUTION SUMMARY")

    print(
        json.dumps(
            result.execution_summary,
            indent=2,
        )
    )

    print("\nOBSERVABLE TOOL EXECUTION TRACE")

    for item in result.execution_history:

        status = (
            "SUCCESS"
            if item["success"]
            else "REJECTED"
        )

        print(
            f"{item['execution_id']:>2}. "
            f"{item['tool_name']:<30} "
            f"{status:<8} "
            f"{item['runtime_seconds']:.6f} s"
        )

    # Compare against the original agent run.

    original_path = Path(
        "results/agent_experiments/"
        "agent_run_20261128_035930.json"
    )

    if original_path.exists():

        with original_path.open() as file:

            original = json.load(file)

        old_runtime = original[
            "total_runtime_seconds"
        ]

        new_runtime = result.total_runtime_seconds

        reduction = (
            1 - new_runtime / old_runtime
        ) * 100

        print("\nORIGINAL VS VERIFIED AGENT")

        print(
            f"Original LLM calls: "
            f"{original['num_llm_calls']}"
        )

        print(
            f"Verified LLM calls: "
            f"{result.num_llm_calls}"
        )

        print(
            f"Original runtime: "
            f"{old_runtime:.4f} s"
        )

        print(
            f"Verified runtime: "
            f"{new_runtime:.4f} s"
        )

        print(
            f"Observed runtime reduction: "
            f"{reduction:.2f}%"
        )

    # Save the complete experiment.

    output_dir = Path(
        "results/verified_agent_experiments"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_path = (
        output_dir
        / f"verified_agent_run_{run_id}.json"
    )

    report_path = (
        output_dir
        / f"verified_agent_report_{run_id}.md"
    )

    output_path.write_text(
        json.dumps(
            {
                **result.to_dict(),
                "efficiency_statistics": efficiency_statistics,
                "locked_configuration":
                    agent.registry.get_locked_configuration(),
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    report_path.write_text(
        result.final_response,
        encoding="utf-8",
    )

    print("\nSAVED EXPERIMENT FILES")

    print(output_path)
    print(report_path)

    # Final integration checks.

    assert result.status == "completed"

    assert evaluation[
        "engineering_task_success"
    ]

    assert result.early_termination

    assert (
        "Status: VERIFIED"
        in result.final_response
    )

    assert result.num_tool_calls >= 3

    print("\nALL VERIFIED AGENT INTEGRATION CHECKS PASSED")


if __name__ == "__main__":
    main()