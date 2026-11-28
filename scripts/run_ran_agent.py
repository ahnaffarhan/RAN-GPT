import json

from pathlib import Path
from datetime import datetime

from src.agent.ran_agent import RANAgent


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

    agent = RANAgent(
        model="qwen3:8b",
        max_iterations=12,
        max_tool_calls=20,
        context_window=16384,
        max_output_tokens=2048,
        temperature=0.0,
        verbose=True,
    )

    result = agent.run(REQUEST)

    print("\n" + "=" * 65)
    print("FINAL AGENT RESPONSE")
    print("=" * 65)

    print(result.final_response)

    print("\n" + "=" * 65)
    print("AGENT PERFORMANCE")
    print("=" * 65)

    print(f"Status: {result.status}")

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
            else "FAILED"
        )

        print(
            f"{item['execution_id']:>2}. "
            f"{item['tool_name']:<30} "
            f"{status:<8} "
            f"{item['runtime_seconds']:.6f} s"
        )

    # Save the complete experiment.

    output_dir = Path(
        "results/agent_experiments"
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
        / f"agent_run_{run_id}.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result.to_dict(),
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    report_path = (
        output_dir
        / f"agent_report_{run_id}.md"
    )

    report_path.write_text(
        result.final_response,
        encoding="utf-8",
    )

    print("\nSAVED EXPERIMENT FILES")

    print(output_path)
    print(report_path)

    # Basic execution checks.

    assert result.final_response, (
        "Agent did not produce a final response."
    )

    assert result.num_tool_calls > 0, (
        "Agent did not use any engineering tools."
    )

    print("\nBASIC AGENT EXECUTION CHECKS PASSED")


if __name__ == "__main__":
    main()