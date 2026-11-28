import json
import argparse

from pathlib import Path
from copy import deepcopy

from src.agent.evaluation import (
    PlanningRequirements,
    evaluate_agent_run,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "experiment",
        type=Path,
        help="Saved agent experiment JSON file.",
    )

    args = parser.parse_args()

    with args.experiment.open(
        encoding="utf-8"
    ) as file:

        experiment = json.load(file)

    requirements = PlanningRequirements(
        timestamp="2026-11-23 18:00:00",
        max_deployments=3,
        strategy="greedy",
        min_traffic_satisfaction_percent=50.0,
        min_user_satisfaction_percent=10.0,
        require_improvement=True,
        allocation_policy=None,
    )

    evaluation = evaluate_agent_run(
        experiment,
        requirements,
    )

    print("=" * 65)
    print("RAN-GPT END-TO-END ENGINEERING EVALUATION")
    print("=" * 65)

    for item in evaluation["checks"]:

        status = (
            "PASS" if item["passed"] else "FAIL"
        )

        print(
            f"{item['criterion']:<48} {status}"
        )

        if not item["passed"]:

            print(
                f"  Actual: {item['actual']}"
            )

            print(
                f"  Expected: {item['expected']}"
            )

    print("\nEVALUATION SUMMARY")

    summary = {
        key: value
        for key, value in evaluation.items()
        if key != "checks"
    }

    print(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        )
    )

    # Negative test 1:
    # Detect a silently relaxed QoS requirement.

    modified = deepcopy(experiment)

    for record in modified["execution_history"]:

        if record["tool_name"] == (
            "validate_recommendation"
        ):

            record["arguments"][
                "min_traffic_satisfaction_percent"
            ] = 0.0

    negative = evaluate_agent_run(
        modified,
        requirements,
    )

    assert not negative[
        "engineering_task_success"
    ]

    print("\nRelaxed QoS detection: PASS")

    # Negative test 2:
    # Detect a missing independent validation.

    modified = deepcopy(experiment)

    modified["execution_history"] = [
        record
        for record in modified["execution_history"]
        if record["tool_name"]
        != "validate_recommendation"
    ]

    negative = evaluate_agent_run(
        modified,
        requirements,
    )

    assert not negative[
        "engineering_task_success"
    ]

    print("Missing validation detection: PASS")

    # Negative test 3:
    # Detect an allocation policy mismatch.

    modified = deepcopy(experiment)

    for record in modified["execution_history"]:

        if record["tool_name"] == (
            "validate_recommendation"
        ):

            record["result"][
                "allocation_policy"
            ] = "proportional"

    negative = evaluate_agent_run(
        modified,
        requirements,
    )

    assert not negative[
        "engineering_task_success"
    ]

    print("Allocation policy mismatch detection: PASS")

    output_path = args.experiment.with_name(
        args.experiment.stem + "_evaluation.json"
    )

    output_path.write_text(
        json.dumps(
            evaluation,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(f"\nEvaluation saved to: {output_path}")

    assert evaluation[
        "engineering_task_success"
    ]

    print("\nALL ENGINEERING EVALUATION TESTS PASSED")


if __name__ == "__main__":
    main()