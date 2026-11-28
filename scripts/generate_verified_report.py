import argparse
import json
import time

from copy import deepcopy
from pathlib import Path

from src.agent.evaluation import PlanningRequirements

from src.agent.reporting import generate_verified_report


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "experiment",
        type=Path,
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

    start = time.perf_counter()

    report = generate_verified_report(
        experiment,
        requirements,
    )

    runtime = time.perf_counter() - start

    print(report)

    # Test 1: Valid engineering recommendation.

    assert "Status: VERIFIED" in report

    # Test 2: Correct deployment.

    assert "S1, S6, S9" in report

    # Test 3: Explicit allocation policy.

    assert (
        "Resource allocation policy: max_throughput"
        in report
    )

    # Test 4: Numerical grounding.

    assert "803.17" in report
    assert "881.66" in report
    assert "283.16" in report

    # Test 5: Fairness warning.

    assert "Lower-tail performance warning" in report

    # Test 6: Correct simulation count.

    assert "Total workflow simulations: 48" in report

    # Test 7: Correct optimality statement.

    assert (
        "does not guarantee global optimality"
        in report
    )

    # Test 8: Correct interference description.

    assert (
        "load-dependent inter-cell interference"
        in report
    )

    # Test 9: Human authorization boundary.

    assert "Human authorization is required" in report

    # Test 10: No unsupported congestion classification.

    assert "Critical Cells:" not in report

    # Test 11: Reject relaxed operator constraints.

    modified = deepcopy(experiment)

    for record in modified["execution_history"]:

        if record["tool_name"] == (
            "validate_recommendation"
        ):

            record["arguments"][
                "min_traffic_satisfaction_percent"
            ] = 0.0

    rejected_report = generate_verified_report(
        modified,
        requirements,
    )

    assert "Status: NOT VERIFIED" in rejected_report

    assert (
        "No approved infrastructure recommendation"
        in rejected_report
    )

    # Test 12: Reject missing validation.

    modified = deepcopy(experiment)

    modified["execution_history"] = [
        record
        for record in modified["execution_history"]
        if record["tool_name"]
        != "validate_recommendation"
    ]

    rejected_report = generate_verified_report(
        modified,
        requirements,
    )

    assert "Status: NOT VERIFIED" in rejected_report

    # Test 13: Deterministic output.

    repeated_report = generate_verified_report(
        experiment,
        requirements,
    )

    assert report == repeated_report

    # Save the verified report separately from
    # the original LLM-generated report.

    output_path = args.experiment.with_name(
        args.experiment.stem + "_verified_report.md"
    )

    output_path.write_text(
        report,
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print("Verified recommendation: PASS")
    print("Correct deployment: PASS")
    print("Allocation policy disclosure: PASS")
    print("Numerical grounding: PASS")
    print("Fairness warning: PASS")
    print("Simulation count: PASS")
    print("Optimality statement: PASS")
    print("Interference description: PASS")
    print("Human authorization boundary: PASS")
    print("Unsupported classification avoidance: PASS")
    print("Relaxed constraint rejection: PASS")
    print("Missing validation rejection: PASS")
    print("Deterministic output: PASS")

    print(f"\nReport generation runtime: {runtime:.6f} s")

    print(f"Report size: {len(report.encode('utf-8'))} bytes")

    print(f"\nVerified report saved to:\n{output_path}")

    print("\nALL VERIFIED REPORT TESTS PASSED")


if __name__ == "__main__":
    main()
    