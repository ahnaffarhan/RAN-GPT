import json

from src.agent.validation_tools import (
    ValidatedEngineeringTools,
)


TIMESTAMP = "2026-11-23 18:00:00"

SELECTED_SITES = ["S1", "S6", "S13"]


def main():

    print("=" * 65)
    print("RAN-GPT RECOMMENDATION VALIDATION")
    print("=" * 65)

    tools = ValidatedEngineeringTools()

    # Test 1: Valid and achievable recommendation.

    approved = tools.validate_recommendation(
        timestamp=TIMESTAMP,
        small_cell_ids=SELECTED_SITES,
        max_deployments=3,
        min_traffic_satisfaction_percent=50.0,
        min_user_satisfaction_percent=10.0,
    )

    print("\nAPPROVED RECOMMENDATION")

    print(
        json.dumps(
            approved,
            indent=2,
            allow_nan=False,
        )
    )

    assert approved["approved"]

    assert approved["structurally_valid"]

    assert approved["operationally_feasible"]

    assert approved["validation_status"] == "approved"

    assert approved["num_simulations"] == 2

    assert not approved["failed_constraints"]

    # Test 2: Infrastructure budget violation.

    budget_violation = tools.validate_recommendation(
        timestamp=TIMESTAMP,
        small_cell_ids=SELECTED_SITES,
        max_deployments=2,
    )

    assert not budget_violation["approved"]

    assert not budget_violation["structurally_valid"]

    assert (
        budget_violation["validation_status"]
        == "rejected_structural"
    )

    assert (
        "deployment_budget"
        in budget_violation["failed_constraints"]
    )

    assert budget_violation["num_simulations"] == 0

    # Test 3: Invalid candidate site.

    invalid_site = tools.validate_recommendation(
        timestamp=TIMESTAMP,
        small_cell_ids=["S99"],
    )

    assert not invalid_site["approved"]

    assert (
        "valid_candidate_sites"
        in invalid_site["failed_constraints"]
    )

    assert invalid_site["num_simulations"] == 0

    # Test 4: Duplicate candidate sites.

    duplicate = tools.validate_recommendation(
        timestamp=TIMESTAMP,
        small_cell_ids=["S1", "S1"],
    )

    assert not duplicate["approved"]

    assert (
        "unique_candidate_sites"
        in duplicate["failed_constraints"]
    )

    # Test 5: Unrealistic traffic target.

    unrealistic = tools.validate_recommendation(
        timestamp=TIMESTAMP,
        small_cell_ids=SELECTED_SITES,
        max_deployments=3,
        min_traffic_satisfaction_percent=90.0,
    )

    print("\nREJECTED PERFORMANCE RECOMMENDATION")

    print(
        json.dumps(
            unrealistic["performance_checks"],
            indent=2,
        )
    )

    assert unrealistic["structurally_valid"]

    assert not unrealistic["operationally_feasible"]

    assert not unrealistic["approved"]

    assert (
        unrealistic["validation_status"]
        == "rejected_performance"
    )

    assert (
        "minimum_traffic_satisfaction"
        in unrealistic["failed_constraints"]
    )

    # Test 6: Unrealistic user satisfaction target.

    user_target = tools.validate_recommendation(
        timestamp=TIMESTAMP,
        small_cell_ids=SELECTED_SITES,
        min_user_satisfaction_percent=90.0,
    )

    assert not user_target["approved"]

    assert (
        "minimum_user_satisfaction"
        in user_target["failed_constraints"]
    )

    # Test 7: Complete congestion elimination.

    no_congestion = tools.validate_recommendation(
        timestamp=TIMESTAMP,
        small_cell_ids=SELECTED_SITES,
        require_no_overloaded_cells=True,
    )

    assert not no_congestion["approved"]

    assert (
        "no_overloaded_cells"
        in no_congestion["failed_constraints"]
    )

    # Test 8: Maximum offered load.

    load_constraint = tools.validate_recommendation(
        timestamp=TIMESTAMP,
        small_cell_ids=SELECTED_SITES,
        max_offered_load_percent=100.0,
    )

    assert not load_constraint["approved"]

    assert (
        "maximum_offered_load"
        in load_constraint["failed_constraints"]
    )

    # Test 9: No improvement over baseline.

    no_improvement = tools.validate_recommendation(
        timestamp=TIMESTAMP,
        small_cell_ids=[],
        require_improvement=True,
    )

    assert not no_improvement["approved"]

    assert (
        "positive_unmet_demand_reduction"
        in no_improvement["failed_constraints"]
    )

    # Test 10: Baseline is permitted when improvement
    # is not an explicit requirement.

    baseline_allowed = tools.validate_recommendation(
        timestamp=TIMESTAMP,
        small_cell_ids=[],
        max_deployments=0,
        require_improvement=False,
    )

    assert baseline_allowed["approved"]

    # Test 11: Invalid constraint definitions.

    invalid_requests = [
        {"max_deployments": 4},

        {"max_deployments": -1},

        {
            "min_traffic_satisfaction_percent":
                110.0
        },

        {
            "min_user_satisfaction_percent":
                -10.0
        },

        {"max_offered_load_percent": -5.0},

        {"require_improvement": "yes"},
    ]

    for kwargs in invalid_requests:

        try:

            tools.validate_recommendation(
                timestamp=TIMESTAMP,
                small_cell_ids=SELECTED_SITES,
                **kwargs,
            )

        except ValueError as error:

            print(
                f"\nCorrectly rejected: {error}"
            )

        else:

            raise AssertionError(
                "Invalid constraint was accepted."
            )

    # Test 12: Optimizer-to-validator integration.

    optimization = tools.optimize_deployment(
        timestamp=TIMESTAMP,
        max_deployments=3,
        strategy="greedy",
    )

    selected_sites = optimization[
        "recommendation"
    ]["selected_small_cells"]

    verified = tools.validate_recommendation(
        timestamp=TIMESTAMP,
        small_cell_ids=selected_sites,
        max_deployments=3,
        min_traffic_satisfaction_percent=50.0,
    )

    assert verified["approved"]

    # Test 13: JSON serialization.

    for report in [
        approved,
        budget_violation,
        unrealistic,
        verified,
    ]:

        serialized = json.dumps(
            report,
            allow_nan=False,
        )

        json.loads(serialized)

    # Test 14: Human authorization boundary.

    assert approved["simulation_only"]

    assert approved[
        "human_authorization_required"
    ]

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print("Valid recommendation: PASS")
    print("Budget violation rejection: PASS")
    print("Invalid candidate rejection: PASS")
    print("Duplicate candidate rejection: PASS")
    print("Traffic satisfaction constraint: PASS")
    print("User satisfaction constraint: PASS")
    print("Congestion elimination constraint: PASS")
    print("Maximum offered load constraint: PASS")
    print("Baseline improvement constraint: PASS")
    print("Optional improvement requirement: PASS")
    print("Invalid constraint rejection: PASS")
    print("Optimizer-validator integration: PASS")
    print("JSON serialization: PASS")
    print("Human authorization boundary: PASS")

    print(
        f"\nValidation runtime: "
        f"{approved['runtime_seconds']:.6f} s"
    )

    print(
        "\nALL RECOMMENDATION "
        "VALIDATION TESTS PASSED"
    )


if __name__ == "__main__":
    main()