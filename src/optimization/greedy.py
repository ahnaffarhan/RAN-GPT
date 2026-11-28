"""
Greedy small-cell deployment optimization.

Adds one candidate small cell at a time,
selecting the configuration that minimizes
unmet traffic demand.
"""

from dataclasses import dataclass
import time

import numpy as np
import pandas as pd

from src.optimization.deployment import (
    DeploymentScenario,
    validate_candidate_ids
)

from src.optimization.exhaustive import (
    DeploymentEvaluation,
    evaluate_deployment
)


@dataclass(frozen=True)
class GreedyIteration:

    iteration: int

    previous_scenario: DeploymentScenario

    selected_evaluation: DeploymentEvaluation

    candidate_evaluations: tuple

    marginal_improvement_mbps: float

    @property
    def num_evaluations(self):

        return len(self.candidate_evaluations)

    @property
    def selected_scenario(self):

        return self.selected_evaluation.scenario

    def to_record(self):

        record = (
            self.selected_evaluation.to_record()
        )

        record.update({

            "iteration": self.iteration,

            "previous_scenario":
                self.previous_scenario.scenario_id,

            "candidate_evaluations":
                self.num_evaluations,

            "marginal_improvement_mbps":
                self.marginal_improvement_mbps

        })

        return record


@dataclass(frozen=True)
class GreedySearchResult:

    baseline: DeploymentEvaluation

    best: DeploymentEvaluation

    iterations: tuple

    evaluations: tuple

    max_deployments: int

    runtime_seconds: float

    stopping_reason: str

    @property
    def num_evaluations(self):

        return len(self.evaluations)

    @property
    def num_failed_evaluations(self):

        return sum(
            not evaluation.converged
            for evaluation in self.evaluations
        )

    @property
    def selected_small_cells(self):

        return self.best.scenario.small_cell_ids

    @property
    def total_improvement_mbps(self):

        return (
            self.baseline.unmet_demand_mbps
            - self.best.unmet_demand_mbps
        )

    def to_dataframe(self):

        return pd.DataFrame([
            evaluation.to_record()
            for evaluation in self.evaluations
        ])

    def iteration_dataframe(self):

        return pd.DataFrame([
            iteration.to_record()
            for iteration in self.iterations
        ])


def greedy_search(
    twin,
    traffic,
    candidate_ids,
    max_deployments=3,
    propagation_model="sionna",
    allocation_policy="proportional",
    small_cell_bias_db=0.0,
    minimum_improvement_mbps=1e-8,
    verbose=True
):

    """
    Forward greedy deployment search.

    Starts with the existing macro network.

    At each iteration:
    1. Evaluate adding each remaining candidate.
    2. Select the best converged configuration.
    3. Accept it only if unmet demand decreases.
    4. Stop when the budget is exhausted or
       no further improvement is available.
    """

    candidate_ids = validate_candidate_ids(
        candidate_ids
    )

    if max_deployments < 0:

        raise ValueError(
            "Deployment budget cannot be negative."
        )

    if max_deployments > len(candidate_ids):

        raise ValueError(
            "Budget exceeds available candidates."
        )

    if (
        not np.isfinite(minimum_improvement_mbps)
        or minimum_improvement_mbps < 0
    ):

        raise ValueError(
            "Invalid minimum improvement."
        )

    start = time.perf_counter()

    evaluations = []

    iteration_results = []

    # =====================================
    # 1. Evaluate the baseline network
    # =====================================

    baseline_scenario = DeploymentScenario(
        small_cell_ids=()
    )

    baseline = evaluate_deployment(

        twin=twin,

        scenario=baseline_scenario,

        traffic=traffic,

        propagation_model=propagation_model,

        allocation_policy=allocation_policy,

        small_cell_bias_db=small_cell_bias_db

    )

    if not baseline.converged:

        raise RuntimeError(
            "Baseline simulation did not converge."
        )

    evaluations.append(baseline)

    current = baseline

    selected_ids = ()

    stopping_reason = "budget_exhausted"

    if verbose:

        print("=" * 70)
        print("GREEDY CAPACITY OPTIMIZATION")
        print("=" * 70)

        print(
            "Candidate sites:",
            len(candidate_ids)
        )

        print(
            "Maximum deployments:",
            max_deployments
        )

        print(
            f"Baseline unmet demand: "
            f"{baseline.unmet_demand_mbps:.2f} Mbps"
        )

    # =====================================
    # 2. Iteratively add small cells
    # =====================================

    for iteration in range(
        1,
        max_deployments + 1
    ):

        remaining_ids = [

            station_id

            for station_id in candidate_ids

            if station_id not in selected_ids

        ]

        if not remaining_ids:

            stopping_reason = (
                "no_remaining_candidates"
            )

            break

        candidate_evaluations = []

        if verbose:

            print(
                f"\nIteration {iteration}: "
                f"evaluating "
                f"{len(remaining_ids)} candidates"
            )

        # =================================
        # 3. Evaluate each possible addition
        # =================================

        for station_id in remaining_ids:

            proposed_ids = set(selected_ids)

            proposed_ids.add(station_id)

            # Preserve the original candidate order
            # for consistent scenario identifiers.

            ordered_ids = tuple(

                candidate_id

                for candidate_id in candidate_ids

                if candidate_id in proposed_ids

            )

            scenario = DeploymentScenario(
                small_cell_ids=ordered_ids
            )

            evaluation = evaluate_deployment(

                twin=twin,

                scenario=scenario,

                traffic=traffic,

                propagation_model=propagation_model,

                allocation_policy=allocation_policy,

                small_cell_bias_db=small_cell_bias_db

            )

            evaluations.append(evaluation)

            candidate_evaluations.append(
                evaluation
            )

        # =================================
        # 4. Select the best valid candidate
        # =================================

        valid_candidates = [

            evaluation

            for evaluation in candidate_evaluations

            if evaluation.converged

        ]

        if not valid_candidates:

            stopping_reason = (
                "no_converged_candidates"
            )

            break

        best_candidate = min(

            valid_candidates,

            key=lambda evaluation:
                evaluation.ranking_key

        )

        improvement = (

            current.unmet_demand_mbps

            - best_candidate.unmet_demand_mbps

        )

        # =================================
        # 5. Check marginal improvement
        # =================================

        if improvement <= minimum_improvement_mbps:

            stopping_reason = (
                "no_positive_marginal_improvement"
            )

            if verbose:

                print(
                    "Stopping: no sufficient "
                    "improvement."
                )

            break

        iteration_result = GreedyIteration(

            iteration=iteration,

            previous_scenario=current.scenario,

            selected_evaluation=best_candidate,

            candidate_evaluations=tuple(
                candidate_evaluations
            ),

            marginal_improvement_mbps=improvement

        )

        iteration_results.append(
            iteration_result
        )

        current = best_candidate

        selected_ids = (
            current.scenario.small_cell_ids
        )

        if verbose:

            print(
                "Selected deployment:",
                current.scenario_id
            )

            print(
                f"Unmet demand: "
                f"{current.unmet_demand_mbps:.2f} Mbps"
            )

            print(
                f"Marginal improvement: "
                f"{improvement:.2f} Mbps"
            )

            print(
                "Total evaluations:",
                len(evaluations)
            )

    # =====================================
    # 6. Validate fixed traffic demand
    # =====================================

    demands = np.array([

        evaluation.total_demand_mbps

        for evaluation in evaluations

    ])

    np.testing.assert_allclose(

        demands,

        baseline.total_demand_mbps,

        rtol=1e-9,

        atol=1e-9

    )

    result = GreedySearchResult(

        baseline=baseline,

        best=current,

        iterations=tuple(iteration_results),

        evaluations=tuple(evaluations),

        max_deployments=max_deployments,

        runtime_seconds=(
            time.perf_counter() - start
        ),

        stopping_reason=stopping_reason

    )

    # =====================================
    # 7. Final validation
    # =====================================

    assert (
        result.best.num_deployments
        <= max_deployments
    )

    assert (
        result.best.unmet_demand_mbps
        <= baseline.unmet_demand_mbps + 1e-8
    )

    if verbose:

        print("\n" + "=" * 70)
        print("GREEDY SEARCH COMPLETED")
        print("=" * 70)

        print(
            "Best deployment:",
            result.best.scenario_id
        )

        print(
            "Total evaluations:",
            result.num_evaluations
        )

        print(
            "Failed evaluations:",
            result.num_failed_evaluations
        )

        print(
            f"Total improvement: "
            f"{result.total_improvement_mbps:.2f} Mbps"
        )

        print(
            "Stopping reason:",
            result.stopping_reason
        )

        print(
            f"Runtime: "
            f"{result.runtime_seconds:.4f} seconds"
        )

    return result