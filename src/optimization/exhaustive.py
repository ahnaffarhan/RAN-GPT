"""
Exhaustive small-cell deployment optimization.

Evaluates every valid deployment configuration
using the load-coupled RAN digital twin.
"""

from dataclasses import dataclass
import time

import numpy as np
import pandas as pd

from src.optimization.deployment import (
    DeploymentScenario,
    enumerate_deployment_scenarios
)


@dataclass(frozen=True)
class DeploymentEvaluation:

    scenario: DeploymentScenario

    total_demand_mbps: float

    throughput_mbps: float

    unmet_demand_mbps: float

    traffic_satisfaction: float

    user_satisfaction: float

    satisfaction_fairness: float

    fifth_percentile_throughput_mbps: float

    overloaded_cells: tuple

    maximum_offered_load: float

    mean_utilization: float

    converged: bool

    iterations: int

    runtime_seconds: float

    @property
    def num_deployments(self):

        return self.scenario.num_deployments

    @property
    def scenario_id(self):

        return self.scenario.scenario_id

    @property
    def num_overloaded_cells(self):

        return len(self.overloaded_cells)

    @property
    def ranking_key(self):

        return (
            round(self.unmet_demand_mbps, 8),
            self.num_deployments,
            -self.user_satisfaction,
            -self.satisfaction_fairness,
            self.scenario_id
        )

    def to_record(self):

        return {
            "scenario_id": self.scenario_id,

            "deployed_small_cells":
                ",".join(
                    self.scenario.small_cell_ids
                ),

            "num_deployments":
                self.num_deployments,

            "total_demand_mbps":
                self.total_demand_mbps,

            "throughput_mbps":
                self.throughput_mbps,

            "unmet_demand_mbps":
                self.unmet_demand_mbps,

            "traffic_satisfaction_percent":
                self.traffic_satisfaction * 100,

            "user_satisfaction_percent":
                self.user_satisfaction * 100,

            "satisfaction_fairness":
                self.satisfaction_fairness,

            "fifth_percentile_throughput_mbps":
                self.fifth_percentile_throughput_mbps,

            "num_overloaded_cells":
                self.num_overloaded_cells,

            "overloaded_cells":
                ",".join(self.overloaded_cells),

            "maximum_offered_load_percent":
                self.maximum_offered_load * 100,

            "mean_utilization_percent":
                self.mean_utilization * 100,

            "converged":
                self.converged,

            "iterations":
                self.iterations,

            "runtime_seconds":
                self.runtime_seconds
        }


def evaluate_deployment(
    twin,
    scenario,
    traffic,
    propagation_model="sionna",
    allocation_policy="proportional",
    small_cell_bias_db=0.0
):

    """
    Evaluate a single infrastructure configuration
    under a fixed user traffic scenario.
    """

    start = time.perf_counter()

    if not np.isfinite(small_cell_bias_db):

        raise ValueError(
            "Invalid small-cell association bias."
        )

    bias_db = {
        station_id: small_cell_bias_db

        for station_id
        in scenario.small_cell_ids
    }

    result = twin.simulate(

        timestamp=traffic.timestamp,

        deployed_small_cells=list(
            scenario.small_cell_ids
        ),

        bias_db=bias_db,

        traffic=traffic,

        propagation_model=propagation_model,

        allocation_policy=allocation_policy,

        load_coupling=True

    )

    allocation = result.allocation

    resources = result.resources

    return DeploymentEvaluation(

        scenario=scenario,

        total_demand_mbps=
            allocation.total_demand_mbps,

        throughput_mbps=
            allocation.total_throughput_mbps,

        unmet_demand_mbps=
            allocation.total_unmet_demand_mbps,

        traffic_satisfaction=
            allocation.traffic_satisfaction,

        user_satisfaction=
            allocation.user_satisfaction,

        satisfaction_fairness=
            allocation.satisfaction_fairness,

        fifth_percentile_throughput_mbps=
            allocation.fifth_percentile_throughput_mbps,

        overloaded_cells=tuple(
            resources.overloaded_station_ids
        ),

        maximum_offered_load=float(
            np.max(resources.offered_load)
        ),

        mean_utilization=float(
            np.mean(
                allocation.utilization_per_station
            )
        ),

        converged=result.converged,

        iterations=result.iterations,

        runtime_seconds=(
            time.perf_counter() - start
        )

    )


@dataclass(frozen=True)
class ExhaustiveSearchResult:

    evaluations: tuple

    max_deployments: int

    runtime_seconds: float

    @property
    def num_evaluations(self):

        return len(self.evaluations)

    @property
    def valid_evaluations(self):

        return tuple(
            evaluation

            for evaluation in self.evaluations

            if evaluation.converged
        )

    @property
    def num_failed_evaluations(self):

        return (
            self.num_evaluations
            - len(self.valid_evaluations)
        )

    @property
    def ranked_evaluations(self):

        return tuple(
            sorted(
                self.valid_evaluations,
                key=lambda x: x.ranking_key
            )
        )

    @property
    def baseline(self):

        for evaluation in self.evaluations:

            if evaluation.num_deployments == 0:

                return evaluation

        raise RuntimeError(
            "Baseline evaluation not found."
        )

    @property
    def best(self):

        if not self.ranked_evaluations:

            raise RuntimeError(
                "No converged deployment evaluations."
            )

        return self.ranked_evaluations[0]

    def best_for_budget(self, budget):

        if budget < 0 or budget > self.max_deployments:

            raise ValueError(
                "Budget outside evaluated range."
            )

        candidates = [
            evaluation

            for evaluation in self.valid_evaluations

            if evaluation.num_deployments <= budget
        ]

        if not candidates:

            raise RuntimeError(
                "No converged candidates for budget."
            )

        return min(
            candidates,
            key=lambda x: x.ranking_key
        )

    def to_dataframe(self):

        records = [
            evaluation.to_record()

            for evaluation in self.evaluations
        ]

        return pd.DataFrame(records).sort_values(

            by=[
                "converged",
                "unmet_demand_mbps",
                "num_deployments",
                "user_satisfaction_percent",
                "satisfaction_fairness",
                "scenario_id"
            ],

            ascending=[
                False,
                True,
                True,
                False,
                False,
                True
            ]

        ).reset_index(drop=True)


def exhaustive_search(
    twin,
    traffic,
    candidate_ids,
    max_deployments=3,
    propagation_model="sionna",
    allocation_policy="proportional",
    small_cell_bias_db=0.0,
    verbose=True,
    progress_interval=50
):

    """
    Evaluate every deployment configuration
    within the specified infrastructure budget.
    """

    if progress_interval <= 0:

        raise ValueError(
            "Progress interval must be positive."
        )

    scenarios = enumerate_deployment_scenarios(

        candidate_ids=candidate_ids,

        max_deployments=max_deployments,

        include_baseline=True

    )

    evaluations = []

    best_so_far = None

    start = time.perf_counter()

    total = len(scenarios)

    if verbose:

        print("=" * 70)
        print("EXHAUSTIVE CAPACITY OPTIMIZATION")
        print("=" * 70)

        print("Total configurations:", total)

        print("Maximum deployments:", max_deployments)

        print(
            "Traffic demand:",
            f"{traffic.total_demand_mbps:.2f} Mbps"
        )

        print("Propagation:", propagation_model)

        print("Scheduling:", allocation_policy)

        print("Small-cell bias:", small_cell_bias_db)

    for index, scenario in enumerate(
        scenarios,
        start=1
    ):

        evaluation = evaluate_deployment(

            twin=twin,

            scenario=scenario,

            traffic=traffic,

            propagation_model=propagation_model,

            allocation_policy=allocation_policy,

            small_cell_bias_db=small_cell_bias_db

        )

        evaluations.append(evaluation)

        if evaluation.converged:

            if (

                best_so_far is None

                or evaluation.ranking_key
                < best_so_far.ranking_key

            ):

                best_so_far = evaluation

        if verbose and (

            index == 1

            or index % progress_interval == 0

            or index == total

        ):

            elapsed = (
                time.perf_counter() - start
            )

            average_runtime = elapsed / index

            remaining = (
                total - index
            ) * average_runtime

            best_id = (
                best_so_far.scenario_id

                if best_so_far is not None

                else "none"
            )

            best_unmet = (
                best_so_far.unmet_demand_mbps

                if best_so_far is not None

                else float("inf")
            )

            print(

                f"[{index:4d}/{total}] "

                f"{100 * index / total:6.2f}% | "

                f"Elapsed: {elapsed:.2f}s | "

                f"ETA: {remaining:.2f}s | "

                f"Best: {best_id} | "

                f"Unmet: {best_unmet:.2f} Mbps"

            )

    search_result = ExhaustiveSearchResult(

        evaluations=tuple(evaluations),

        max_deployments=max_deployments,

        runtime_seconds=(
            time.perf_counter() - start
        )

    )

    if not search_result.baseline.converged:

        raise RuntimeError(
            "Baseline simulation did not converge."
        )

    # Verify identical demand across configurations.

    demands = np.array([
        evaluation.total_demand_mbps

        for evaluation in evaluations
    ])

    np.testing.assert_allclose(

        demands,

        search_result.baseline.total_demand_mbps,

        rtol=1e-9,

        atol=1e-9

    )

    if verbose:

        print("\nSearch completed.")

        print(
            "Total runtime:",
            f"{search_result.runtime_seconds:.4f}s"
        )

        print(
            "Converged configurations:",
            len(search_result.valid_evaluations)
        )

        print(
            "Failed configurations:",
            search_result.num_failed_evaluations
        )

        print(
            "Best deployment:",
            search_result.best.scenario_id
        )

    return search_result