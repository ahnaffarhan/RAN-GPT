"""
Multi-scenario robust RAN capacity optimization.

Evaluates infrastructure configurations under
multiple traffic conditions.
"""

from dataclasses import dataclass
import time

import numpy as np
import pandas as pd

from src.optimization.deployment import (
    DeploymentScenario,
    enumerate_deployment_scenarios
)

from src.optimization.exhaustive import (
    DeploymentEvaluation,
    evaluate_deployment
)


@dataclass(frozen=True)
class RobustDeploymentEvaluation:

    scenario: DeploymentScenario

    scenario_evaluations: tuple

    @property
    def scenario_id(self):
        return self.scenario.scenario_id

    @property
    def num_deployments(self):
        return len(self.scenario.small_cell_ids)

    @property
    def converged(self):
        return all(
            evaluation.converged
            for evaluation in self.scenario_evaluations
        )

    @property
    def unmet_demands(self):
        return np.array([
            evaluation.unmet_demand_mbps
            for evaluation in self.scenario_evaluations
        ])

    @property
    def mean_unmet_demand_mbps(self):
        return float(np.mean(self.unmet_demands))

    @property
    def worst_unmet_demand_mbps(self):
        return float(np.max(self.unmet_demands))

    @property
    def std_unmet_demand_mbps(self):
        return float(np.std(self.unmet_demands))

    @property
    def mean_throughput_mbps(self):
        return float(np.mean([
            evaluation.throughput_mbps
            for evaluation in self.scenario_evaluations
        ]))

    @property
    def mean_user_satisfaction(self):
        return float(np.mean([
            evaluation.user_satisfaction
            for evaluation in self.scenario_evaluations
        ]))

    @property
    def worst_user_satisfaction(self):
        return float(np.min([
            evaluation.user_satisfaction
            for evaluation in self.scenario_evaluations
        ]))

    @property
    def mean_traffic_satisfaction(self):
        return float(np.mean([
            evaluation.traffic_satisfaction
            for evaluation in self.scenario_evaluations
        ]))

    def objective(self, risk_weight=0.5):

        if not np.isfinite(risk_weight):
            raise ValueError("Invalid risk weight.")

        if not 0 <= risk_weight <= 1:
            raise ValueError(
                "Risk weight must be between 0 and 1."
            )

        return (
            (1 - risk_weight)
            * self.mean_unmet_demand_mbps

            + risk_weight
            * self.worst_unmet_demand_mbps
        )

    def ranking_key(self, risk_weight=0.5):

        return (
            round(self.objective(risk_weight), 8),
            self.num_deployments,
            -self.mean_user_satisfaction,
            self.scenario_id
        )

    def to_record(self, risk_weight=0.5):

        return {
            "scenario_id": self.scenario_id,

            "deployed_small_cells":
                ",".join(self.scenario.small_cell_ids),

            "num_deployments":
                self.num_deployments,

            "mean_unmet_demand_mbps":
                self.mean_unmet_demand_mbps,

            "worst_unmet_demand_mbps":
                self.worst_unmet_demand_mbps,

            "std_unmet_demand_mbps":
                self.std_unmet_demand_mbps,

            "mean_throughput_mbps":
                self.mean_throughput_mbps,

            "mean_user_satisfaction_percent":
                100 * self.mean_user_satisfaction,

            "worst_user_satisfaction_percent":
                100 * self.worst_user_satisfaction,

            "mean_traffic_satisfaction_percent":
                100 * self.mean_traffic_satisfaction,

            "risk_weight":
                risk_weight,

            "robust_objective":
                self.objective(risk_weight),

            "converged":
                self.converged
        }


def evaluate_robust_deployment(
    twin,
    scenario,
    traffic_scenarios,
    propagation_model="sionna",
    allocation_policy="proportional",
    small_cell_bias_db=0.0
):

    traffic_scenarios = tuple(traffic_scenarios)

    if not traffic_scenarios:
        raise ValueError(
            "At least one traffic scenario is required."
        )

    evaluations = []

    for traffic in traffic_scenarios:

        evaluation = evaluate_deployment(
            twin=twin,
            scenario=scenario,
            traffic=traffic,
            propagation_model=propagation_model,
            allocation_policy=allocation_policy,
            small_cell_bias_db=small_cell_bias_db
        )

        evaluations.append(evaluation)

    return RobustDeploymentEvaluation(
        scenario=scenario,
        scenario_evaluations=tuple(evaluations)
    )


@dataclass(frozen=True)
class RobustSearchResult:

    evaluations: tuple

    num_traffic_scenarios: int

    max_deployments: int

    runtime_seconds: float

    @property
    def num_configurations(self):
        return len(self.evaluations)

    @property
    def num_simulations(self):
        return (
            self.num_configurations
            * self.num_traffic_scenarios
        )

    @property
    def valid_evaluations(self):
        return tuple(
            evaluation
            for evaluation in self.evaluations
            if evaluation.converged
        )

    @property
    def num_failed_configurations(self):
        return (
            self.num_configurations
            - len(self.valid_evaluations)
        )

    @property
    def baseline(self):

        for evaluation in self.evaluations:
            if evaluation.num_deployments == 0:
                return evaluation

        raise RuntimeError("Baseline not found.")

    def best(self, risk_weight=0.5, budget=None):

        if budget is None:
            budget = self.max_deployments

        if not 0 <= budget <= self.max_deployments:
            raise ValueError("Invalid deployment budget.")

        if not 0 <= risk_weight <= 1:
            raise ValueError("Invalid risk weight.")

        candidates = [
            evaluation
            for evaluation in self.valid_evaluations
            if evaluation.num_deployments <= budget
        ]

        if not candidates:
            raise RuntimeError(
                "No converged configurations."
            )

        return min(
            candidates,
            key=lambda evaluation:
                evaluation.ranking_key(risk_weight)
        )

    def to_dataframe(self, risk_weight=0.5):

        ranked = sorted(
            self.evaluations,
            key=lambda evaluation: (
                not evaluation.converged,
                evaluation.ranking_key(risk_weight)
            )
        )

        return pd.DataFrame([
            evaluation.to_record(risk_weight)
            for evaluation in ranked
        ])


def robust_exhaustive_search(
    twin,
    traffic_scenarios,
    candidate_ids,
    max_deployments=3,
    propagation_model="sionna",
    allocation_policy="proportional",
    small_cell_bias_db=0.0,
    risk_weight=0.5,
    verbose=True,
    progress_interval=50
):

    traffic_scenarios = tuple(traffic_scenarios)

    if not traffic_scenarios:
        raise ValueError("No traffic scenarios supplied.")

    if not 0 <= risk_weight <= 1:
        raise ValueError("Invalid risk weight.")

    if progress_interval <= 0:
        raise ValueError("Invalid progress interval.")

    scenarios = enumerate_deployment_scenarios(
        candidate_ids=candidate_ids,
        max_deployments=max_deployments,
        include_baseline=True
    )

    start = time.perf_counter()

    evaluations = []

    best_so_far = None

    total = len(scenarios)

    num_traffic = len(traffic_scenarios)

    if verbose:

        print("=" * 70)
        print("ROBUST CAPACITY OPTIMIZATION")
        print("=" * 70)

        print("Deployment configurations:", total)

        print("Traffic scenarios:", num_traffic)

        print(
            "Total planned simulations:",
            total * num_traffic
        )

        print("Risk weight:", risk_weight)

    for index, scenario in enumerate(
        scenarios,
        start=1
    ):

        evaluation = evaluate_robust_deployment(
            twin=twin,
            scenario=scenario,
            traffic_scenarios=traffic_scenarios,
            propagation_model=propagation_model,
            allocation_policy=allocation_policy,
            small_cell_bias_db=small_cell_bias_db
        )

        evaluations.append(evaluation)

        if evaluation.converged:

            if (
                best_so_far is None
                or evaluation.ranking_key(risk_weight)
                < best_so_far.ranking_key(risk_weight)
            ):

                best_so_far = evaluation

        if verbose and (
            index == 1
            or index % progress_interval == 0
            or index == total
        ):

            elapsed = time.perf_counter() - start

            eta = (
                elapsed / index
                * (total - index)
            )

            best_id = (
                best_so_far.scenario_id
                if best_so_far is not None
                else "none"
            )

            best_objective = (
                best_so_far.objective(risk_weight)
                if best_so_far is not None
                else float("inf")
            )

            print(
                f"[{index:4d}/{total}] "
                f"{100 * index / total:6.2f}% | "
                f"Simulations: {index * num_traffic} | "
                f"Elapsed: {elapsed:.2f}s | "
                f"ETA: {eta:.2f}s | "
                f"Best: {best_id} | "
                f"Objective: {best_objective:.2f}"
            )

    result = RobustSearchResult(
        evaluations=tuple(evaluations),
        num_traffic_scenarios=num_traffic,
        max_deployments=max_deployments,
        runtime_seconds=time.perf_counter() - start
    )

    if not result.baseline.converged:
        raise RuntimeError(
            "Baseline did not converge."
        )

    expected_demands = np.array([
        traffic.total_demand_mbps
        for traffic in traffic_scenarios
    ])

    for evaluation in result.evaluations:

        evaluated_demands = np.array([
            item.total_demand_mbps
            for item in evaluation.scenario_evaluations
        ])

        np.testing.assert_allclose(
            evaluated_demands,
            expected_demands,
            rtol=1e-9,
            atol=1e-9
        )

    if verbose:

        print("\nROBUST SEARCH COMPLETED")

        print(
            "Total configurations:",
            result.num_configurations
        )

        print(
            "Total simulations:",
            result.num_simulations
        )

        print(
            "Failed configurations:",
            result.num_failed_configurations
        )

        print(
            "Average-case optimum:",
            result.best(risk_weight=0).scenario_id
        )

        print(
            "Balanced optimum:",
            result.best(risk_weight=0.5).scenario_id
        )

        print(
            "Worst-case optimum:",
            result.best(risk_weight=1).scenario_id
        )

        print(
            f"Runtime: {result.runtime_seconds:.4f}s"
        )

    return result