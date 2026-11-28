import math
import time

from src.agent.optimization_tools import (
    OptimizationEngineeringTools,
)

from src.optimization.robust import (
    robust_exhaustive_search,
    evaluate_robust_deployment,
)

from src.optimization.deployment import (
    count_deployment_scenarios,
)


class RobustEngineeringTools(
    OptimizationEngineeringTools
):
    """
    Risk-aware capacity planning across multiple
    predicted traffic scenarios.
    """

    def optimize_robust_deployment(
        self,
        timestamps: list[str],
        max_deployments: int = 3,
        risk_weight: float = 0.5,
        forecasting_model: str = "xgboost",
        propagation_model: str = "sionna",
        allocation_policy: str = "proportional",
        small_cell_bias_db: float = 0.0,
    ) -> dict:
        """
        Optimize one infrastructure deployment across
        multiple predicted traffic conditions.

        Args:
            timestamps: List of 2 to 12 distinct
                forecast target timestamps.

            max_deployments: Maximum number of
                additional small cells, from 0 to 3.

            risk_weight: Weight assigned to worst-case
                unmet demand, between 0 and 1.

            forecasting_model: xgboost or persistence.

            propagation_model: sionna or analytical.

            allocation_policy: proportional, max_min,
                or max_throughput.

            small_cell_bias_db: Association bias for
                deployed small cells, from -12 to 12 dB.

        Returns:
            Recommended deployment, robust objective,
            scenario-level performance, verification,
            and search statistics.
        """

        start = time.perf_counter()

        # Validate timestamps.

        if not isinstance(timestamps, list):
            raise ValueError(
                "timestamps must be a list."
            )

        if not 2 <= len(timestamps) <= 12:
            raise ValueError(
                "Provide between 2 and 12 timestamps."
            )

        if any(
            not isinstance(timestamp, str)
            for timestamp in timestamps
        ):
            raise ValueError(
                "All timestamps must be strings."
            )

        # Validate infrastructure budget.

        if (
            isinstance(max_deployments, bool)
            or not isinstance(max_deployments, int)
            or not 0 <= max_deployments <= 3
        ):
            raise ValueError(
                "Deployment budget must be an "
                "integer between 0 and 3."
            )

        # Validate risk preference.

        if (
            not math.isfinite(risk_weight)
            or not 0.0 <= risk_weight <= 1.0
        ):
            raise ValueError(
                "risk_weight must be between 0 and 1."
            )

        if forecasting_model not in {
            "xgboost",
            "persistence",
        }:
            raise ValueError(
                "Unsupported forecasting model."
            )

        if propagation_model not in {
            "sionna",
            "analytical",
        }:
            raise ValueError(
                "Unsupported propagation model."
            )

        if allocation_policy not in {
            "proportional",
            "max_min",
            "max_throughput",
        }:
            raise ValueError(
                "Unsupported allocation policy."
            )

        if (
            not math.isfinite(small_cell_bias_db)
            or not -12.0 <= small_cell_bias_db <= 12.0
        ):
            raise ValueError(
                "Small-cell bias must be between "
                "-12 and +12 dB."
            )

        # Reconstruct user demand for every scenario.

        traffic_scenarios = tuple(
            self._build_forecast_traffic(
                timestamp=timestamp,
                model=forecasting_model,
            )
            for timestamp in timestamps
        )

        normalized_timestamps = [
            traffic.timestamp.isoformat()
            for traffic in traffic_scenarios
        ]

        if len(set(normalized_timestamps)) != len(
            normalized_timestamps
        ):
            raise ValueError(
                "Duplicate timestamps are not allowed."
            )

        candidate_ids = list(
            self.cache.small_station_ids
        )

        possible_configurations = (
            count_deployment_scenarios(
                num_candidates=len(candidate_ids),
                max_deployments=max_deployments,
                include_baseline=True,
            )
        )

        # Run robust exhaustive optimization.

        search_start = time.perf_counter()

        search = robust_exhaustive_search(
            twin=self.twin,
            traffic_scenarios=traffic_scenarios,
            candidate_ids=candidate_ids,
            max_deployments=max_deployments,
            propagation_model=propagation_model,
            allocation_policy=allocation_policy,
            small_cell_bias_db=small_cell_bias_db,
            risk_weight=risk_weight,
            verbose=False,
        )

        search_runtime = (
            time.perf_counter() - search_start
        )

        baseline = search.baseline

        best = search.best(
            risk_weight=risk_weight
        )

        selected_sites = list(
            best.scenario.small_cell_ids
        )

        # Validate the selected infrastructure.

        if len(selected_sites) > max_deployments:
            raise RuntimeError(
                "Robust optimization violated budget."
            )

        if not set(selected_sites).issubset(
            candidate_ids
        ):
            raise RuntimeError(
                "Invalid deployment sites selected."
            )

        if not baseline.converged or not best.converged:
            raise RuntimeError(
                "Selected configuration did not "
                "converge across all scenarios."
            )

        # Independently verify the recommendation.

        verified = evaluate_robust_deployment(
            twin=self.twin,
            scenario=best.scenario,
            traffic_scenarios=traffic_scenarios,
            propagation_model=propagation_model,
            allocation_policy=allocation_policy,
            small_cell_bias_db=small_cell_bias_db,
        )

        if not verified.converged:
            raise RuntimeError(
                "Independent verification failed "
                "to converge."
            )

        if not math.isclose(
            verified.objective(risk_weight),
            best.objective(risk_weight),
            rel_tol=0.0,
            abs_tol=0.001,
        ):
            raise RuntimeError(
                "Robust objective verification failed."
            )

        # Compare aggregate performance.

        baseline_objective = baseline.objective(
            risk_weight
        )

        optimized_objective = best.objective(
            risk_weight
        )

        objective_reduction = (
            baseline_objective
            - optimized_objective
        )

        mean_unmet_reduction = (
            baseline.mean_unmet_demand_mbps
            - best.mean_unmet_demand_mbps
        )

        worst_unmet_reduction = (
            baseline.worst_unmet_demand_mbps
            - best.worst_unmet_demand_mbps
        )

        def reduction_percent(before, after):

            if before <= 0:
                return None

            return round(
                (before - after) / before * 100,
                4,
            )

        # Compare each individual traffic scenario.

        scenario_performance = []

        for traffic, b, p in zip(
            traffic_scenarios,
            baseline.scenario_evaluations,
            best.scenario_evaluations,
            strict=True,
        ):

            scenario_performance.append(
                {
                    "timestamp": (
                        traffic.timestamp.isoformat()
                    ),

                    "predicted_demand_mbps": round(
                        float(
                            traffic.total_demand_mbps
                        ),
                        4,
                    ),

                    "baseline_throughput_mbps": round(
                        b.throughput_mbps, 4
                    ),

                    "optimized_throughput_mbps": round(
                        p.throughput_mbps, 4
                    ),

                    "baseline_unmet_demand_mbps": round(
                        b.unmet_demand_mbps, 4
                    ),

                    "optimized_unmet_demand_mbps": round(
                        p.unmet_demand_mbps, 4
                    ),

                    "unmet_demand_reduction_mbps": round(
                        b.unmet_demand_mbps
                        - p.unmet_demand_mbps,
                        4,
                    ),

                    "baseline_user_satisfaction_percent": (
                        round(
                            b.user_satisfaction * 100,
                            4,
                        )
                    ),

                    "optimized_user_satisfaction_percent": (
                        round(
                            p.user_satisfaction * 100,
                            4,
                        )
                    ),

                    "baseline_overloaded_cells": list(
                        b.overloaded_cells
                    ),

                    "optimized_overloaded_cells": list(
                        p.overloaded_cells
                    ),

                    "performance_improved": bool(
                        p.unmet_demand_mbps
                        < b.unmet_demand_mbps - 1e-8
                    ),

                    "performance_degraded": bool(
                        p.unmet_demand_mbps
                        > b.unmet_demand_mbps + 1e-8
                    ),

                    "converged": bool(
                        b.converged and p.converged
                    ),
                }
            )

        # Risk sensitivity using existing evaluations.
        # No additional digital twin runs are needed.

        risk_sensitivity = []

        for weight in [
            0.0, 0.25, 0.5, 0.75, 1.0
        ]:

            alternative = search.best(
                risk_weight=weight
            )

            risk_sensitivity.append(
                {
                    "risk_weight": weight,

                    "selected_small_cells": list(
                        alternative.scenario.small_cell_ids
                    ),

                    "mean_unmet_demand_mbps": round(
                        alternative.mean_unmet_demand_mbps,
                        4,
                    ),

                    "worst_unmet_demand_mbps": round(
                        alternative.worst_unmet_demand_mbps,
                        4,
                    ),

                    "robust_objective": round(
                        alternative.objective(weight),
                        4,
                    ),
                }
            )

        num_scenarios = len(traffic_scenarios)

        num_failed = int(
            search.num_failed_configurations
        )

        return {
            "optimization_objective": (
                "risk_weighted_mean_and_worst_unmet_demand"
            ),

            "risk_weight": float(risk_weight),

            "scenario_weighting": "equal",

            "forecasting_model": forecasting_model,

            "propagation_model": propagation_model,

            "allocation_policy": allocation_policy,

            "small_cell_bias_db": small_cell_bias_db,

            "recommendation": {
                "selected_small_cells": selected_sites,

                "num_selected_small_cells": len(
                    selected_sites
                ),

                "maximum_allowed_deployments": (
                    max_deployments
                ),

                "budget_satisfied": True,

                "candidate_sites_valid": True,

                "independently_verified": True,
            },

            "baseline": baseline.to_record(
                risk_weight=risk_weight
            ),

            "optimized": best.to_record(
                risk_weight=risk_weight
            ),

            "improvements": {
                "robust_objective_reduction": round(
                    objective_reduction, 4
                ),

                "robust_objective_reduction_percent": (
                    reduction_percent(
                        baseline_objective,
                        optimized_objective,
                    )
                ),

                "mean_unmet_demand_reduction_mbps": (
                    round(mean_unmet_reduction, 4)
                ),

                "mean_unmet_demand_reduction_percent": (
                    reduction_percent(
                        baseline.mean_unmet_demand_mbps,
                        best.mean_unmet_demand_mbps,
                    )
                ),

                "worst_unmet_demand_reduction_mbps": (
                    round(worst_unmet_reduction, 4)
                ),

                "worst_unmet_demand_reduction_percent": (
                    reduction_percent(
                        baseline.worst_unmet_demand_mbps,
                        best.worst_unmet_demand_mbps,
                    )
                ),

                "mean_throughput_gain_mbps": round(
                    best.mean_throughput_mbps
                    - baseline.mean_throughput_mbps,
                    4,
                ),

                "mean_user_satisfaction_gain_pp": round(
                    (
                        best.mean_user_satisfaction
                        - baseline.mean_user_satisfaction
                    ) * 100,
                    4,
                ),

                "num_improved_scenarios": sum(
                    item["performance_improved"]
                    for item in scenario_performance
                ),

                "num_degraded_scenarios": sum(
                    item["performance_degraded"]
                    for item in scenario_performance
                ),
            },

            "scenario_performance": scenario_performance,

            "risk_sensitivity": risk_sensitivity,

            "search_statistics": {
                "num_traffic_scenarios": num_scenarios,

                "total_possible_configurations": (
                    possible_configurations
                ),

                "evaluated_configurations": int(
                    search.num_configurations
                ),

                "search_simulations": int(
                    search.num_simulations
                ),

                "verification_simulations": num_scenarios,

                "total_simulations": (
                    int(search.num_simulations)
                    + num_scenarios
                ),

                "failed_configurations": num_failed,

                "search_runtime_seconds": round(
                    search_runtime, 6
                ),

                "global_optimality_guaranteed": (
                    num_failed == 0
                    and search.num_configurations
                    == possible_configurations
                ),
            },

            "total_runtime_seconds": round(
                time.perf_counter() - start,
                6,
            ),

            "forecast_mode": (
                "held_out_prediction_replay"
            ),

            "demand_reconstruction": (
                "historical_mean"
            ),

            "simulation_only": True,

            "data_source": (
                "synthetic_research_network"
            ),
        }