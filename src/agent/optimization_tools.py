import math
import time

from src.agent.deployment_tools import (
    DeploymentEngineeringTools,
)

from src.optimization.exhaustive import (
    exhaustive_search,
)

from src.optimization.greedy import (
    greedy_search,
)

from src.optimization.deployment import (
    count_deployment_scenarios,
)


class OptimizationEngineeringTools(
    DeploymentEngineeringTools
):
    """
    Engineering tools for automated RAN capacity
    planning and infrastructure optimization.
    """

    def optimize_deployment(
        self,
        timestamp: str,
        max_deployments: int = 3,
        strategy: str = "greedy",
        forecasting_model: str = "xgboost",
        propagation_model: str = "sionna",
        allocation_policy: str = "proportional",
        small_cell_bias_db: float = 0.0,
    ) -> dict:
        """
        Find a small-cell deployment that minimizes
        predicted unmet traffic demand.

        Args:
            timestamp: Forecast target timestamp in
                YYYY-MM-DD HH:MM:SS format.

            max_deployments: Maximum number of small
                cells allowed. Must be between 0 and 3.

            strategy: greedy for fast approximate search,
                or exhaustive for complete enumeration.

            forecasting_model: xgboost or persistence.

            propagation_model: sionna or analytical.

            allocation_policy: proportional, max_min,
                or max_throughput.

            small_cell_bias_db: Association bias for
                deployed small cells, from -12 to +12 dB.

        Returns:
            Recommended deployment, search statistics,
            baseline performance, optimized performance,
            and quantitative improvements.
        """

        start = time.perf_counter()

        # Validate infrastructure budget.
        if (
            isinstance(max_deployments, bool)
            or not isinstance(max_deployments, int)
        ):
            raise ValueError(
                "max_deployments must be an integer."
            )

        if not 0 <= max_deployments <= 3:
            raise ValueError(
                "Supported deployment budget is 0 to 3."
            )

        if strategy not in {"greedy", "exhaustive"}:
            raise ValueError(
                "Strategy must be greedy or exhaustive."
            )

        if forecasting_model not in {
            "xgboost", "persistence"
        }:
            raise ValueError(
                "Unsupported forecasting model."
            )

        if propagation_model not in {
            "sionna", "analytical"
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

        # Retrieve forecast and reconstruct user demand.
        traffic = self._build_forecast_traffic(
            timestamp=timestamp,
            model=forecasting_model,
        )

        candidate_ids = list(
            self.cache.small_station_ids
        )

        total_possible_configurations = (
            count_deployment_scenarios(
                num_candidates=len(candidate_ids),
                max_deployments=max_deployments,
                include_baseline=True,
            )
        )

        search_start = time.perf_counter()

        # Select optimization algorithm.
        if strategy == "exhaustive":

            search = exhaustive_search(
                twin=self.twin,
                traffic=traffic,
                candidate_ids=candidate_ids,
                max_deployments=max_deployments,
                propagation_model=propagation_model,
                allocation_policy=allocation_policy,
                small_cell_bias_db=small_cell_bias_db,
                verbose=False,
            )

            best = search.best

            stopping_reason = (
                "complete_enumeration"
            )

        else:

            search = greedy_search(
                twin=self.twin,
                traffic=traffic,
                candidate_ids=candidate_ids,
                max_deployments=max_deployments,
                propagation_model=propagation_model,
                allocation_policy=allocation_policy,
                small_cell_bias_db=small_cell_bias_db,
                verbose=False,
            )

            best = search.best

            stopping_reason = (
                search.stopping_reason
            )

        search_runtime = (
            time.perf_counter() - search_start
        )

        if not best.converged:
            raise RuntimeError(
                "Selected deployment did not converge."
            )

        selected_sites = list(
            best.scenario.small_cell_ids
        )

        if len(selected_sites) > max_deployments:
            raise RuntimeError(
                "Optimization violated deployment budget."
            )

        if not set(selected_sites).issubset(
            candidate_ids
        ):
            raise RuntimeError(
                "Optimization selected invalid sites."
            )

        # Independently re-evaluate the selected deployment.
        comparison = self.simulate_deployment(
            timestamp=timestamp,
            small_cell_ids=selected_sites,
            forecasting_model=forecasting_model,
            propagation_model=propagation_model,
            allocation_policy=allocation_policy,
            small_cell_bias_db=small_cell_bias_db,
        )

        verified_unmet_demand = comparison[
            "proposed"
        ]["unmet_demand_mbps"]

        if not math.isclose(
            verified_unmet_demand,
            best.unmet_demand_mbps,
            rel_tol=0.0,
            abs_tol=0.001,
        ):
            raise RuntimeError(
                "Independent deployment verification "
                "does not match optimization result."
            )

        num_evaluations = int(
            search.num_evaluations
        )

        num_failed = int(
            search.num_failed_evaluations
        )

        evaluated_fraction = (
            num_evaluations
            / total_possible_configurations
        )

        # Retrieve geographical coordinates.
        selected_site_details = []

        for site in selected_sites:

            index = self.cache.station_ids.index(
                site
            )

            position = (
                self.cache.station_positions[index]
            )

            selected_site_details.append(
                {
                    "station_id": site,
                    "x_m": round(
                        float(position[0]), 4
                    ),
                    "y_m": round(
                        float(position[1]), 4
                    ),
                    "height_m": round(
                        float(position[2]), 4
                    ),
                }
            )

        return {
            "timestamp": traffic.timestamp.isoformat(),

            "optimization_objective": (
                "minimize_unmet_demand"
            ),

            "strategy": strategy,

            "forecasting_model": forecasting_model,

            "propagation_model": propagation_model,

            "allocation_policy": allocation_policy,

            "small_cell_bias_db": small_cell_bias_db,

            "recommendation": {
                "selected_small_cells": selected_sites,

                "num_selected_small_cells": len(
                    selected_sites
                ),

                "selected_site_details": (
                    selected_site_details
                ),

                "maximum_allowed_deployments": (
                    max_deployments
                ),

                "unused_deployment_budget": (
                    max_deployments
                    - len(selected_sites)
                ),

                "budget_satisfied": True,

                "candidate_sites_valid": True,

                "independently_verified": True,
            },

            "search_statistics": {
                "total_candidate_sites": len(
                    candidate_ids
                ),

                "total_possible_configurations": (
                    total_possible_configurations
                ),

                "evaluated_configurations": (
                    num_evaluations
                ),

                "failed_evaluations": num_failed,

                "evaluated_search_space_percent": round(
                    evaluated_fraction * 100,
                    4,
                ),

                "simulation_reduction_percent": round(
                    (1.0 - evaluated_fraction) * 100,
                    4,
                ),

                "search_runtime_seconds": round(
                    search_runtime,
                    6,
                ),

                "verification_simulations": 2,

                "total_simulations": (
                    num_evaluations + 2
                ),

                "stopping_reason": stopping_reason,

                "global_optimality_guaranteed": (
                    strategy == "exhaustive"
                    and num_failed == 0
                    and num_evaluations
                    == total_possible_configurations
                ),
            },

            "baseline": comparison["baseline"],

            "optimized": comparison["proposed"],

            "improvements": comparison[
                "improvements"
            ],

            "deployment_assessment": comparison[
                "deployment_assessment"
            ],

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