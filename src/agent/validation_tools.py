import math
import time

from src.agent.robust_tools import (
    RobustEngineeringTools,
)


class ValidatedEngineeringTools(
    RobustEngineeringTools
):
    """
    Deterministic validation of hypothetical
    RAN infrastructure recommendations.
    """

    def validate_recommendation(
        self,
        timestamp: str,
        small_cell_ids: list[str],
        max_deployments: int = 3,
        min_traffic_satisfaction_percent: float = 0.0,
        min_user_satisfaction_percent: float = 0.0,
        max_offered_load_percent: float | None = None,
        require_improvement: bool = True,
        require_no_overloaded_cells: bool = False,
        forecasting_model: str = "xgboost",
        propagation_model: str = "sionna",
        allocation_policy: str = "proportional",
        small_cell_bias_db: float = 0.0,
    ) -> dict:
        """
        Independently validate a proposed deployment
        against infrastructure and performance constraints.

        Args:
            timestamp: Forecast target timestamp.

            small_cell_ids: Proposed small-cell sites.

            max_deployments: Maximum permitted number
                of additional cells, between 0 and 3.

            min_traffic_satisfaction_percent:
                Minimum percentage of traffic served.

            min_user_satisfaction_percent:
                Minimum percentage of active users
                whose demand must be fully served.

            max_offered_load_percent:
                Maximum permitted cell offered load.
                None disables this constraint.

            require_improvement:
                Require lower unmet demand than baseline.

            require_no_overloaded_cells:
                Require every cell to have offered
                load at or below 100 percent.

            forecasting_model: xgboost or persistence.

            propagation_model: sionna or analytical.

            allocation_policy: proportional, max_min,
                or max_throughput.

            small_cell_bias_db:
                Small-cell association bias in dB.

        Returns:
            Structural validity, operational feasibility,
            individual constraint checks, and independently
            calculated network performance.
        """

        start = time.perf_counter()

        # Validate operator constraint definitions.

        if (
            isinstance(max_deployments, bool)
            or not isinstance(max_deployments, int)
            or not 0 <= max_deployments <= 3
        ):
            raise ValueError(
                "max_deployments must be an "
                "integer between 0 and 3."
            )

        percentage_constraints = {
            "min_traffic_satisfaction_percent":
                min_traffic_satisfaction_percent,

            "min_user_satisfaction_percent":
                min_user_satisfaction_percent,
        }

        for name, value in percentage_constraints.items():

            if (
                not math.isfinite(value)
                or not 0 <= value <= 100
            ):
                raise ValueError(
                    f"{name} must be between 0 and 100."
                )

        if max_offered_load_percent is not None:

            if (
                not math.isfinite(
                    max_offered_load_percent
                )
                or max_offered_load_percent <= 0
            ):
                raise ValueError(
                    "Maximum offered load must "
                    "be positive."
                )

        if not isinstance(require_improvement, bool):
            raise ValueError(
                "require_improvement must be boolean."
            )

        if not isinstance(
            require_no_overloaded_cells, bool
        ):
            raise ValueError(
                "require_no_overloaded_cells "
                "must be boolean."
            )

        # Store individual validation checks.

        structural_checks = []
        performance_checks = []

        def add_check(
            collection,
            name,
            passed,
            actual,
            required,
        ):

            collection.append(
                {
                    "constraint": name,
                    "passed": bool(passed),
                    "actual": actual,
                    "required": required,
                }
            )

        # Validate proposed candidate IDs.

        valid_list = (
            isinstance(small_cell_ids, list)
            and all(
                isinstance(site, str)
                for site in small_cell_ids
            )
        )

        add_check(
            structural_checks,
            "valid_candidate_list",
            valid_list,
            type(small_cell_ids).__name__,
            "list of candidate ID strings",
        )

        if valid_list:

            unique_sites = (
                len(set(small_cell_ids))
                == len(small_cell_ids)
            )

            valid_candidates = set(
                self.cache.small_station_ids
            )

            invalid_candidates = sorted(
                set(small_cell_ids)
                - valid_candidates
            )

            add_check(
                structural_checks,
                "unique_candidate_sites",
                unique_sites,
                len(set(small_cell_ids)),
                len(small_cell_ids),
            )

            add_check(
                structural_checks,
                "valid_candidate_sites",
                not invalid_candidates,
                invalid_candidates,
                "no invalid candidate IDs",
            )

            add_check(
                structural_checks,
                "deployment_budget",
                len(small_cell_ids)
                <= max_deployments,
                len(small_cell_ids),
                max_deployments,
            )

        structural_valid = all(
            check["passed"]
            for check in structural_checks
        )

        # Reject invalid infrastructure before
        # performing any digital twin simulation.

        if not structural_valid:

            return {
                "validation_status":
                    "rejected_structural",

                "structurally_valid": False,

                "operationally_feasible": None,

                "approved": False,

                "structural_checks":
                    structural_checks,

                "performance_checks": [],

                "failed_constraints": [
                    check["constraint"]
                    for check in structural_checks
                    if not check["passed"]
                ],

                "num_simulations": 0,

                "simulation_only": True,

                "runtime_seconds": round(
                    time.perf_counter() - start,
                    6,
                ),
            }

        # Independently simulate the recommendation.

        comparison = self.simulate_deployment(
            timestamp=timestamp,
            small_cell_ids=small_cell_ids,
            forecasting_model=forecasting_model,
            propagation_model=propagation_model,
            allocation_policy=allocation_policy,
            small_cell_bias_db=small_cell_bias_db,
        )

        baseline = comparison["baseline"]
        proposed = comparison["proposed"]
        improvements = comparison["improvements"]

        # Numerical convergence.

        add_check(
            performance_checks,
            "simulation_convergence",
            baseline["converged"]
            and proposed["converged"],
            proposed["converged"],
            True,
        )

        # Minimum traffic satisfaction.

        actual_traffic_satisfaction = proposed[
            "traffic_satisfaction_percent"
        ]

        add_check(
            performance_checks,
            "minimum_traffic_satisfaction",
            actual_traffic_satisfaction
            >= min_traffic_satisfaction_percent,
            actual_traffic_satisfaction,
            min_traffic_satisfaction_percent,
        )

        # Minimum user satisfaction.

        actual_user_satisfaction = proposed[
            "user_satisfaction_percent"
        ]

        add_check(
            performance_checks,
            "minimum_user_satisfaction",
            actual_user_satisfaction
            >= min_user_satisfaction_percent,
            actual_user_satisfaction,
            min_user_satisfaction_percent,
        )

        # Maximum offered load.

        if max_offered_load_percent is not None:

            actual_max_load = proposed[
                "maximum_offered_load_percent"
            ]

            add_check(
                performance_checks,
                "maximum_offered_load",
                actual_max_load
                <= max_offered_load_percent,
                actual_max_load,
                max_offered_load_percent,
            )

        # Improvement over the baseline.

        if require_improvement:

            reduction = improvements[
                "unmet_demand_reduction_mbps"
            ]

            add_check(
                performance_checks,
                "positive_unmet_demand_reduction",
                reduction > 1e-8,
                reduction,
                "greater than 0 Mbps",
            )

        # Optional congestion elimination.

        if require_no_overloaded_cells:

            num_overloaded = proposed[
                "num_overloaded_cells"
            ]

            add_check(
                performance_checks,
                "no_overloaded_cells",
                num_overloaded == 0,
                num_overloaded,
                0,
            )

        operationally_feasible = all(
            check["passed"]
            for check in performance_checks
        )

        failed_constraints = [
            check["constraint"]
            for check in performance_checks
            if not check["passed"]
        ]

        approved = (
            structural_valid
            and operationally_feasible
        )

        return {
            "timestamp": comparison["timestamp"],

            "validation_status": (
                "approved"
                if approved
                else "rejected_performance"
            ),

            "structurally_valid": structural_valid,

            "operationally_feasible":
                operationally_feasible,

            "approved": approved,

            "proposed_small_cells":
                proposed["deployed_small_cells"],

            "structural_checks":
                structural_checks,

            "performance_checks":
                performance_checks,

            "failed_constraints":
                failed_constraints,

            "num_constraints_checked": (
                len(structural_checks)
                + len(performance_checks)
            ),

            "baseline": baseline,

            "proposed": proposed,

            "improvements": improvements,

            "forecasting_model":
                forecasting_model,

            "propagation_model":
                propagation_model,

            "allocation_policy":
                allocation_policy,

            "num_simulations": 2,

            "simulation_only": True,

            "human_authorization_required": True,

            "data_source":
                "synthetic_research_network",

            "runtime_seconds": round(
                time.perf_counter() - start,
                6,
            ),
        }