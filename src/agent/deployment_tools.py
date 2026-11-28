import math

from src.agent.network_tools import (
    NetworkEngineeringTools,
)

from src.agent.deployment_report import (
    build_deployment_comparison,
)

from src.agent.congestion import (
    build_congestion_report,
)


class DeploymentEngineeringTools(
    NetworkEngineeringTools
):
    """
    Engineering tools for evaluating hypothetical
    RAN infrastructure deployments.
    """

    def simulate_deployment(
        self,
        timestamp: str,
        small_cell_ids: list[str],
        forecasting_model: str = "xgboost",
        propagation_model: str = "sionna",
        allocation_policy: str = "proportional",
        small_cell_bias_db: float = 0.0,
    ) -> dict:
        """
        Evaluate a hypothetical small-cell deployment
        against the existing macro-cell network.

        Args:
            timestamp: Forecast target timestamp in
                YYYY-MM-DD HH:MM:SS format.

            small_cell_ids: Candidate small-cell IDs,
                for example ["S1", "S6", "S13"].
                An empty list represents the baseline.

            forecasting_model: xgboost or persistence.

            propagation_model: sionna or analytical.

            allocation_policy: proportional, max_min,
                or max_throughput.

            small_cell_bias_db: Association bias applied
                to deployed small cells in decibels.
                Supported range is -12 to +12 dB.

        Returns:
            Baseline and proposed network performance,
            quantitative improvements, and congestion
            changes.
        """

        if not isinstance(small_cell_ids, list):
            raise ValueError(
                "small_cell_ids must be a list."
            )

        if any(
            not isinstance(site, str)
            for site in small_cell_ids
        ):
            raise ValueError(
                "All small-cell IDs must be strings."
            )

        if len(set(small_cell_ids)) != len(
            small_cell_ids
        ):
            raise ValueError(
                "Duplicate small-cell IDs are not allowed."
            )

        valid_candidates = set(
            self.cache.small_station_ids
        )

        invalid_candidates = (
            set(small_cell_ids) - valid_candidates
        )

        if invalid_candidates:
            raise ValueError(
                f"Invalid small-cell candidates: "
                f"{sorted(invalid_candidates)}. "
                f"Available candidates: "
                f"{list(self.cache.small_station_ids)}"
            )

        if (
            not math.isfinite(small_cell_bias_db)
            or not -12.0 <= small_cell_bias_db <= 12.0
        ):
            raise ValueError(
                "Small-cell bias must be between "
                "-12 and +12 dB."
            )

        # Preserve a deterministic candidate order.
        selected_sites = set(small_cell_ids)

        deployed_sites = [
            site
            for site in self.cache.small_station_ids
            if site in selected_sites
        ]

        # Build traffic once so both simulations
        # receive exactly the same demand.
        traffic = self._build_forecast_traffic(
            timestamp=timestamp,
            model=forecasting_model,
        )

        baseline = self.twin.simulate(
            timestamp=traffic.timestamp,
            traffic=traffic,
            propagation_model=propagation_model,
            allocation_policy=allocation_policy,
            load_coupling=True,
        )

        bias = {
            site: small_cell_bias_db
            for site in deployed_sites
        }

        proposed = self.twin.simulate(
            timestamp=traffic.timestamp,
            traffic=traffic,
            deployed_small_cells=deployed_sites,
            bias_db=bias,
            propagation_model=propagation_model,
            allocation_policy=allocation_policy,
            load_coupling=True,
        )

        comparison = build_deployment_comparison(
            baseline=baseline,
            proposed=proposed,
        )

        proposed_congestion = build_congestion_report(
            proposed
        )

        # Compact cell-level output for the LLM.
        comparison["proposed_cell_loads"] = [
            {
                "station_id": cell["station_id"],
                "offered_load_percent": (
                    cell["offered_load_percent"]
                ),
                "resource_deficit_prbs": (
                    cell["resource_deficit_prbs"]
                ),
                "associated_users": (
                    cell["associated_users"]
                ),
                "congestion_status": (
                    cell["congestion_status"]
                ),
            }
            for cell in proposed_congestion[
                "cells_ranked_by_congestion"
            ]
        ]

        comparison["forecasting_model"] = (
            forecasting_model
        )

        comparison["forecast_mode"] = (
            "held_out_prediction_replay"
        )

        comparison["demand_reconstruction"] = (
            "historical_mean"
        )

        comparison["small_cell_bias_db"] = (
            small_cell_bias_db
        )

        comparison["num_simulations"] = 2

        comparison["simulation_only"] = True

        comparison["data_source"] = (
            "synthetic_research_network"
        )

        return comparison