from src.agent.tools import EngineeringTools

from src.agent.congestion import (
    build_congestion_report,
)


class NetworkEngineeringTools(EngineeringTools):
    """
    Extended engineering tools for network analysis
    and capacity planning.
    """

    def analyze_congestion(
        self,
        timestamp: str,
        forecasting_model: str = "xgboost",
        propagation_model: str = "sionna",
        allocation_policy: str = "proportional",
    ) -> dict:
        """
        Analyze predicted congestion in the existing
        macro-cell network before capacity upgrades.

        Args:
            timestamp: Forecast target date and time
                in YYYY-MM-DD HH:MM:SS format.

            forecasting_model: xgboost or persistence.

            propagation_model: sionna or analytical.

            allocation_policy: proportional, max_min,
                or max_throughput.

        Returns:
            Network-level congestion metrics and
            individual cells ranked by offered load.
        """

        traffic = self._build_forecast_traffic(
            timestamp=timestamp,
            model=forecasting_model,
        )

        simulation = self.twin.simulate(
            timestamp=traffic.timestamp,
            traffic=traffic,
            propagation_model=propagation_model,
            allocation_policy=allocation_policy,
            load_coupling=True,
        )

        report = build_congestion_report(
            simulation
        )

        report["forecasting_model"] = (
            forecasting_model
        )

        report["forecast_mode"] = (
            "held_out_prediction_replay"
        )

        report["demand_reconstruction"] = (
            "historical_mean"
        )

        report["data_source"] = (
            "synthetic_research_network"
        )

        return report