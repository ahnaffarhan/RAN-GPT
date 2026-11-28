from pathlib import Path

from src.config import load_config
from src.propagation.channel_cache import load_channel_cache
from src.digital_twin.engine import RANDigitalTwin

from datetime import datetime

import numpy as np
import pandas as pd

from src.forecasting.demand_reconstruction import (
    load_user_traffic_history,
    reconstruct_user_demand,
)
class EngineeringTools:
    """
    Engineering interface between the LLM agent
    and the RAN-GPT simulation pipeline.

    All numerical results are produced by deterministic
    engineering functions rather than the language model.
    """

    def __init__(
        self,
        config_path: str = "configs/network.yaml",
        cache_dir: str = "data/processed/channel_cache",
        predictions_path: str = (
            "results/forecasting/test_predictions.csv"
        ),
        traffic_history_path: str = (
            "data/synthetic/traffic/user_traffic_history.npz"
        ),
    ):

        self.config = load_config(config_path)

        self.cache = load_channel_cache(
            cache_dir=Path(cache_dir),
            config=self.config,
        )

        self.twin = RANDigitalTwin(
            config=self.config,
            cache=self.cache,
        )

        # Load previously generated XGBoost predictions.
        self.predictions = pd.read_csv(
            predictions_path,
            parse_dates=["timestamp"],
        )

        required_columns = {
            "timestamp",
            "zone",
            "xgboost_mbps",
            "persistence_mbps",
        }

        missing_columns = (
            required_columns
            - set(self.predictions.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Missing prediction columns: "
                f"{missing_columns}"
            )

        if self.predictions.duplicated(
            subset=["timestamp", "zone"]
        ).any():
            raise ValueError(
                "Duplicate timestamp-zone predictions."
            )

        # Load historical user-level traffic.
        self.traffic_history = load_user_traffic_history(
            traffic_history_path
        )

        if (
            self.traffic_history.user_ids
            != self.cache.user_ids
        ):
            raise ValueError(
                "Traffic history and channel cache "
                "contain different user IDs."
            )

        self.forecast_start = (
            self.predictions["timestamp"].min()
        )

        self.forecast_end = (
            self.predictions["timestamp"].max()
        )

    def get_network_overview(self) -> dict:
        """
        Return the network topology, radio configuration,
        active macro cells and candidate small-cell sites.

        This tool should be used when the network operator
        requests information about the available network
        infrastructure or deployment options.
        """

        macro_cells = []
        candidate_small_cells = []

        for index, station_id in enumerate(
            self.cache.station_ids
        ):

            position = self.cache.station_positions[index]

            station = {
                "station_id": str(station_id),
                "x_m": float(position[0]),
                "y_m": float(position[1]),
                "height_m": float(position[2]),
                "transmit_power_dbm": float(
                    self.cache.station_transmit_power_dbm[index]
                ),
                "num_prbs": int(
                    self.cache.station_num_prbs[index]
                ),
            }

            station_type = str(
                self.cache.station_types[index]
            )

            if station_type == "macro":
                macro_cells.append(station)

            elif station_type == "small":
                candidate_small_cells.append(station)

        radio = self.config.radio

        zones = {}

        for zone in self.cache.user_zones:

            zone_name = str(zone)

            zones[zone_name] = (
                zones.get(zone_name, 0) + 1
            )

        return {
            "network_name": self.config.simulation.name,

            "area": {
                "width_m": self.config.area.width_m,
                "height_m": self.config.area.height_m,
                "area_km2": (
                    self.config.area.width_m
                    * self.config.area.height_m
                    / 1e6
                ),
            },

            "radio_configuration": {
                "carrier_frequency_ghz": (
                    radio.carrier_frequency_hz / 1e9
                ),
                "bandwidth_mhz": (
                    radio.bandwidth_hz / 1e6
                ),
                "subcarrier_spacing_khz": (
                    radio.subcarrier_spacing_hz / 1e3
                ),
                "prb_bandwidth_khz": (
                    radio.prb_bandwidth_hz / 1e3
                ),
                "prbs_per_cell": radio.num_prbs,
            },

            "population": {
                "total_users": self.cache.num_users,
                "users_per_zone": zones,
            },

            "infrastructure": {
                "active_macro_cells": len(macro_cells),
                "candidate_small_cells": len(
                    candidate_small_cells
                ),
                "baseline_total_prbs": sum(
                    cell["num_prbs"]
                    for cell in macro_cells
                ),
                "macro_cells": macro_cells,
                "small_cell_candidates": (
                    candidate_small_cells
                ),
            },

            "propagation": {
                "available_models": [
                    "analytical",
                    "sionna",
                ],
                "cached_radio_links": (
                    self.cache.num_links
                ),
            },

            "data_source": "synthetic_research_network",
        }
    def forecast_traffic(
            self,
            timestamp: str,
            model: str = "xgboost",
        ) -> dict:
            """
            Retrieve a previously generated one-step-ahead
            traffic forecast for the requested timestamp.

            Args:
                timestamp: Forecast target date and time in
                    YYYY-MM-DD HH:MM:SS format. Must be within
                    the available held-out forecast period
                    and aligned to a 15-minute interval.
                model: Forecasting model, either xgboost
                    or persistence.
            """

            supported_models = {
                "xgboost": "xgboost_mbps",
                "persistence": "persistence_mbps",
            }

            if model not in supported_models:
                raise ValueError(
                    f"Unsupported forecasting model: {model}"
                )

            target_time = pd.Timestamp(timestamp)

            if pd.isna(target_time):
                raise ValueError("Invalid timestamp.")

            if target_time.tzinfo is not None:
                raise ValueError(
                    "Use a timezone-naive simulation timestamp."
                )

            if (
                target_time.minute % 15 != 0
                or target_time.second != 0
                or target_time.microsecond != 0
                or target_time.nanosecond != 0
            ):
                raise ValueError(
                    "Timestamp must align with "
                    "a 15-minute interval."
                )

            if not (
                self.forecast_start
                <= target_time
                <= self.forecast_end
            ):
                raise ValueError(
                    f"Forecast unavailable for {timestamp}. "
                    f"Available period: "
                    f"{self.forecast_start} to "
                    f"{self.forecast_end}."
                )

            rows = self.predictions.loc[
                self.predictions["timestamp"] == target_time
            ]

            if rows.empty:
                raise ValueError(
                    f"No forecast found for {timestamp}."
                )

            prediction_column = supported_models[model]

            zone_predictions = {
                str(row["zone"]): float(
                    row[prediction_column]
                )
                for _, row in rows.iterrows()
            }

            expected_zones = set(
                self.traffic_history.zones
            )

            if set(zone_predictions) != expected_zones:
                raise ValueError(
                    "Forecast does not contain all zones."
                )

            values = np.array(
                list(zone_predictions.values())
            )

            if (
                not np.all(np.isfinite(values))
                or np.any(values < 0)
            ):
                raise ValueError(
                    "Invalid predicted traffic demand."
                )

            total_demand = float(values.sum())

            ranked_zones = sorted(
                zone_predictions.items(),
                key=lambda item: item[1],
                reverse=True,
            )

            return {
                "timestamp": target_time.isoformat(),
                "forecasting_model": model,
                "forecast_horizon_minutes": 15,
                "forecast_mode": "held_out_prediction_replay",
                "total_predicted_demand_mbps": round(
                    total_demand, 4
                ),
                "predicted_demand_per_zone_mbps": {
                    zone: round(demand, 4)
                    for zone, demand in ranked_zones
                },
                "highest_demand_zone": ranked_zones[0][0],
                "highest_zone_demand_mbps": round(
                    ranked_zones[0][1], 4
                ),
                "num_zones": len(zone_predictions),
                "available_forecast_period": {
                    "start": self.forecast_start.isoformat(),
                    "end": self.forecast_end.isoformat(),
                },
                "data_source": "synthetic_held_out_traffic",
            }
        
    def _build_forecast_traffic(
            self,
            timestamp: str,
            model: str = "xgboost",
        ):
            """
            Internal helper that reconstructs user-level
            demand from zone-level forecasts.

            Returns a TrafficDemandResult suitable for
            the digital twin and optimization engines.
            """

            forecast = self.forecast_traffic(
                timestamp=timestamp,
                model=model,
            )

            target_time = datetime.fromisoformat(
                forecast["timestamp"]
            )

            prediction_column = {
                "xgboost": "xgboost_mbps",
                "persistence": "persistence_mbps",
            }[model]

            rows = self.predictions.loc[
                self.predictions["timestamp"]
                == pd.Timestamp(target_time)
            ]

            # Preserve full numerical precision internally.
            zone_predictions = {
                str(row["zone"]): float(
                    row[prediction_column]
                )
                for _, row in rows.iterrows()
            }

            reconstruction = reconstruct_user_demand(
                history=self.traffic_history,
                timestamp=target_time,
                predicted_zone_demand_mbps=zone_predictions,
            )

            return reconstruction.to_traffic_demand()