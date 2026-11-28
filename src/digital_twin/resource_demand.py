
"""
PRB demand estimation and cell congestion detection
for RAN-GPT.
"""

from dataclasses import dataclass

import numpy as np

from src.propagation.channel_cache import ChannelCache

from src.environment.traffic import TrafficDemandResult

from src.digital_twin.spectral_efficiency import (
    SpectralEfficiencyResult
)


@dataclass(frozen=True)
class ResourceDemandResult:

    user_ids: tuple[str, ...]
    station_ids: tuple[str, ...]

    serving_station_indices: np.ndarray

    user_demand_mbps: np.ndarray

    rate_per_prb_mbps: np.ndarray

    required_prbs_fractional: np.ndarray
    required_prbs_integer: np.ndarray

    available_prbs_per_station: np.ndarray

    demand_mbps_per_station: np.ndarray

    required_prbs_per_station: np.ndarray
    integer_prbs_per_station: np.ndarray

    offered_load: np.ndarray
    utilization: np.ndarray

    resource_deficit_prbs: np.ndarray

    overloaded: np.ndarray
    near_capacity: np.ndarray

    @property
    def num_users(self) -> int:

        return len(self.user_ids)

    @property
    def num_stations(self) -> int:

        return len(self.station_ids)

    @property
    def num_overloaded_stations(self) -> int:

        return int(
            np.count_nonzero(self.overloaded)
        )

    @property
    def overloaded_station_ids(self) -> tuple[str, ...]:

        return tuple(
            station_id
            for station_id, overloaded in zip(
                self.station_ids,
                self.overloaded
            )
            if overloaded
        )

    @property
    def total_demand_mbps(self) -> float:

        return float(
            self.user_demand_mbps.sum()
        )

    @property
    def total_required_prbs(self) -> float:

        return float(
            self.required_prbs_fractional.sum()
        )

    @property
    def total_available_prbs(self) -> int:

        return int(
            self.available_prbs_per_station.sum()
        )

    @property
    def total_resource_deficit(self) -> float:

        return float(
            self.resource_deficit_prbs.sum()
        )


def calculate_resource_demand(
    cache: ChannelCache,
    traffic: TrafficDemandResult,
    spectral_efficiency: SpectralEfficiencyResult,
    near_capacity_threshold: float = 0.85
) -> ResourceDemandResult:

    # =====================================
    # 1. Validate user ordering
    # =====================================

    if traffic.user_ids != spectral_efficiency.user_ids:

        raise ValueError(
            "Traffic and spectral efficiency "
            "user IDs do not match."
        )

    if traffic.user_ids != cache.user_ids:

        raise ValueError(
            "Traffic and cache user IDs do not match."
        )

    if not 0 < near_capacity_threshold < 1:

        raise ValueError(
            "Near-capacity threshold must "
            "be between zero and one."
        )

    demand = np.asarray(
        traffic.demand_mbps,
        dtype=np.float64
    )

    rates = np.asarray(
        spectral_efficiency.rate_per_prb_mbps,
        dtype=np.float64
    )

    serving_indices = (
        spectral_efficiency.serving_station_indices
    )

    num_users = len(traffic.user_ids)

    num_stations = len(
        spectral_efficiency.station_ids
    )

    if num_users == 0 or num_stations == 0:

        raise ValueError(
            "Users and stations cannot be empty."
        )

    if demand.shape != (num_users,):

        raise ValueError(
            "Invalid traffic demand dimensions."
        )

    if rates.shape != (num_users,):

        raise ValueError(
            "Invalid rate dimensions."
        )

    if serving_indices.shape != (num_users,):

        raise ValueError(
            "Invalid serving station dimensions."
        )

    if not np.issubdtype(
        serving_indices.dtype,
        np.integer
    ):

        raise ValueError(
            "Serving station indices must be integers."
        )

    if np.any(serving_indices < 0) or np.any(
        serving_indices >= num_stations
    ):

        raise ValueError(
            "Invalid serving station indices."
        )

    if not np.all(np.isfinite(demand)) or np.any(
        demand < 0
    ):

        raise ValueError(
            "Traffic demand must be finite "
            "and non-negative."
        )

    if not np.all(np.isfinite(rates)) or np.any(
        rates <= 0
    ):

        raise ValueError(
            "Rates must be finite and positive."
        )

    # =====================================
    # 2. Available resources
    # =====================================

    station_indices = cache.get_station_indices(
        spectral_efficiency.station_ids
    )

    available_prbs = (
        cache.station_num_prbs[station_indices]
    )

    if np.any(available_prbs <= 0):

        raise ValueError(
            "Available PRBs must be positive."
        )

    # =====================================
    # 3. User resource requirements
    # =====================================

    required_fractional = demand / rates

    if not np.all(np.isfinite(required_fractional)):

        raise ValueError(
            "Non-finite resource requirements."
        )

    required_integer = np.ceil(
        required_fractional
    ).astype(np.int64)

    # =====================================
    # 4. Aggregate traffic by serving cell
    # =====================================

    demand_per_station = np.bincount(
        serving_indices,
        weights=demand,
        minlength=num_stations
    )

    required_per_station = np.bincount(
        serving_indices,
        weights=required_fractional,
        minlength=num_stations
    )

    integer_per_station = np.bincount(
        serving_indices,
        weights=required_integer,
        minlength=num_stations
    )

    # =====================================
    # 5. Calculate cell load
    # =====================================

    offered_load = (
        required_per_station / available_prbs
    )

    utilization = np.minimum(
        offered_load,
        1.0
    )

    # =====================================
    # 6. Detect resource deficits
    # =====================================

    resource_deficit = np.maximum(
        required_per_station - available_prbs,
        0.0
    )

    overloaded = offered_load > 1.0

    near_capacity = (
        (offered_load >= near_capacity_threshold)
        & (~overloaded)
    )

    return ResourceDemandResult(

        user_ids=traffic.user_ids,

        station_ids=(
            spectral_efficiency.station_ids
        ),

        serving_station_indices=(
            serving_indices.copy()
        ),

        user_demand_mbps=demand.copy(),

        rate_per_prb_mbps=rates.copy(),

        required_prbs_fractional=(
            required_fractional
        ),

        required_prbs_integer=(
            required_integer
        ),

        available_prbs_per_station=(
            available_prbs.copy()
        ),

        demand_mbps_per_station=(
            demand_per_station
        ),

        required_prbs_per_station=(
            required_per_station
        ),

        integer_prbs_per_station=(
            integer_per_station
        ),

        offered_load=offered_load,

        utilization=utilization,

        resource_deficit_prbs=resource_deficit,

        overloaded=overloaded,

        near_capacity=near_capacity
    )
