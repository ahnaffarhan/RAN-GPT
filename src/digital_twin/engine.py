
"""
Load-coupled RAN digital twin engine.

Combines cached propagation, association,
interference, traffic and resource allocation.
"""

from dataclasses import dataclass
from datetime import datetime
import time

import numpy as np

from src.config import NetworkConfig
from src.propagation.channel_cache import ChannelCache

from src.environment.traffic import (
    TrafficDemandResult,
    generate_traffic_demand
)

from src.digital_twin.received_power import (
    calculate_received_power
)

from src.digital_twin.association import (
    associate_users
)

from src.digital_twin.sinr import (
    calculate_sinr
)

from src.digital_twin.spectral_efficiency import (
    calculate_spectral_efficiency
)

from src.digital_twin.resource_demand import (
    ResourceDemandResult,
    calculate_resource_demand
)

from src.digital_twin.resource_allocation import (
    AllocationResult,
    allocate_resources
)


@dataclass(frozen=True)
class DigitalTwinResult:

    timestamp: datetime

    propagation_model: str

    deployed_small_cells: tuple[str, ...]

    allocation_policy: str

    load_coupling_enabled: bool

    traffic: TrafficDemandResult

    resources: ResourceDemandResult

    allocation: AllocationResult

    sinr_db: np.ndarray

    cell_activity: np.ndarray

    activity_history: np.ndarray

    residual_history: np.ndarray

    converged: bool

    iterations: int

    runtime_seconds: float

    @property
    def station_ids(self):

        return self.resources.station_ids

    @property
    def final_residual(self):

        return float(
            self.residual_history[-1]
        )

    @property
    def mean_sinr_db(self):

        return float(
            self.sinr_db.mean()
        )

    @property
    def median_sinr_db(self):

        return float(
            np.median(self.sinr_db)
        )

    @property
    def fifth_percentile_sinr_db(self):

        return float(
            np.percentile(self.sinr_db, 5)
        )

    def summary(self) -> dict:

        return {
            "timestamp": self.timestamp.isoformat(),

            "propagation_model":
                self.propagation_model,

            "deployed_small_cells":
                list(self.deployed_small_cells),

            "allocation_policy":
                self.allocation_policy,

            "load_coupling_enabled":
                self.load_coupling_enabled,

            "num_stations":
                self.resources.num_stations,

            "total_demand_mbps":
                self.traffic.total_demand_mbps,

            "total_throughput_mbps":
                self.allocation.total_throughput_mbps,

            "unmet_demand_mbps":
                self.allocation.total_unmet_demand_mbps,

            "traffic_satisfaction":
                self.allocation.traffic_satisfaction,

            "user_satisfaction":
                self.allocation.user_satisfaction,

            "satisfaction_fairness":
                self.allocation.satisfaction_fairness,

            "fifth_percentile_throughput_mbps":
                self.allocation.fifth_percentile_throughput_mbps,

            "overloaded_stations":
                list(self.resources.overloaded_station_ids),

            "resource_deficit_prbs":
                self.resources.total_resource_deficit,

            "mean_sinr_db":
                self.mean_sinr_db,

            "converged":
                self.converged,

            "iterations":
                self.iterations,

            "final_residual":
                self.final_residual,

            "runtime_seconds":
                self.runtime_seconds
        }


class RANDigitalTwin:

    def __init__(
        self,
        config: NetworkConfig,
        cache: ChannelCache
    ):

        self.config = config
        self.cache = cache

    def simulate(
        self,
        timestamp: datetime,
        deployed_small_cells=None,
        bias_db=None,
        demand_multiplier: float = 1.0,
        propagation_model: str = "sionna",
        allocation_policy: str = "proportional",
        load_coupling: bool = True,
        damping: float = 0.5,
        tolerance: float = 1e-4,
        max_iterations: int = 100,
        traffic: TrafficDemandResult | None = None
    ) -> DigitalTwinResult:

        start_time = time.perf_counter()

        # =====================================
        # 1. Validate simulation parameters
        # =====================================

        if not 0 < damping <= 1:
            raise ValueError(
                "Damping must be in (0, 1]."
            )

        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError(
                "Tolerance must be finite and positive."
            )

        if max_iterations < 1:
            raise ValueError(
                "At least one iteration is required."
            )

        deployed_small_cells = (
            []
            if deployed_small_cells is None
            else list(deployed_small_cells)
        )

        # =====================================
        # 2. Select active network infrastructure
        # =====================================

        active_ids = self.cache.get_active_station_ids(
            deployed_small_cells
        )

        num_stations = len(active_ids)

        # =====================================
        # 3. Received power and association
        # =====================================

        power = calculate_received_power(
            cache=self.cache,
            active_station_ids=active_ids,
            model=propagation_model
        )

        association = associate_users(
            power,
            bias_db=bias_db
        )

        # =====================================
        # 4. Generate or accept traffic demand
        # =====================================

        if traffic is None:

            traffic = generate_traffic_demand(
                cache=self.cache,
                config=self.config,
                timestamp=timestamp,
                demand_multiplier=demand_multiplier
            )

        else:

            if traffic.user_ids != self.cache.user_ids:
                raise ValueError(
                    "Traffic user IDs do not match."
                )

            if traffic.timestamp != timestamp:
                raise ValueError(
                    "Traffic timestamp does not match."
                )

            if demand_multiplier != 1.0:
                raise ValueError(
                    "Custom traffic must already include "
                    "any demand multiplier."
                )

        # =====================================
        # 5. Initialize cell activity
        # =====================================

        activity = np.ones(
            num_stations,
            dtype=np.float64
        )

        activity_history = []
        residual_history = []

        converged = False

        iteration_limit = (
            max_iterations
            if load_coupling
            else 1
        )

        # =====================================
        # 6. Iterative load-coupling calculation
        # =====================================

        for iteration in range(
            1, iteration_limit + 1
        ):

            activity_history.append(
                activity.copy()
            )

            # Calculate activity-dependent SINR

            sinr = calculate_sinr(
                received_power=power,
                association=association,
                config=self.config,
                cell_activity_factors=activity
            )

            # Convert SINR to achievable data rates

            efficiency = calculate_spectral_efficiency(
                sinr=sinr,
                config=self.config
            )

            # Calculate user and cell resource demand

            resources = calculate_resource_demand(
                cache=self.cache,
                traffic=traffic,
                spectral_efficiency=efficiency
            )

            # Allocate available resources

            allocation = allocate_resources(
                resources,
                policy=allocation_policy
            )

            # Estimated physical cell activity

            target_activity = np.clip(
                allocation.utilization_per_station,
                0.0,
                1.0
            )

            # Fixed-point convergence residual

            residual = float(
                np.max(
                    np.abs(
                        target_activity - activity
                    )
                )
            )

            residual_history.append(residual)

            # Full-buffer reference scenario

            if not load_coupling:
                break

            # Check convergence

            if residual <= tolerance:

                converged = True

                break

            # Do not update beyond the last
            # evaluated network state.

            if iteration == iteration_limit:
                break

            # Damped activity update

            activity = (
                (1.0 - damping) * activity
                + damping * target_activity
            )

            activity = np.clip(
                activity,
                0.0,
                1.0
            )

        # =====================================
        # 7. Return final evaluated network state
        # =====================================

        runtime = (
            time.perf_counter() - start_time
        )

        return DigitalTwinResult(

            timestamp=timestamp,

            propagation_model=propagation_model,

            deployed_small_cells=tuple(
                deployed_small_cells
            ),

            allocation_policy=allocation_policy,

            load_coupling_enabled=load_coupling,

            traffic=traffic,

            resources=resources,

            allocation=allocation,

            sinr_db=sinr.sinr_db.copy(),

            cell_activity=activity.copy(),

            activity_history=np.asarray(
                activity_history
            ),

            residual_history=np.asarray(
                residual_history
            ),

            converged=converged,

            iterations=iteration,

            runtime_seconds=runtime
        )
