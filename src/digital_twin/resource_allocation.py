
"""
Resource allocation and network performance
evaluation for RAN-GPT.
"""

from dataclasses import dataclass

import numpy as np

from src.digital_twin.resource_demand import (
    ResourceDemandResult
)


SUPPORTED_POLICIES = (
    "proportional",
    "max_min",
    "max_throughput"
)


def jain_fairness(values: np.ndarray) -> float:

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "Fairness inputs must be finite."
        )

    if np.any(values < 0):
        raise ValueError(
            "Fairness inputs cannot be negative."
        )

    if values.size == 0:
        return 1.0

    denominator = (
        values.size
        * np.sum(values ** 2)
    )

    if denominator == 0:
        return 1.0

    return float(
        np.sum(values) ** 2 / denominator
    )


def allocate_proportional(
    requirements: np.ndarray,
    capacity: float
) -> np.ndarray:

    total_required = requirements.sum()

    if total_required <= capacity:
        return requirements.copy()

    return requirements * (
        capacity / total_required
    )


def allocate_max_min(
    requirements: np.ndarray,
    capacity: float
) -> np.ndarray:

    if requirements.sum() <= capacity:
        return requirements.copy()

    allocation = np.zeros_like(
        requirements
    )

    remaining_capacity = float(capacity)

    order = np.argsort(
        requirements,
        kind="stable"
    )

    for position, index in enumerate(order):

        remaining_users = (
            len(order) - position
        )

        equal_share = (
            remaining_capacity
            / remaining_users
        )

        allocated = min(
            requirements[index],
            equal_share
        )

        allocation[index] = allocated

        remaining_capacity = max(
            0.0,
            remaining_capacity - allocated
        )

    return allocation


def allocate_max_throughput(
    requirements: np.ndarray,
    rates: np.ndarray,
    capacity: float
) -> np.ndarray:

    if requirements.sum() <= capacity:
        return requirements.copy()

    allocation = np.zeros_like(
        requirements
    )

    remaining_capacity = float(capacity)

    order = np.argsort(
        -rates,
        kind="stable"
    )

    for index in order:

        allocated = min(
            requirements[index],
            remaining_capacity
        )

        allocation[index] = allocated

        remaining_capacity = max(
            0.0,
            remaining_capacity - allocated
        )

        if remaining_capacity <= 0:
            break

    return allocation


@dataclass(frozen=True)
class AllocationResult:

    user_ids: tuple[str, ...]
    station_ids: tuple[str, ...]

    policy: str

    serving_station_indices: np.ndarray

    user_demand_mbps: np.ndarray

    allocated_prbs: np.ndarray

    throughput_mbps: np.ndarray

    unmet_demand_mbps: np.ndarray

    satisfaction_ratio: np.ndarray

    active_users: np.ndarray
    satisfied_users: np.ndarray

    allocated_prbs_per_station: np.ndarray

    throughput_per_station_mbps: np.ndarray

    unmet_demand_per_station_mbps: np.ndarray

    utilization_per_station: np.ndarray

    @property
    def total_throughput_mbps(self) -> float:

        return float(
            self.throughput_mbps.sum()
        )

    @property
    def total_unmet_demand_mbps(self) -> float:

        return float(
            self.unmet_demand_mbps.sum()
        )

    @property
    def total_demand_mbps(self) -> float:

        return float(
            self.user_demand_mbps.sum()
        )

    @property
    def traffic_satisfaction(self) -> float:

        if self.total_demand_mbps == 0:
            return 1.0

        return (
            self.total_throughput_mbps
            / self.total_demand_mbps
        )

    @property
    def num_active_users(self) -> int:

        return int(
            np.count_nonzero(self.active_users)
        )

    @property
    def num_satisfied_users(self) -> int:

        return int(
            np.count_nonzero(self.satisfied_users)
        )

    @property
    def user_satisfaction(self) -> float:

        if self.num_active_users == 0:
            return 1.0

        return (
            self.num_satisfied_users
            / self.num_active_users
        )

    @property
    def fifth_percentile_throughput_mbps(self) -> float:

        active_throughput = (
            self.throughput_mbps[self.active_users]
        )

        if active_throughput.size == 0:
            return 0.0

        return float(
            np.percentile(active_throughput, 5)
        )

    @property
    def throughput_fairness(self) -> float:

        return jain_fairness(
            self.throughput_mbps[self.active_users]
        )

    @property
    def satisfaction_fairness(self) -> float:

        return jain_fairness(
            self.satisfaction_ratio[self.active_users]
        )


def allocate_resources(
    resources: ResourceDemandResult,
    policy: str = "proportional"
) -> AllocationResult:

    if policy not in SUPPORTED_POLICIES:

        raise ValueError(
            f"Unsupported allocation policy: {policy}"
        )

    requirements = (
        resources.required_prbs_fractional
    )

    rates = resources.rate_per_prb_mbps

    demand = resources.user_demand_mbps

    serving = resources.serving_station_indices

    capacity = resources.available_prbs_per_station

    num_stations = resources.num_stations

    allocation = np.zeros_like(
        requirements,
        dtype=np.float64
    )

    # Allocate resources independently per cell

    for station_index in range(num_stations):

        user_indices = np.flatnonzero(
            serving == station_index
        )

        if user_indices.size == 0:
            continue

        cell_requirements = requirements[
            user_indices
        ]

        cell_rates = rates[
            user_indices
        ]

        cell_capacity = float(
            capacity[station_index]
        )

        if policy == "proportional":

            cell_allocation = allocate_proportional(
                cell_requirements,
                cell_capacity
            )

        elif policy == "max_min":

            cell_allocation = allocate_max_min(
                cell_requirements,
                cell_capacity
            )

        else:

            cell_allocation = allocate_max_throughput(
                cell_requirements,
                cell_rates,
                cell_capacity
            )

        allocation[user_indices] = cell_allocation

    # Delivered throughput

    throughput = np.minimum(
        allocation * rates,
        demand
    )

    unmet_demand = np.maximum(
        demand - throughput,
        0.0
    )

    # Active user satisfaction

    active_users = demand > 0

    satisfaction_ratio = np.ones_like(
        demand,
        dtype=np.float64
    )

    np.divide(
        throughput,
        demand,
        out=satisfaction_ratio,
        where=active_users
    )

    satisfied_users = (
        active_users
        & (satisfaction_ratio >= 1.0 - 1e-9)
    )

    # Aggregate performance per cell

    allocated_per_station = np.bincount(
        serving,
        weights=allocation,
        minlength=num_stations
    )

    throughput_per_station = np.bincount(
        serving,
        weights=throughput,
        minlength=num_stations
    )

    unmet_per_station = np.bincount(
        serving,
        weights=unmet_demand,
        minlength=num_stations
    )

    utilization = (
        allocated_per_station / capacity
    )

    return AllocationResult(

        user_ids=resources.user_ids,

        station_ids=resources.station_ids,

        policy=policy,

        serving_station_indices=serving.copy(),

        user_demand_mbps=demand.copy(),

        allocated_prbs=allocation,

        throughput_mbps=throughput,

        unmet_demand_mbps=unmet_demand,

        satisfaction_ratio=satisfaction_ratio,

        active_users=active_users,

        satisfied_users=satisfied_users,

        allocated_prbs_per_station=(
            allocated_per_station
        ),

        throughput_per_station_mbps=(
            throughput_per_station
        ),

        unmet_demand_per_station_mbps=(
            unmet_per_station
        ),

        utilization_per_station=utilization
    )
