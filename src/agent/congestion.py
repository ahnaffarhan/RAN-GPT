import numpy as np

from src.digital_twin.engine import DigitalTwinResult


def classify_congestion(offered_load: float) -> str:
    """
    Classify cell congestion using its offered load.

    Thresholds are engineering heuristics rather
    than standardized 3GPP congestion categories.
    """

    if offered_load >= 2.0:
        return "critical"

    if offered_load > 1.0:
        return "overloaded"

    if offered_load >= 0.85:
        return "near_capacity"

    return "normal"


def build_congestion_report(
    simulation: DigitalTwinResult,
) -> dict:
    """
    Convert a digital twin simulation into a
    structured, JSON-serializable congestion report.
    """

    if not simulation.converged:
        raise RuntimeError(
            "Cannot produce a reliable congestion report "
            "from a non-converged simulation."
        )

    resources = simulation.resources
    allocation = simulation.allocation

    cells = []

    for index, station_id in enumerate(
        simulation.station_ids
    ):

        user_mask = (
            resources.serving_station_indices == index
        )

        active_mask = (
            user_mask & allocation.active_users
        )

        satisfied_mask = (
            user_mask & allocation.satisfied_users
        )

        num_users = int(np.sum(user_mask))

        num_active_users = int(
            np.sum(active_mask)
        )

        num_satisfied_users = int(
            np.sum(satisfied_mask)
        )

        offered_load = float(
            resources.offered_load[index]
        )

        demand = float(
            resources.demand_mbps_per_station[index]
        )

        throughput = float(
            allocation.throughput_per_station_mbps[index]
        )

        unmet_demand = float(
            allocation.unmet_demand_per_station_mbps[index]
        )

        traffic_satisfaction = (
            throughput / demand
            if demand > 0
            else None
        )

        user_satisfaction = (
            num_satisfied_users / num_active_users
            if num_active_users > 0
            else None
        )

        median_sinr = (
            float(
                np.median(
                    simulation.sinr_db[active_mask]
                )
            )
            if num_active_users > 0
            else None
        )

        cells.append(
            {
                "station_id": station_id,

                "associated_users": num_users,

                "active_users": num_active_users,

                "satisfied_users": num_satisfied_users,

                "available_prbs": int(
                    resources.available_prbs_per_station[
                        index
                    ]
                ),

                "required_prbs": round(
                    float(
                        resources.required_prbs_per_station[
                            index
                        ]
                    ),
                    4,
                ),

                "resource_deficit_prbs": round(
                    float(
                        resources.resource_deficit_prbs[
                            index
                        ]
                    ),
                    4,
                ),

                "offered_load_percent": round(
                    offered_load * 100,
                    4,
                ),

                "utilization_percent": round(
                    float(
                        allocation.utilization_per_station[
                            index
                        ]
                    ) * 100,
                    4,
                ),

                "cell_activity_percent": round(
                    float(
                        simulation.cell_activity[index]
                    ) * 100,
                    4,
                ),

                "demand_mbps": round(demand, 4),

                "throughput_mbps": round(
                    throughput,
                    4,
                ),

                "unmet_demand_mbps": round(
                    unmet_demand,
                    4,
                ),

                "traffic_satisfaction_percent": (
                    round(
                        traffic_satisfaction * 100,
                        4,
                    )
                    if traffic_satisfaction is not None
                    else None
                ),

                "user_satisfaction_percent": (
                    round(
                        user_satisfaction * 100,
                        4,
                    )
                    if user_satisfaction is not None
                    else None
                ),

                "median_active_user_sinr_db": (
                    round(median_sinr, 4)
                    if median_sinr is not None
                    else None
                ),

                "congestion_status": (
                    classify_congestion(offered_load)
                ),
            }
        )

    # Rank cells by congestion severity.
    cells.sort(
        key=lambda cell: (
            cell["offered_load_percent"],
            cell["resource_deficit_prbs"],
        ),
        reverse=True,
    )

    overloaded_cells = [
        cell["station_id"]
        for cell in cells
        if cell["congestion_status"]
        in {"critical", "overloaded"}
    ]

    critical_cells = [
        cell["station_id"]
        for cell in cells
        if cell["congestion_status"] == "critical"
    ]

    near_capacity_cells = [
        cell["station_id"]
        for cell in cells
        if cell["congestion_status"] == "near_capacity"
    ]

    normal_cells = [
        cell["station_id"]
        for cell in cells
        if cell["congestion_status"] == "normal"
    ]

    return {
        "timestamp": simulation.timestamp.isoformat(),

        "propagation_model": (
            simulation.propagation_model
        ),

        "allocation_policy": (
            simulation.allocation_policy
        ),

        "deployed_small_cells": list(
            simulation.deployed_small_cells
        ),

        "network_summary": {
            "total_cells": len(cells),

            "total_users": resources.num_users,

            "active_users": (
                allocation.num_active_users
            ),

            "total_demand_mbps": round(
                allocation.total_demand_mbps,
                4,
            ),

            "total_throughput_mbps": round(
                allocation.total_throughput_mbps,
                4,
            ),

            "total_unmet_demand_mbps": round(
                allocation.total_unmet_demand_mbps,
                4,
            ),

            "traffic_satisfaction_percent": round(
                allocation.traffic_satisfaction * 100,
                4,
            ),

            "user_satisfaction_percent": round(
                allocation.user_satisfaction * 100,
                4,
            ),

            "total_available_prbs": int(
                resources.total_available_prbs
            ),

            "total_required_prbs": round(
                resources.total_required_prbs,
                4,
            ),

            "total_resource_deficit_prbs": round(
                resources.total_resource_deficit,
                4,
            ),

            "maximum_offered_load_percent": (
                cells[0]["offered_load_percent"]
            ),

            "most_congested_cell": (
                cells[0]["station_id"]
                if overloaded_cells
                else None
            ),

            "num_overloaded_cells": len(
                overloaded_cells
            ),

            "num_critical_cells": len(
                critical_cells
            ),

            "converged": bool(
                simulation.converged
            ),

            "iterations": int(
                simulation.iterations
            ),
        },

        "congestion_classification": {
            "critical_cells": critical_cells,

            "overloaded_cells": overloaded_cells,

            "near_capacity_cells": near_capacity_cells,

            "normal_cells": normal_cells,
        },

        "cells_ranked_by_congestion": cells,

        "congestion_thresholds_percent": {
            "near_capacity": 85,
            "overloaded_above": 100,
            "critical": 200,
        },
    }