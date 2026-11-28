from src.digital_twin.engine import DigitalTwinResult


def extract_deployment_metrics(
    simulation: DigitalTwinResult,
) -> dict:
    """
    Extract network performance metrics from a
    converged digital twin simulation.
    """

    if not simulation.converged:
        raise RuntimeError(
            "Deployment simulation did not converge."
        )

    allocation = simulation.allocation
    resources = simulation.resources

    return {
        "deployed_small_cells": list(
            simulation.deployed_small_cells
        ),
        "num_deployed_small_cells": len(
            simulation.deployed_small_cells
        ),
        "total_cells": resources.num_stations,
        "total_available_prbs": int(
            resources.total_available_prbs
        ),
        "total_demand_mbps": round(
            allocation.total_demand_mbps, 4
        ),
        "total_throughput_mbps": round(
            allocation.total_throughput_mbps, 4
        ),
        "unmet_demand_mbps": round(
            allocation.total_unmet_demand_mbps, 4
        ),
        "traffic_satisfaction_percent": round(
            allocation.traffic_satisfaction * 100, 4
        ),
        "user_satisfaction_percent": round(
            allocation.user_satisfaction * 100, 4
        ),
        "satisfaction_fairness": round(
            allocation.satisfaction_fairness, 4
        ),
        "fifth_percentile_throughput_mbps": round(
            allocation.fifth_percentile_throughput_mbps,
            4,
        ),
        "overloaded_cells": list(
            resources.overloaded_station_ids
        ),
        "num_overloaded_cells": int(
            resources.num_overloaded_stations
        ),
        "resource_deficit_prbs": round(
            resources.total_resource_deficit, 4
        ),
        "maximum_offered_load_percent": round(
            float(resources.offered_load.max()) * 100,
            4,
        ),
        "median_sinr_db": round(
            simulation.median_sinr_db, 4
        ),
        "converged": bool(simulation.converged),
        "iterations": int(simulation.iterations),
        "runtime_seconds": round(
            simulation.runtime_seconds, 6
        ),
    }


def relative_change(
    baseline: float,
    proposed: float,
) -> float | None:
    """
    Calculate percentage change relative to baseline.

    Returns None when the baseline is zero.
    """

    if baseline == 0:
        return None

    return round(
        (proposed - baseline) / baseline * 100,
        4,
    )


def build_deployment_comparison(
    baseline: DigitalTwinResult,
    proposed: DigitalTwinResult,
) -> dict:
    """
    Compare baseline and proposed deployments under
    identical traffic and simulation assumptions.
    """

    if baseline.timestamp != proposed.timestamp:
        raise ValueError(
            "Simulation timestamps do not match."
        )

    if (
        baseline.propagation_model
        != proposed.propagation_model
    ):
        raise ValueError(
            "Propagation models do not match."
        )

    if (
        baseline.allocation_policy
        != proposed.allocation_policy
    ):
        raise ValueError(
            "Allocation policies do not match."
        )

    if (
        baseline.load_coupling_enabled
        != proposed.load_coupling_enabled
    ):
        raise ValueError(
            "Load coupling settings do not match."
        )

    import numpy as np

    if (
        baseline.traffic.user_ids
        != proposed.traffic.user_ids
        or not np.array_equal(
            baseline.traffic.demand_mbps,
            proposed.traffic.demand_mbps,
        )
    ):
        raise ValueError(
            "Traffic demand must be identical."
        )

    baseline_metrics = extract_deployment_metrics(
        baseline
    )

    proposed_metrics = extract_deployment_metrics(
        proposed
    )

    b = baseline.allocation
    p = proposed.allocation

    throughput_gain = (
        p.total_throughput_mbps
        - b.total_throughput_mbps
    )

    unmet_demand_reduction = (
        b.total_unmet_demand_mbps
        - p.total_unmet_demand_mbps
    )

    num_deployments = len(
        proposed.deployed_small_cells
    )

    baseline_overloaded = set(
        baseline.resources.overloaded_station_ids
    )

    proposed_overloaded = set(
        proposed.resources.overloaded_station_ids
    )

    return {
        "timestamp": baseline.timestamp.isoformat(),
        "propagation_model": baseline.propagation_model,
        "allocation_policy": baseline.allocation_policy,
        "baseline": baseline_metrics,
        "proposed": proposed_metrics,
        "improvements": {
            "throughput_gain_mbps": round(
                throughput_gain, 4
            ),
            "throughput_gain_percent": relative_change(
                b.total_throughput_mbps,
                p.total_throughput_mbps,
            ),
            "unmet_demand_reduction_mbps": round(
                unmet_demand_reduction, 4
            ),
            "unmet_demand_reduction_percent": (
                round(
                    unmet_demand_reduction
                    / b.total_unmet_demand_mbps
                    * 100,
                    4,
                )
                if b.total_unmet_demand_mbps > 0
                else None
            ),
            "traffic_satisfaction_gain_pp": round(
                (
                    p.traffic_satisfaction
                    - b.traffic_satisfaction
                ) * 100,
                4,
            ),
            "user_satisfaction_gain_pp": round(
                (
                    p.user_satisfaction
                    - b.user_satisfaction
                ) * 100,
                4,
            ),
            "resource_deficit_reduction_prbs": round(
                baseline.resources.total_resource_deficit
                - proposed.resources.total_resource_deficit,
                4,
            ),
            "fairness_change": round(
                p.satisfaction_fairness
                - b.satisfaction_fairness,
                4,
            ),
            "fifth_percentile_throughput_gain_mbps": round(
                p.fifth_percentile_throughput_mbps
                - b.fifth_percentile_throughput_mbps,
                4,
            ),
            "throughput_gain_per_deployed_cell_mbps": (
                round(
                    throughput_gain / num_deployments,
                    4,
                )
                if num_deployments > 0
                else None
            ),
            "relieved_overloaded_cells": sorted(
                baseline_overloaded
                - proposed_overloaded
            ),
            "newly_overloaded_cells": sorted(
                proposed_overloaded
                - baseline_overloaded
            ),
            "remaining_overloaded_cells": sorted(
                baseline_overloaded
                & proposed_overloaded
            ),
        },
        "deployment_assessment": {
            "throughput_improved": bool(
                throughput_gain > 1e-8
            ),
            "unmet_demand_reduced": bool(
                unmet_demand_reduction > 1e-8
            ),
            "all_congestion_resolved": (
                len(proposed_overloaded) == 0
            ),
            "additional_cells_required": num_deployments,
        },
    }