
from datetime import datetime

import numpy as np

from src.config import load_config

from src.propagation.channel_cache import (
    load_channel_cache
)

from src.digital_twin.engine import (
    RANDigitalTwin
)

from scripts.check_resource_demand import (
    evaluate_scenario
)

from src.digital_twin.resource_allocation import (
    allocate_resources
)


def print_summary(name, result):

    print("\n" + "=" * 85)
    print(name)
    print("=" * 85)

    print(
        "Load coupling:",
        result.load_coupling_enabled
    )

    print(
        "Converged:",
        result.converged
        if result.load_coupling_enabled
        else "Not applicable"
    )

    print("Iterations:", result.iterations)

    print(
        f"Final residual: "
        f"{result.final_residual:.8f}"
    )

    print(
        f"Runtime: "
        f"{result.runtime_seconds:.6f} seconds"
    )

    print(
        f"Mean SINR: "
        f"{result.mean_sinr_db:.2f} dB"
    )

    print(
        f"Median SINR: "
        f"{result.median_sinr_db:.2f} dB"
    )

    print(
        f"Total demand: "
        f"{result.traffic.total_demand_mbps:.2f} Mbps"
    )

    print(
        f"Delivered throughput: "
        f"{result.allocation.total_throughput_mbps:.2f} Mbps"
    )

    print(
        f"Unmet demand: "
        f"{result.allocation.total_unmet_demand_mbps:.2f} Mbps"
    )

    print(
        f"Traffic satisfaction: "
        f"{100 * result.allocation.traffic_satisfaction:.2f}%"
    )

    print(
        f"User satisfaction: "
        f"{100 * result.allocation.user_satisfaction:.2f}%"
    )

    print(
        "Overloaded cells:",
        result.resources.overloaded_station_ids
    )

    print()

    print(
        f"{'Cell':<8}"
        f"{'Activity':>12}"
        f"{'Utilization':>15}"
        f"{'Offered load':>15}"
        f"{'Throughput':>15}"
    )

    print("-" * 65)

    for i, station in enumerate(
        result.station_ids
    ):

        print(
            f"{station:<8}"
            f"{result.cell_activity[i] * 100:>11.2f}%"
            f"{result.allocation.utilization_per_station[i] * 100:>14.2f}%"
            f"{result.resources.offered_load[i] * 100:>14.2f}%"
            f"{result.allocation.throughput_per_station_mbps[i]:>15.2f}"
        )


def main():

    config = load_config()

    cache = load_channel_cache(
        config=config
    )

    twin = RANDigitalTwin(
        config=config,
        cache=cache
    )

    evening_time = datetime(
        2026, 11, 23, 18, 0
    )

    night_time = datetime(
        2026, 11, 23, 3, 0
    )

    noon_time = datetime(
        2026, 11, 23, 12, 0
    )

    # =====================================
    # 1. Full-buffer reference
    # =====================================

    evening_full = twin.simulate(
        timestamp=evening_time,
        load_coupling=False
    )

    print_summary(
        "EVENING: FULL-BUFFER REFERENCE",
        evening_full
    )

    # =====================================
    # 2. Load-coupled evening
    # =====================================

    evening_coupled = twin.simulate(
        timestamp=evening_time
    )

    print_summary(
        "EVENING: LOAD-COUPLED",
        evening_coupled
    )

    # =====================================
    # 3. Night-time comparison
    # =====================================

    night_full = twin.simulate(
        timestamp=night_time,
        load_coupling=False
    )

    night_coupled = twin.simulate(
        timestamp=night_time
    )

    print_summary(
        "NIGHT: FULL-BUFFER REFERENCE",
        night_full
    )

    print_summary(
        "NIGHT: LOAD-COUPLED",
        night_coupled
    )

    # =====================================
    # 4. Midday
    # =====================================

    noon = twin.simulate(
        timestamp=noon_time
    )

    print_summary(
        "MIDDAY: LOAD-COUPLED",
        noon
    )

    # =====================================
    # 5. Small-cell expansion
    # =====================================

    expanded = twin.simulate(
        timestamp=evening_time,
        deployed_small_cells=["S1", "S5"]
    )

    print_summary(
        "EXPANDED NETWORK: LOAD-COUPLED",
        expanded
    )

    # =====================================
    # 6. Expansion with association bias
    # =====================================

    biased = twin.simulate(
        timestamp=evening_time,
        deployed_small_cells=["S1", "S5"],
        bias_db={
            "S1": 6.0,
            "S5": 6.0
        }
    )

    print_summary(
        "EXPANDED NETWORK: +6 dB BIAS",
        biased
    )

    # =====================================
    # 7. Future traffic growth
    # =====================================

    future = twin.simulate(
        timestamp=evening_time,
        demand_multiplier=1.5
    )

    print_summary(
        "FUTURE EVENING: LOAD-COUPLED",
        future
    )

    # =====================================
    # 8. Alternative allocation policy
    # =====================================

    max_min = twin.simulate(
        timestamp=evening_time,
        allocation_policy="max_min"
    )

    print_summary(
        "EVENING: MAX-MIN LOAD-COUPLED",
        max_min
    )

    # =====================================
    # 9. Validate full-buffer consistency
    # =====================================

    reference_resources = evaluate_scenario(
        cache,
        config,
        evening_time
    )

    reference_allocation = allocate_resources(
        reference_resources
    )

    np.testing.assert_allclose(
        evening_full.allocation.throughput_mbps,
        reference_allocation.throughput_mbps
    )

    # =====================================
    # 10. Validate coupled simulations
    # =====================================

    coupled_results = [
        evening_coupled,
        night_coupled,
        noon,
        expanded,
        biased,
        future,
        max_min
    ]

    for result in coupled_results:

        assert result.converged, (
            "Convergence failed: "
            f"{result.summary()}"
        )

        assert result.final_residual <= 1e-4

        assert np.all(
            result.cell_activity >= 0
        )

        assert np.all(
            result.cell_activity <= 1
        )

        np.testing.assert_allclose(
            result.cell_activity,
            result.allocation.utilization_per_station,
            atol=1e-4,
            rtol=0
        )

        np.testing.assert_allclose(
            result.activity_history[-1],
            result.cell_activity
        )

        assert (
            result.activity_history.shape[0]
            == result.iterations
        )

        assert (
            result.residual_history.size
            == result.iterations
        )

        np.testing.assert_allclose(
            result.allocation.throughput_mbps
            + result.allocation.unmet_demand_mbps,
            result.traffic.demand_mbps
        )

    # =====================================
    # 11. Validate interference improvement
    # =====================================

    assert np.all(
        evening_coupled.sinr_db
        >= evening_full.sinr_db - 1e-8
    )

    assert np.all(
        night_coupled.sinr_db
        >= night_full.sinr_db - 1e-8
    )

    assert (
        evening_coupled.allocation.total_throughput_mbps
        >= evening_full.allocation.total_throughput_mbps
        - 1e-8
    )

    # =====================================
    # 12. Validate unchanged traffic
    # =====================================

    np.testing.assert_array_equal(
        evening_full.traffic.demand_mbps,
        evening_coupled.traffic.demand_mbps
    )

    np.testing.assert_array_equal(
        evening_coupled.traffic.demand_mbps,
        expanded.traffic.demand_mbps
    )

    # =====================================
    # 13. Validate policy-independent load
    # =====================================

    np.testing.assert_allclose(
        evening_coupled.cell_activity,
        max_min.cell_activity,
        atol=1e-4,
        rtol=0
    )

    # =====================================
    # 14. Validate reproducibility
    # =====================================

    repeated = twin.simulate(
        timestamp=evening_time
    )

    np.testing.assert_allclose(
        repeated.cell_activity,
        evening_coupled.cell_activity
    )

    np.testing.assert_allclose(
        repeated.allocation.throughput_mbps,
        evening_coupled.allocation.throughput_mbps
    )

    # =====================================
    # 15. Validate convergence limit
    # =====================================

    limited = twin.simulate(
        timestamp=night_time,
        max_iterations=1
    )

    assert limited.iterations == 1

    assert not limited.converged

    # =====================================
    # 16. Validate custom traffic input
    # =====================================

    custom = twin.simulate(
        timestamp=evening_time,
        traffic=evening_coupled.traffic
    )

    np.testing.assert_allclose(
        custom.allocation.throughput_mbps,
        evening_coupled.allocation.throughput_mbps
    )

    # =====================================
    # 17. Print convergence history
    # =====================================

    print("\nNIGHT CONVERGENCE HISTORY")

    for i, residual in enumerate(
        night_coupled.residual_history
    ):

        print(
            f"Iteration {i + 1:02d}: "
            f"Residual={residual:.8f}"
        )

    print("\n[PASS] Full-buffer consistency validated")
    print("[PASS] Load-coupling convergence validated")
    print("[PASS] Cell activity bounds validated")
    print("[PASS] Interference improvement validated")
    print("[PASS] Traffic conservation validated")
    print("[PASS] Policy-independent load validated")
    print("[PASS] Reproducibility validated")
    print("[PASS] Iteration limit validated")
    print("[PASS] Custom traffic interface validated")
    print("[PASS] Digital twin engine validated")


if __name__ == "__main__":
    main()
