
from datetime import datetime

import numpy as np

from src.config import load_config

from src.propagation.channel_cache import (
    load_channel_cache
)

from src.environment.traffic import (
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
    calculate_resource_demand
)


def evaluate_scenario(
    cache,
    config,
    timestamp,
    small_cells=None,
    bias_db=None,
    demand_multiplier=1.0
):

    active_ids = cache.get_active_station_ids(
        small_cells
    )

    power = calculate_received_power(
        cache=cache,
        active_station_ids=active_ids,
        model="sionna"
    )

    association = associate_users(
        power,
        bias_db=bias_db
    )

    sinr = calculate_sinr(
        received_power=power,
        association=association,
        config=config
    )

    efficiency = calculate_spectral_efficiency(
        sinr=sinr,
        config=config
    )

    traffic = generate_traffic_demand(
        cache=cache,
        config=config,
        timestamp=timestamp,
        demand_multiplier=demand_multiplier
    )

    return calculate_resource_demand(
        cache=cache,
        traffic=traffic,
        spectral_efficiency=efficiency
    )


def print_summary(name, result):

    print("\n" + "=" * 85)
    print(name)
    print("=" * 85)

    print(
        f"Total traffic demand: "
        f"{result.total_demand_mbps:.2f} Mbps"
    )

    print(
        f"Total required PRBs: "
        f"{result.total_required_prbs:.2f}"
    )

    print(
        f"Total available PRBs: "
        f"{result.total_available_prbs}"
    )

    print(
        f"Total local resource deficit: "
        f"{result.total_resource_deficit:.2f} PRBs"
    )

    print(
        "Overloaded stations:",
        result.overloaded_station_ids
    )

    print()

    print(
        f"{'Cell':<8}"
        f"{'Demand':>12}"
        f"{'Req. PRBs':>12}"
        f"{'Available':>12}"
        f"{'Load':>12}"
        f"{'Deficit':>12}"
        f"{'Status':>15}"
    )

    print("-" * 83)

    for i, station_id in enumerate(
        result.station_ids
    ):

        if result.overloaded[i]:

            status = "OVERLOADED"

        elif result.near_capacity[i]:

            status = "NEAR CAPACITY"

        else:

            status = "NORMAL"

        print(
            f"{station_id:<8}"
            f"{result.demand_mbps_per_station[i]:>12.2f}"
            f"{result.required_prbs_per_station[i]:>12.2f}"
            f"{result.available_prbs_per_station[i]:>12}"
            f"{result.offered_load[i] * 100:>11.2f}%"
            f"{result.resource_deficit_prbs[i]:>12.2f}"
            f"{status:>15}"
        )


def main():

    config = load_config()

    cache = load_channel_cache(
        config=config
    )

    morning_time = datetime(
        2026, 11, 23, 8, 0
    )

    noon_time = datetime(
        2026, 11, 23, 12, 0
    )

    evening_time = datetime(
        2026, 11, 23, 18, 0
    )

    night_time = datetime(
        2026, 11, 23, 3, 0
    )

    # =====================================
    # 1. Baseline traffic scenarios
    # =====================================

    morning = evaluate_scenario(
        cache,
        config,
        morning_time
    )

    print_summary(
        "BASELINE: MORNING",
        morning
    )

    noon = evaluate_scenario(
        cache,
        config,
        noon_time
    )

    print_summary(
        "BASELINE: MIDDAY",
        noon
    )

    evening = evaluate_scenario(
        cache,
        config,
        evening_time
    )

    print_summary(
        "BASELINE: EVENING",
        evening
    )

    night = evaluate_scenario(
        cache,
        config,
        night_time
    )

    print_summary(
        "BASELINE: NIGHT",
        night
    )

    # =====================================
    # 2. Future traffic growth
    # =====================================

    future = evaluate_scenario(
        cache,
        config,
        evening_time,
        demand_multiplier=1.5
    )

    print_summary(
        "BASELINE: EVENING +50% GROWTH",
        future
    )

    # =====================================
    # 3. Small-cell expansion
    # =====================================

    expanded = evaluate_scenario(
        cache,
        config,
        evening_time,
        small_cells=["S1", "S5"]
    )

    print_summary(
        "EXPANDED NETWORK: EVENING",
        expanded
    )

    # =====================================
    # 4. Expansion with association bias
    # =====================================

    biased = evaluate_scenario(
        cache,
        config,
        evening_time,
        small_cells=["S1", "S5"],
        bias_db={
            "S1": 6.0,
            "S5": 6.0
        }
    )

    print_summary(
        "EXPANDED NETWORK: EVENING +6 dB BIAS",
        biased
    )

    # =====================================
    # 5. First five evening users
    # =====================================

    print("\nFIRST FIVE EVENING USERS")

    for i in range(5):

        print(
            evening.user_ids[i],
            f"Demand={evening.user_demand_mbps[i]:.4f}",
            f"Rate/PRB={evening.rate_per_prb_mbps[i]:.4f}",
            f"Fractional PRBs="
            f"{evening.required_prbs_fractional[i]:.4f}",
            f"Integer PRBs="
            f"{evening.required_prbs_integer[i]}"
        )

    # =====================================
    # 6. Validation
    # =====================================

    scenarios = [
        morning,
        noon,
        evening,
        night,
        future,
        expanded,
        biased
    ]

    for result in scenarios:

        assert result.num_users == 500

        assert np.all(
            result.required_prbs_fractional >= 0
        )

        assert np.all(
            result.required_prbs_integer
            >= result.required_prbs_fractional
        )

        assert np.all(
            result.utilization >= 0
        )

        assert np.all(
            result.utilization <= 1
        )

        np.testing.assert_allclose(
            result.required_prbs_fractional
            * result.rate_per_prb_mbps,
            result.user_demand_mbps
        )

        np.testing.assert_allclose(
            result.demand_mbps_per_station.sum(),
            result.total_demand_mbps
        )

        np.testing.assert_allclose(
            result.required_prbs_per_station.sum(),
            result.total_required_prbs
        )

        np.testing.assert_array_equal(
            result.overloaded,
            result.offered_load > 1.0
        )

        np.testing.assert_allclose(
            result.resource_deficit_prbs,
            np.maximum(
                result.required_prbs_per_station
                - result.available_prbs_per_station,
                0
            )
        )

        assert np.all(
            result.required_prbs_fractional[
                result.user_demand_mbps == 0
            ] == 0
        )

    # Baseline capacity

    assert evening.total_available_prbs == 742

    # Expanded capacity

    assert expanded.total_available_prbs == 954

    # Demand must remain unchanged after deployment

    np.testing.assert_array_equal(
        evening.user_demand_mbps,
        expanded.user_demand_mbps
    )

    np.testing.assert_array_equal(
        evening.user_demand_mbps,
        biased.user_demand_mbps
    )

    # Traffic growth must scale fractional resource
    # requirements under fixed radio conditions.

    np.testing.assert_allclose(
        future.required_prbs_fractional,
        evening.required_prbs_fractional * 1.5
    )

    print("\n[PASS] User PRB requirements validated")
    print("[PASS] Traffic conservation validated")
    print("[PASS] Resource aggregation validated")
    print("[PASS] Physical utilization bounds validated")
    print("[PASS] Congestion detection validated")
    print("[PASS] Resource deficits validated")
    print("[PASS] Deployment demand consistency validated")
    print("[PASS] Future growth validated")
    print("[PASS] Resource demand module validated")


if __name__ == "__main__":
    main()
