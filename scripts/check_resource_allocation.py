
from datetime import datetime

import numpy as np

from src.config import load_config

from src.propagation.channel_cache import (
    load_channel_cache
)

from src.digital_twin.resource_allocation import (
    allocate_resources,
    allocate_proportional,
    allocate_max_min,
    allocate_max_throughput,
    jain_fairness
)

from scripts.check_resource_demand import (
    evaluate_scenario
)


def print_summary(name, result):

    print("\n" + "=" * 85)
    print(name)
    print("=" * 85)

    print("Allocation policy:", result.policy)

    print(
        f"Requested traffic: "
        f"{result.total_demand_mbps:.2f} Mbps"
    )

    print(
        f"Delivered throughput: "
        f"{result.total_throughput_mbps:.2f} Mbps"
    )

    print(
        f"Unmet demand: "
        f"{result.total_unmet_demand_mbps:.2f} Mbps"
    )

    print(
        f"Traffic satisfaction: "
        f"{result.traffic_satisfaction * 100:.2f}%"
    )

    print(
        f"Fully satisfied active users: "
        f"{result.num_satisfied_users}/"
        f"{result.num_active_users}"
    )

    print(
        f"User satisfaction: "
        f"{result.user_satisfaction * 100:.2f}%"
    )

    print(
        f"5th percentile active-user throughput: "
        f"{result.fifth_percentile_throughput_mbps:.4f} Mbps"
    )

    print(
        f"Throughput fairness: "
        f"{result.throughput_fairness:.4f}"
    )

    print(
        f"Satisfaction fairness: "
        f"{result.satisfaction_fairness:.4f}"
    )

    print()

    print(
        f"{'Cell':<8}"
        f"{'Allocated':>12}"
        f"{'Utilization':>15}"
        f"{'Throughput':>15}"
        f"{'Unmet':>15}"
    )

    print("-" * 65)

    for i, station in enumerate(
        result.station_ids
    ):

        print(
            f"{station:<8}"
            f"{result.allocated_prbs_per_station[i]:>12.2f}"
            f"{result.utilization_per_station[i] * 100:>14.2f}%"
            f"{result.throughput_per_station_mbps[i]:>15.2f}"
            f"{result.unmet_demand_per_station_mbps[i]:>15.2f}"
        )


def validate_allocation(resources, result):

    tolerance = 1e-8

    assert np.all(
        result.allocated_prbs >= 0
    )

    assert np.all(
        result.allocated_prbs
        <= resources.required_prbs_fractional
        + tolerance
    )

    assert np.all(
        result.allocated_prbs_per_station
        <= resources.available_prbs_per_station
        + tolerance
    )

    assert np.all(
        result.throughput_mbps
        <= result.user_demand_mbps + tolerance
    )

    assert np.all(
        result.unmet_demand_mbps >= 0
    )

    assert np.all(
        result.utilization_per_station
        <= 1.0 + tolerance
    )

    assert np.all(
        result.satisfaction_ratio >= 0
    )

    assert np.all(
        result.satisfaction_ratio
        <= 1.0 + tolerance
    )

    np.testing.assert_allclose(
        result.throughput_mbps
        + result.unmet_demand_mbps,
        result.user_demand_mbps
    )

    np.testing.assert_allclose(
        result.throughput_per_station_mbps.sum(),
        result.total_throughput_mbps
    )

    np.testing.assert_allclose(
        result.unmet_demand_per_station_mbps.sum(),
        result.total_unmet_demand_mbps
    )

    assert np.all(
        result.throughput_mbps[
            ~result.active_users
        ] == 0
    )

    assert np.all(
        ~result.satisfied_users[
            ~result.active_users
        ]
    )

    # Work-conserving allocation

    np.testing.assert_allclose(
        result.allocated_prbs_per_station,
        np.minimum(
            resources.required_prbs_per_station,
            resources.available_prbs_per_station
        ),
        atol=tolerance
    )


def main():

    config = load_config()

    cache = load_channel_cache(
        config=config
    )

    evening_time = datetime(
        2026, 11, 23, 18, 0
    )

    night_time = datetime(
        2026, 11, 23, 3, 0
    )

    # =====================================
    # 1. Baseline evening resources
    # =====================================

    evening = evaluate_scenario(
        cache,
        config,
        evening_time
    )

    proportional = allocate_resources(
        evening,
        policy="proportional"
    )

    max_min = allocate_resources(
        evening,
        policy="max_min"
    )

    max_throughput = allocate_resources(
        evening,
        policy="max_throughput"
    )

    print_summary(
        "BASELINE EVENING: PROPORTIONAL",
        proportional
    )

    print_summary(
        "BASELINE EVENING: MAX-MIN FAIRNESS",
        max_min
    )

    print_summary(
        "BASELINE EVENING: MAX THROUGHPUT",
        max_throughput
    )

    # =====================================
    # 2. Expanded network
    # =====================================

    expanded_resources = evaluate_scenario(
        cache,
        config,
        evening_time,
        small_cells=["S1", "S5"]
    )

    expanded = allocate_resources(
        expanded_resources
    )

    print_summary(
        "EXPANDED NETWORK: PROPORTIONAL",
        expanded
    )

    # =====================================
    # 3. Expansion with association bias
    # =====================================

    biased_resources = evaluate_scenario(
        cache,
        config,
        evening_time,
        small_cells=["S1", "S5"],
        bias_db={
            "S1": 6.0,
            "S5": 6.0
        }
    )

    biased = allocate_resources(
        biased_resources
    )

    print_summary(
        "EXPANDED NETWORK: +6 dB BIAS",
        biased
    )

    # =====================================
    # 4. Future traffic growth
    # =====================================

    future_resources = evaluate_scenario(
        cache,
        config,
        evening_time,
        demand_multiplier=1.5
    )

    future = allocate_resources(
        future_resources
    )

    print_summary(
        "FUTURE EVENING: +50% GROWTH",
        future
    )

    # =====================================
    # 5. Low-demand night scenario
    # =====================================

    night_resources = evaluate_scenario(
        cache,
        config,
        night_time
    )

    night = allocate_resources(
        night_resources
    )

    print_summary(
        "BASELINE NIGHT",
        night
    )

    # =====================================
    # 6. Validate all scenarios
    # =====================================

    for resources, result in [
        (evening, proportional),
        (evening, max_min),
        (evening, max_throughput),
        (expanded_resources, expanded),
        (biased_resources, biased),
        (future_resources, future),
        (night_resources, night)
    ]:

        validate_allocation(
            resources,
            result
        )

    # Maximum throughput policy must
    # maximize aggregate throughput.

    assert (
        max_throughput.total_throughput_mbps
        >= proportional.total_throughput_mbps - 1e-8
    )

    assert (
        max_throughput.total_throughput_mbps
        >= max_min.total_throughput_mbps - 1e-8
    )

    # All night demand should be satisfied.

    assert np.isclose(
        night.traffic_satisfaction,
        1.0
    )

    assert np.isclose(
        night.user_satisfaction,
        1.0
    )

    # =====================================
    # 7. Independent allocation tests
    # =====================================

    requirements = np.array([
        5.0, 20.0, 20.0
    ])

    rates = np.array([
        2.0, 1.0, 0.5
    ])

    np.testing.assert_allclose(
        allocate_proportional(
            requirements, 15.0
        ),
        requirements / 3.0
    )

    np.testing.assert_allclose(
        allocate_max_min(
            requirements, 15.0
        ),
        [5.0, 5.0, 5.0]
    )

    np.testing.assert_allclose(
        allocate_max_throughput(
            requirements, rates, 15.0
        ),
        [5.0, 10.0, 0.0]
    )

    # Fairness reference cases

    assert np.isclose(
        jain_fairness(
            np.array([1.0, 1.0, 1.0])
        ),
        1.0
    )

    assert np.isclose(
        jain_fairness(
            np.array([3.0, 0.0, 0.0])
        ),
        1.0 / 3.0
    )

    print("\n[PASS] Resource capacity constraints validated")
    print("[PASS] Throughput conservation validated")
    print("[PASS] User satisfaction validated")
    print("[PASS] Work-conserving allocation validated")
    print("[PASS] Maximum throughput policy validated")
    print("[PASS] Night traffic satisfaction validated")
    print("[PASS] Allocation algorithms validated")
    print("[PASS] Jain fairness validated")
    print("[PASS] Resource allocation module validated")


if __name__ == "__main__":
    main()
