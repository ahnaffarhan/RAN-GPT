
from datetime import datetime

import numpy as np

from src.config import load_config

from src.propagation.channel_cache import (
    load_channel_cache
)

from src.environment.traffic import (
    generate_traffic_demand,
    calculate_zone_traffic_factor
)


def print_summary(name, result):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("Timestamp:", result.timestamp)

    print("Total users:", result.num_users)

    print("Active users:", result.num_active_users)

    print(
        f"Active user percentage: "
        f"{100 * result.num_active_users / result.num_users:.2f}%"
    )

    print(
        f"Total traffic demand: "
        f"{result.total_demand_mbps:.2f} Mbps"
    )

    print(
        f"Mean demand per user: "
        f"{result.mean_demand_mbps:.4f} Mbps"
    )

    print(
        f"Maximum user demand: "
        f"{result.demand_mbps.max():.4f} Mbps"
    )

    print("\nTraffic demand by zone:")

    for zone, demand in result.demand_per_zone.items():

        print(f"{zone}: {demand:.2f} Mbps")


def main():

    config = load_config()

    cache = load_channel_cache(
        config=config
    )

    # Monday traffic scenarios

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

    morning = generate_traffic_demand(
        cache, config, morning_time
    )

    noon = generate_traffic_demand(
        cache, config, noon_time
    )

    evening = generate_traffic_demand(
        cache, config, evening_time
    )

    night = generate_traffic_demand(
        cache, config, night_time
    )

    print_summary("MORNING COMMUTE", morning)

    print_summary("MIDDAY TRAFFIC", noon)

    print_summary("EVENING TRAFFIC", evening)

    print_summary("NIGHT TRAFFIC", night)

    # Weekend traffic

    weekend = generate_traffic_demand(
        cache,
        config,
        datetime(2026, 11, 28, 12, 0)
    )

    print_summary("WEEKEND MIDDAY", weekend)

    # Future traffic growth

    future = generate_traffic_demand(
        cache,
        config,
        evening_time,
        demand_multiplier=1.5
    )

    print_summary(
        "EVENING: 50% TRAFFIC GROWTH",
        future
    )

    # First five users

    print("\nFIRST FIVE EVENING USERS")

    for i in range(5):

        print(
            evening.user_ids[i],
            evening.user_zones[i],
            evening.application_names[i],
            f"Active={evening.is_active[i]}",
            f"Demand={evening.demand_mbps[i]:.4f} Mbps"
        )

    # Reproducibility

    repeated = generate_traffic_demand(
        cache,
        config,
        evening_time
    )

    np.testing.assert_array_equal(
        evening.demand_mbps,
        repeated.demand_mbps
    )

    # Demand growth validation

    np.testing.assert_allclose(
        future.demand_mbps,
        evening.demand_mbps * 1.5
    )

    # Persistent application profiles

    np.testing.assert_array_equal(
        morning.application_names,
        evening.application_names
    )

    # Validate all scenarios

    for result in [
        morning,
        noon,
        evening,
        night,
        weekend,
        future
    ]:

        assert result.num_users == 500

        assert result.user_ids == cache.user_ids

        assert result.demand_mbps.shape == (500,)

        assert np.all(
            np.isfinite(result.demand_mbps)
        )

        assert np.all(
            result.demand_mbps >= 0
        )

        assert np.all(
            result.demand_mbps[
                ~result.is_active
            ] == 0
        )

        assert np.isclose(
            sum(result.demand_per_zone.values()),
            result.total_demand_mbps
        )

    # Validate temporal traffic profiles

    assert (
        calculate_zone_traffic_factor(
            "office", noon_time
        )
        >
        calculate_zone_traffic_factor(
            "office", night_time
        )
    )

    assert (
        calculate_zone_traffic_factor(
            "residential", evening_time
        )
        >
        calculate_zone_traffic_factor(
            "residential", night_time
        )
    )

    assert (
        calculate_zone_traffic_factor(
            "transport", morning_time
        )
        >
        calculate_zone_traffic_factor(
            "transport", noon_time
        )
    )

    assert (
        calculate_zone_traffic_factor(
            "office",
            datetime(2026, 11, 28, 12, 0)
        )
        <
        calculate_zone_traffic_factor(
            "office", noon_time
        )
    )

    print("\n[PASS] Traffic reproducibility validated")
    print("[PASS] Traffic growth validated")
    print("[PASS] Persistent user profiles validated")
    print("[PASS] Geographical demand validated")
    print("[PASS] Temporal patterns validated")
    print("[PASS] Weekend patterns validated")
    print("[PASS] Traffic demand module validated")


if __name__ == "__main__":
    main()
