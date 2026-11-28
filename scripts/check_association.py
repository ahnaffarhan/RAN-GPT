
import numpy as np

from src.config import load_config

from src.propagation.channel_cache import (
    load_channel_cache
)

from src.digital_twin.received_power import (
    calculate_received_power
)

from src.digital_twin.association import (
    associate_users
)


def main():

    config = load_config()

    cache = load_channel_cache(
        config=config
    )

    # =====================================
    # 1. Baseline network
    # =====================================

    baseline_power = calculate_received_power(
        cache=cache,
        model="sionna"
    )

    baseline = associate_users(
        baseline_power
    )

    print("=" * 60)
    print("BASELINE CELL ASSOCIATION")
    print("=" * 60)

    print("Total users:", baseline.num_users)

    print("\nFirst five users:")

    for i in range(5):

        print(
            baseline.user_ids[i],
            "->",
            baseline.serving_station_ids[i],
            f"({baseline.serving_power_dbm[i]:.2f} dBm)"
        )

    print("\nUsers per base station:")

    for station_id, count in (
        baseline.user_distribution.items()
    ):

        print(f"{station_id}: {count}")

    print(
        "\nTotal associated users:",
        baseline.users_per_station.sum()
    )

    assert baseline.num_users == 500

    assert baseline.users_per_station.sum() == 500

    np.testing.assert_array_equal(
        baseline.serving_station_ids[:5],
        ["M4", "M4", "M5", "M1", "M5"]
    )

    np.testing.assert_allclose(
        baseline.serving_power_dbm,
        baseline_power.received_power_prb_dbm.max(
            axis=1
        )
    )

    # =====================================
    # 2. Expanded network
    # =====================================

    active_ids = cache.get_active_station_ids(
        ["S1", "S5"]
    )

    expanded_power = calculate_received_power(
        cache=cache,
        active_station_ids=active_ids,
        model="sionna"
    )

    expanded = associate_users(
        expanded_power
    )

    print("\n" + "=" * 60)
    print("EXPANDED NETWORK ASSOCIATION")
    print("=" * 60)

    for station_id, count in (
        expanded.user_distribution.items()
    ):

        print(f"{station_id}: {count}")

    offloaded_users = np.count_nonzero(
        np.isin(
            expanded.serving_station_ids,
            ["S1", "S5"]
        )
    )

    print("\nOffloaded users:", offloaded_users)

    print(
        f"Offloading percentage: "
        f"{100 * offloaded_users / 500:.2f}%"
    )

    assert expanded.users_per_station.sum() == 500

    assert np.all(
        expanded.serving_power_dbm
        >= baseline.serving_power_dbm - 1e-10
    )

    # =====================================
    # 3. Biased small-cell association
    # =====================================

    biased = associate_users(
        expanded_power,
        bias_db={
            "S1": 6.0,
            "S5": 6.0
        }
    )

    print("\n" + "=" * 60)
    print("EXPANDED NETWORK WITH +6 dB BIAS")
    print("=" * 60)

    for station_id, count in (
        biased.user_distribution.items()
    ):

        print(f"{station_id}: {count}")

    biased_offloaded = np.count_nonzero(
        np.isin(
            biased.serving_station_ids,
            ["S1", "S5"]
        )
    )

    print("\nOffloaded users:", biased_offloaded)

    print(
        "Additional offloaded users:",
        biased_offloaded - offloaded_users
    )

    assert biased.users_per_station.sum() == 500

    assert biased_offloaded >= offloaded_users

    # Physical powers must remain unchanged

    expected_power = (
        expanded_power.received_power_prb_dbm[
            np.arange(500),
            biased.serving_station_indices
        ]
    )

    np.testing.assert_array_equal(
        biased.serving_power_dbm,
        expected_power
    )

    print("\n[PASS] All users associated")
    print("[PASS] Strongest power association validated")
    print("[PASS] Small-cell offloading validated")
    print("[PASS] Association bias validated")
    print("[PASS] Physical received powers preserved")
    print("[PASS] Cell association module validated")


if __name__ == "__main__":
    main()
