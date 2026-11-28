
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

from src.digital_twin.sinr import (
    calculate_sinr
)


def print_summary(name, result):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("Users:", result.num_users)

    print(
        f"Thermal noise per PRB: "
        f"{result.noise_power_dbm:.2f} dBm"
    )

    print(
        f"Minimum SINR: "
        f"{result.sinr_db.min():.2f} dB"
    )

    print(
        f"Maximum SINR: "
        f"{result.sinr_db.max():.2f} dB"
    )

    print(
        f"Mean SINR (dB average): "
        f"{result.mean_sinr_db:.2f} dB"
    )

    print(
        f"Median SINR: "
        f"{result.median_sinr_db:.2f} dB"
    )

    print(
        f"5th percentile SINR: "
        f"{result.fifth_percentile_sinr_db:.2f} dB"
    )

    print(
        f"Median SNR: "
        f"{np.median(result.snr_db):.2f} dB"
    )

    print(
        "Users below 0 dB SINR:",
        np.count_nonzero(result.sinr_db < 0)
    )

    print(
        "Users above 20 dB SINR:",
        np.count_nonzero(result.sinr_db > 20)
    )


def main():

    config = load_config()

    cache = load_channel_cache(
        config=config
    )

    # =====================================
    # 1. Baseline network, full interference
    # =====================================

    baseline_power = calculate_received_power(
        cache=cache,
        model="sionna"
    )

    baseline_association = associate_users(
        baseline_power
    )

    baseline = calculate_sinr(
        received_power=baseline_power,
        association=baseline_association,
        config=config
    )

    print_summary(
        "BASELINE: FULL INTERFERENCE",
        baseline
    )

    print("\nFirst five users:")

    for i in range(5):

        print(
            baseline.user_ids[i],
            "->",
            baseline_association.serving_station_ids[i],
            f"SINR={baseline.sinr_db[i]:.2f} dB",
            f"SNR={baseline.snr_db[i]:.2f} dB"
        )

    # =====================================
    # 2. Baseline network, 50% activity
    # =====================================

    half_load = calculate_sinr(
        received_power=baseline_power,
        association=baseline_association,
        config=config,
        cell_activity_factors=np.full(
            7, 0.5
        )
    )

    print_summary(
        "BASELINE: 50% CELL ACTIVITY",
        half_load
    )

    # =====================================
    # 3. No interference
    # =====================================

    no_interference = calculate_sinr(
        received_power=baseline_power,
        association=baseline_association,
        config=config,
        cell_activity_factors=np.zeros(7)
    )

    print_summary(
        "BASELINE: NO INTERFERENCE",
        no_interference
    )

    # =====================================
    # 4. Expanded network
    # =====================================

    active_ids = cache.get_active_station_ids(
        ["S1", "S5"]
    )

    expanded_power = calculate_received_power(
        cache=cache,
        active_station_ids=active_ids,
        model="sionna"
    )

    expanded_association = associate_users(
        expanded_power
    )

    expanded = calculate_sinr(
        received_power=expanded_power,
        association=expanded_association,
        config=config
    )

    print_summary(
        "EXPANDED NETWORK: FULL INTERFERENCE",
        expanded
    )

    # =====================================
    # 5. Expanded network with CRE
    # =====================================

    biased_association = associate_users(
        expanded_power,
        bias_db={
            "S1": 6.0,
            "S5": 6.0
        }
    )

    biased = calculate_sinr(
        received_power=expanded_power,
        association=biased_association,
        config=config
    )

    print_summary(
        "EXPANDED NETWORK: +6 dB BIAS",
        biased
    )

    # =====================================
    # 6. Validation
    # =====================================

    assert baseline.num_users == 500

    assert np.isclose(
        baseline.noise_power_dbm,
        -111.436975,
        atol=0.001
    )

    assert np.all(
        np.isfinite(baseline.sinr_db)
    )

    assert np.all(
        baseline.sinr_linear > 0
    )

    assert np.all(
        baseline.sinr_db <= baseline.snr_db + 1e-10
    )

    assert np.all(
        half_load.sinr_db >= baseline.sinr_db - 1e-10
    )

    np.testing.assert_allclose(
        half_load.interference_power_watts,
        baseline.interference_power_watts * 0.5
    )

    np.testing.assert_allclose(
        no_interference.sinr_db,
        no_interference.snr_db
    )

    assert np.all(
        no_interference.interference_power_watts == 0
    )

    # Independently validate the first user's SINR

    first_serving_index = (
        baseline_association.serving_station_indices[0]
    )

    first_user_powers = (
        baseline_power.received_power_prb_watts[0]
    )

    expected_signal = (
        first_user_powers[first_serving_index]
    )

    expected_interference = np.delete(
        first_user_powers,
        first_serving_index
    ).sum()

    expected_sinr = expected_signal / (
        expected_interference
        + baseline.noise_power_watts
    )

    np.testing.assert_allclose(
        baseline.sinr_linear[0],
        expected_sinr
    )

    print("\n[PASS] Thermal noise validated")
    print("[PASS] SINR and SNR relationship validated")
    print("[PASS] Activity-dependent interference validated")
    print("[PASS] Zero-interference scenario validated")
    print("[PASS] Independent SINR calculation validated")
    print("[PASS] SINR module validated")


if __name__ == "__main__":
    main()
