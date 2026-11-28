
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

from src.digital_twin.spectral_efficiency import (
    calculate_shannon_efficiency,
    calculate_effective_efficiency,
    calculate_spectral_efficiency
)


def print_summary(name, result):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("Users:", result.num_users)

    print(
        f"Mean spectral efficiency: "
        f"{result.mean_efficiency:.4f} bit/s/Hz"
    )

    print(
        f"Median spectral efficiency: "
        f"{result.median_efficiency:.4f} bit/s/Hz"
    )

    print(
        f"5th percentile efficiency: "
        f"{result.fifth_percentile_efficiency:.4f} "
        f"bit/s/Hz"
    )

    print(
        f"Mean rate per PRB: "
        f"{result.rate_per_prb_mbps.mean():.4f} Mbps"
    )

    print(
        f"Median rate per PRB: "
        f"{np.median(result.rate_per_prb_mbps):.4f} Mbps"
    )

    print(
        f"Minimum rate per PRB: "
        f"{result.rate_per_prb_mbps.min():.4f} Mbps"
    )

    print(
        f"Maximum rate per PRB: "
        f"{result.rate_per_prb_mbps.max():.4f} Mbps"
    )

    capped_users = np.count_nonzero(
        np.isclose(
            result.effective_efficiency,
            result.maximum_efficiency
        )
    )

    print(
        "Users at maximum spectral efficiency:",
        capped_users
    )


def evaluate_scenario(
    cache,
    config,
    small_cells=None,
    bias_db=None,
    activity=1.0
):

    active_ids = cache.get_active_station_ids(
        small_cells
    )

    received_power = calculate_received_power(
        cache=cache,
        active_station_ids=active_ids,
        model="sionna"
    )

    association = associate_users(
        received_power,
        bias_db=bias_db
    )

    sinr = calculate_sinr(
        received_power=received_power,
        association=association,
        config=config,
        cell_activity_factors=np.full(
            len(active_ids),
            activity
        )
    )

    return calculate_spectral_efficiency(
        sinr=sinr,
        config=config
    )


def main():

    config = load_config()

    cache = load_channel_cache(
        config=config
    )

    # 1. Baseline network

    baseline = evaluate_scenario(
        cache,
        config
    )

    print_summary(
        "BASELINE: FULL INTERFERENCE",
        baseline
    )

    print("\nFirst five users:")

    for i in range(5):

        print(
            baseline.user_ids[i],
            f"SINR={baseline.sinr_db[i]:.2f} dB",
            f"Efficiency="
            f"{baseline.effective_efficiency[i]:.4f}",
            f"Rate/PRB="
            f"{baseline.rate_per_prb_mbps[i]:.4f} Mbps"
        )

    # 2. Reduced interference

    half_load = evaluate_scenario(
        cache,
        config,
        activity=0.5
    )

    print_summary(
        "BASELINE: 50% ACTIVITY",
        half_load
    )

    # 3. Expanded network

    expanded = evaluate_scenario(
        cache,
        config,
        small_cells=["S1", "S5"]
    )

    print_summary(
        "EXPANDED NETWORK",
        expanded
    )

    # 4. Expanded network with CRE

    biased = evaluate_scenario(
        cache,
        config,
        small_cells=["S1", "S5"],
        bias_db={
            "S1": 6.0,
            "S5": 6.0
        }
    )

    print_summary(
        "EXPANDED NETWORK: +6 dB BIAS",
        biased
    )

    # 5. Mathematical validation

    # At 0 dB SINR, linear SINR = 1.
    # Shannon efficiency must equal 1.

    np.testing.assert_allclose(
        calculate_shannon_efficiency(
            np.array([1.0])
        ),
        [1.0]
    )

    np.testing.assert_allclose(
        calculate_effective_efficiency(
            np.array([1.0])
        ),
        [0.65]
    )

    # Zero SINR must produce zero efficiency.

    np.testing.assert_allclose(
        calculate_effective_efficiency(
            np.array([0.0])
        ),
        [0.0]
    )

    # Very high SINR must respect the cap.

    np.testing.assert_allclose(
        calculate_effective_efficiency(
            np.array([1e10])
        ),
        [7.4063]
    )

    assert baseline.num_users == 500

    assert np.all(
        baseline.effective_efficiency > 0
    )

    assert np.all(
        baseline.effective_efficiency
        <= baseline.shannon_efficiency
    )

    assert np.all(
        baseline.effective_efficiency
        <= baseline.maximum_efficiency
    )

    assert np.all(
        half_load.effective_efficiency
        >= baseline.effective_efficiency - 1e-10
    )

    np.testing.assert_allclose(
        baseline.rate_per_prb_bps,
        baseline.effective_efficiency * 360000
    )

    print("\n[PASS] Shannon formula validated")
    print("[PASS] Efficiency factor validated")
    print("[PASS] Zero SINR validated")
    print("[PASS] Maximum efficiency cap validated")
    print("[PASS] Reduced interference validated")
    print("[PASS] PRB data rate validated")
    print("[PASS] Spectral efficiency module validated")


if __name__ == "__main__":
    main()
