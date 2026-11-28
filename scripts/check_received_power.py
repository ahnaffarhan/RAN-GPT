
import numpy as np

from src.config import load_config

from src.propagation.channel_cache import (
    load_channel_cache
)

from src.digital_twin.received_power import (
    calculate_received_power,
    dbm_to_watts,
    watts_to_dbm
)


def main():

    config = load_config()

    cache = load_channel_cache(
        config=config
    )

    # Validate unit conversions

    assert np.isclose(
        dbm_to_watts(30),
        1.0
    )

    assert np.isclose(
        watts_to_dbm(1.0),
        30.0
    )

    print("[PASS] Power conversions validated")

    # Baseline scenario

    baseline = calculate_received_power(
        cache=cache,
        model="sionna"
    )

    print("\nBASELINE NETWORK")

    print("Shape:", baseline.shape)
    print("Number of links:", baseline.num_links)
    print("Stations:", baseline.station_ids)

    print("\nTransmit power per PRB (dBm):")

    print(
        watts_to_dbm(
            baseline.transmit_power_prb_watts
        )
    )

    print("\nFirst five users:")
    print("Received power per PRB (dBm):")

    print(
        np.round(
            baseline.received_power_prb_dbm[:5],
            2
        )
    )

    print(
        "\nMinimum received power per PRB:",
        baseline.received_power_prb_dbm.min()
    )

    print(
        "Maximum received power per PRB:",
        baseline.received_power_prb_dbm.max()
    )

    strongest_power = np.max(
        baseline.received_power_prb_dbm,
        axis=1
    )

    print(
        "Median strongest received power per PRB:",
        np.median(strongest_power)
    )

    # Expansion scenario

    expanded_ids = cache.get_active_station_ids(
        ["S1", "S5"]
    )

    expanded = calculate_received_power(
        cache=cache,
        active_station_ids=expanded_ids,
        model="sionna"
    )

    print("\nEXPANDED NETWORK")

    print("Shape:", expanded.shape)
    print("Stations:", expanded.station_ids)

    print("\nTransmit power per PRB (dBm):")

    print(
        watts_to_dbm(
            expanded.transmit_power_prb_watts
        )
    )

    # Validate scenario consistency

    assert baseline.shape == (500, 7)
    assert expanded.shape == (500, 9)

    np.testing.assert_array_equal(
        baseline.received_power_prb_watts,
        expanded.received_power_prb_watts[:, :7]
    )

    # Validate logarithmic calculation

    propagation = cache.get_propagation(
        model="sionna"
    )

    indices = cache.get_station_indices(
        baseline.station_ids
    )

    expected_dbm = (
        cache.station_transmit_power_dbm[indices]
        - 10.0 * np.log10(
            cache.station_num_prbs[indices]
        )
    )[None, :] - propagation.path_loss_db

    np.testing.assert_allclose(
        baseline.received_power_prb_dbm,
        expected_dbm,
        rtol=1e-10,
        atol=1e-10
    )

    print("\n[PASS] Existing received powers preserved")
    print("[PASS] Linear and dB calculations agree")
    print("[PASS] Received power module validated")


if __name__ == "__main__":
    main()
