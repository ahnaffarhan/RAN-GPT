
import time
import numpy as np

from src.config import load_config
from src.propagation.channel_cache import load_channel_cache


def main():

    config = load_config()

    start = time.perf_counter()
    cache = load_channel_cache(config=config)
    elapsed = time.perf_counter() - start

    print("Cache shape:", cache.shape)
    print("Total links:", cache.num_links)
    print("Macro stations:", cache.macro_station_ids)
    print("Small-cell candidates:", cache.small_station_ids)
    print(f"Loading time: {elapsed:.6f} seconds")

    # Baseline scenario
    baseline_ids = cache.get_active_station_ids()

    baseline = cache.get_propagation(
        model="sionna",
        active_station_ids=baseline_ids
    )

    print("\nBASELINE SCENARIO")
    print("Active stations:", baseline.station_ids)
    print("Matrix shape:", baseline.shape)

    # Expansion scenario
    expanded_ids = cache.get_active_station_ids(
        ["S1", "S5"]
    )

    expanded = cache.get_propagation(
        model="sionna",
        active_station_ids=expanded_ids
    )

    print("\nEXPANSION SCENARIO")
    print("Active stations:", expanded.station_ids)
    print("Matrix shape:", expanded.shape)

    # Analytical scenario
    analytical = cache.get_propagation(
        model="analytical",
        active_station_ids=expanded_ids
    )

    print("\nANALYTICAL SCENARIO")
    print("Model:", analytical.model_name)
    print("Matrix shape:", analytical.shape)

    # Validation
    assert cache.shape == (500, 22)
    assert baseline.shape == (500, 7)
    assert expanded.shape == (500, 9)
    assert analytical.shape == (500, 9)

    np.testing.assert_array_equal(
        baseline.path_gain_linear,
        expanded.path_gain_linear[:, :7]
    )

    print("\n[PASS] Existing channel gains preserved")
    print("[PASS] Channel cache loader validated")


if __name__ == "__main__":
    main()
