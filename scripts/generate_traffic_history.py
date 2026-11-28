
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.config import load_config

from src.propagation.channel_cache import (
    load_channel_cache
)

from src.environment.traffic_history import (
    generate_traffic_history
)


def main():

    start = time.perf_counter()

    config = load_config()

    cache = load_channel_cache(
        config=config
    )

    dataframe, metadata = generate_traffic_history(

        cache=cache,

        config=config,

        start_time=datetime(
            2026, 8, 30, 0, 0
        )

    )

    print("\n" + "=" * 70)
    print("HISTORICAL TRAFFIC DATASET")
    print("=" * 70)

    for key, value in metadata.items():

        print(f"{key}: {value}")

    print("\nFIRST TEN RECORDS")

    print(
        dataframe.head(10).to_string(
            index=False
        )
    )

    print("\nDEMAND STATISTICS BY ZONE")

    print(
        dataframe.groupby("zone")[
            "demand_mbps"
        ].agg([
            "mean",
            "std",
            "min",
            "max"
        ]).round(2)
    )

    network_demand = dataframe.groupby(
        "timestamp"
    )["demand_mbps"].sum()

    print("\nNETWORK DEMAND STATISTICS")

    print(
        network_demand.describe().round(2)
    )

    # =====================================
    # Validate dataset dimensions
    # =====================================

    expected_timestamps = (
        config.traffic.history_days
        * 1440
        // config.traffic.interval_minutes
    )

    expected_rows = (
        expected_timestamps
        * len(metadata["zones"])
    )

    assert len(dataframe) == expected_rows

    assert (
        dataframe["timestamp"].nunique()
        == expected_timestamps
    )

    assert not dataframe.isna().any().any()

    assert not dataframe.duplicated(
        subset=["timestamp", "zone"]
    ).any()

    assert (
        dataframe["demand_mbps"] >= 0
    ).all()

    assert (
        dataframe["active_users"]
        <= dataframe["num_users"]
    ).all()

    # =====================================
    # Validate saved user-level data
    # =====================================

    output_dir = Path(
        "data/synthetic/traffic"
    )

    with np.load(
        output_dir / "user_traffic_history.npz",
        allow_pickle=False
    ) as data:

        user_demands = data["demand_mbps"]

        assert user_demands.shape == (
            expected_timestamps,
            cache.num_users
        )

        assert np.all(
            np.isfinite(user_demands)
        )

        assert np.all(
            user_demands >= 0
        )

        np.testing.assert_array_equal(
            data["user_ids"],
            np.asarray(cache.user_ids)
        )

        np.testing.assert_array_equal(
            data["timestamps"],
            network_demand.index.to_numpy(
                dtype="datetime64[ns]"
            )
        )

        # Validate total traffic conservation.

        np.testing.assert_allclose(

            user_demands.sum(
                axis=1,
                dtype=np.float64
            ),

            network_demand.to_numpy(),

            rtol=1e-6,

            atol=1e-4

        )

        # Validate geographical aggregation.

        for zone in metadata["zones"]:

            mask = data["user_zones"] == zone

            expected_zone_demand = (
                user_demands[:, mask].sum(
                    axis=1,
                    dtype=np.float64
                )
            )

            actual_zone_demand = (
                dataframe[
                    dataframe["zone"] == zone
                ]
                .sort_values("timestamp")[
                    "demand_mbps"
                ]
                .to_numpy()
            )

            np.testing.assert_allclose(
                expected_zone_demand,
                actual_zone_demand,
                rtol=1e-6,
                atol=1e-4
            )

    print("\nGENERATED FILES")

    for path in sorted(
        output_dir.iterdir()
    ):

        size_mb = (
            path.stat().st_size
            / (1024 ** 2)
        )

        print(
            f"{path.name}: "
            f"{size_mb:.3f} MB"
        )

    print(
        f"\nTotal runtime: "
        f"{time.perf_counter() - start:.2f} seconds"
    )

    print("\n[PASS] Historical dimensions validated")
    print("[PASS] Timestamp uniqueness validated")
    print("[PASS] Traffic demand bounds validated")
    print("[PASS] User ordering validated")
    print("[PASS] Timestamp alignment validated")
    print("[PASS] Network traffic conservation validated")
    print("[PASS] Geographical aggregation validated")
    print("[PASS] Historical traffic dataset validated")


if __name__ == "__main__":
    main()
