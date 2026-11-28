
"""
RAN-GPT: Full-scale channel generation.

Generate and cache the complete Sionna PHY
channel gain matrix for the heterogeneous
urban network.
"""

import time
import json
from pathlib import Path
from importlib.metadata import version

import numpy as np

from src.config import load_config

from src.environment.topology import (
    generate_macro_cells,
    generate_small_cell_candidates
)

from src.environment.users import generate_users

from src.propagation.geometry import (
    calculate_link_geometry
)

from src.propagation.urban import (
    generate_link_conditions,
    calculate_urban_propagation
)

from src.propagation.sionna_backend import (
    calculate_sionna_propagation
)


def main():

    print("=" * 65)
    print("RAN-GPT: FULL NETWORK CHANNEL GENERATION")
    print("=" * 65)

    total_start = time.perf_counter()

    # =====================================
    # 1. Load configuration
    # =====================================

    config = load_config()

    print("\n[1] Configuration loaded")

    print(
        "Random seed:",
        config.simulation.random_seed
    )

    # =====================================
    # 2. Generate network environment
    # =====================================

    users = generate_users(config)

    macro_cells = generate_macro_cells(config)

    small_cells = generate_small_cell_candidates(
        config
    )

    stations = macro_cells + small_cells

    print("\n[2] Network environment")

    print("Users:", len(users))
    print("Macro cells:", len(macro_cells))
    print("Small-cell candidates:", len(small_cells))
    print("Total potential stations:", len(stations))

    print(
        "Total wireless links:",
        len(users) * len(stations)
    )

    # =====================================
    # 3. Calculate link geometry
    # =====================================

    geometry = calculate_link_geometry(
        users,
        stations
    )

    print("\n[3] Link geometry")

    print("Geometry shape:", geometry.shape)

    # =====================================
    # 4. Generate common LOS conditions
    # =====================================

    conditions = generate_link_conditions(
        geometry,
        stations,
        config
    )

    print("\n[4] Link conditions")

    print("LOS links:", conditions.num_los)
    print("NLOS links:", conditions.num_nlos)

    print(
        f"LOS percentage: "
        f"{conditions.los_fraction * 100:.2f}%"
    )

    # =====================================
    # 5. Generate analytical baseline
    # =====================================

    baseline_start = time.perf_counter()

    baseline = calculate_urban_propagation(
        geometry,
        conditions,
        stations,
        config
    )

    baseline_runtime = (
        time.perf_counter() - baseline_start
    )

    print("\n[5] Analytical propagation")

    print("Model:", baseline.model_name)

    print(
        f"Runtime: {baseline_runtime:.4f} seconds"
    )

    # =====================================
    # 6. Generate Sionna channels
    # =====================================

    print("\n[6] Sionna PHY propagation")

    sionna_start = time.perf_counter()

    propagation = calculate_sionna_propagation(
        users=users,
        base_stations=stations,
        config=config,
        conditions=conditions,
        device="cpu",
        chunk_size=32
    )

    sionna_runtime = (
        time.perf_counter() - sionna_start
    )

    print(
        f"Sionna runtime: "
        f"{sionna_runtime:.4f} seconds"
    )

    # =====================================
    # 7. Validate complete channel matrix
    # =====================================

    expected_shape = (
        len(users),
        len(stations)
    )

    assert propagation.shape == expected_shape

    assert propagation.user_ids == baseline.user_ids

    assert (
        propagation.station_ids
        == baseline.station_ids
    )

    assert np.all(
        np.isfinite(propagation.path_gain_linear)
    )

    assert np.all(
        propagation.path_gain_linear > 0
    )

    print("\n[PASS] Full channel matrix validated")

    # =====================================
    # 8. Compare propagation models
    # =====================================

    difference_db = (
        propagation.path_loss_db
        - baseline.path_loss_db
    )

    mae_db = np.mean(
        np.abs(difference_db)
    )

    rmse_db = np.sqrt(
        np.mean(difference_db ** 2)
    )

    print("\n[7] Propagation comparison")

    print(
        f"Custom mean loss: "
        f"{baseline.path_loss_db.mean():.2f} dB"
    )

    print(
        f"Sionna mean effective loss: "
        f"{propagation.path_loss_db.mean():.2f} dB"
    )

    print(
        f"Mean signed difference: "
        f"{difference_db.mean():.2f} dB"
    )

    print(f"MAE between models: {mae_db:.2f} dB")

    print(f"RMSE between models: {rmse_db:.2f} dB")

    print(
        f"Minimum effective loss: "
        f"{propagation.path_loss_db.min():.2f} dB"
    )

    print(
        f"Maximum effective loss: "
        f"{propagation.path_loss_db.max():.2f} dB"
    )

    # =====================================
    # 9. Create cache directory
    # =====================================

    output_dir = Path(
        "data/processed/channel_cache"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    cache_path = output_dir / "channel_gains.npz"

    # =====================================
    # 10. Save channel data
    # =====================================

    np.savez_compressed(
        cache_path,

        user_ids=np.array(
            propagation.user_ids
        ),

        station_ids=np.array(
            propagation.station_ids
        ),

        user_positions=np.array(
            [user.position for user in users]
        ),

        station_positions=np.array(
            [station.position for station in stations]
        ),

        user_zones=np.array(
            [user.zone for user in users]
        ),

        station_types=np.array(
            [station.cell_type for station in stations]
        ),

        station_transmit_power_dbm=np.array(
            [
                station.transmit_power_dbm
                for station in stations
            ]
        ),

        station_num_prbs=np.array(
            [station.num_prbs for station in stations]
        ),

        distance_2d_m=geometry.distance_2d_m,

        distance_3d_m=geometry.distance_3d_m,

        is_los=conditions.is_los,

        los_probability=conditions.los_probability,

        analytical_path_loss_db=(
            baseline.path_loss_db
        ),

        analytical_path_gain_linear=(
            baseline.path_gain_linear
        ),

        sionna_effective_loss_db=(
            propagation.path_loss_db
        ),

        sionna_path_gain_linear=(
            propagation.path_gain_linear
        )
    )

    # =====================================
    # 11. Save simulation metadata
    # =====================================

    metadata = {
        "simulation_name": config.simulation.name,
        "random_seed": config.simulation.random_seed,
        "configuration": config.model_dump(mode="json"),
        "num_users": len(users),
        "num_macro_cells": len(macro_cells),
        "num_small_cell_candidates": len(small_cells),
        "num_links": propagation.num_links,
        "matrix_shape": list(propagation.shape),
        "carrier_frequency_hz": (
            config.radio.carrier_frequency_hz
        ),
        "occupied_bandwidth_hz": (
            config.radio.occupied_bandwidth_hz
        ),
        "sionna_version": version("sionna"),
        "torch_version": version("torch"),
        "numpy_version": version("numpy"),
        "device": "cpu",
        "spec_version": "19.2",
        "antenna_configuration": "SISO",
        "antenna_pattern": "omni",
        "polarization": "V",
        "all_users_outdoor": True,
        "all_users_stationary": True,
        "shadow_fading_enabled": True,
        "spatial_consistency_enabled": False,
        "num_time_samples": 1,
        "frequency_chunk_size": 32,
        "analytical_runtime_seconds": baseline_runtime,
        "sionna_runtime_seconds": sionna_runtime,
        "mean_difference_db": float(
            difference_db.mean()
        ),
        "mae_db": float(mae_db),
        "rmse_db": float(rmse_db)
    }

    metadata_path = output_dir / "metadata.json"

    with metadata_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # =====================================
    # 12. Verify saved cache
    # =====================================

    with np.load(
        cache_path,
        allow_pickle=False
    ) as saved:

        np.testing.assert_array_equal(
            saved["sionna_path_gain_linear"],
            propagation.path_gain_linear
        )

        np.testing.assert_array_equal(
            saved["station_ids"],
            np.array(propagation.station_ids)
        )

        np.testing.assert_array_equal(
            saved["user_ids"],
            np.array(propagation.user_ids)
        )

    print("\n[PASS] Saved cache verified")

    # =====================================
    # 13. Final summary
    # =====================================

    total_runtime = (
        time.perf_counter() - total_start
    )

    print("\n" + "=" * 65)
    print("CHANNEL GENERATION COMPLETE")
    print("=" * 65)

    print("Matrix shape:", propagation.shape)

    print("Total links:", propagation.num_links)

    print("Cache file:", cache_path)

    print("Metadata file:", metadata_path)

    print(
        f"Cache size: "
        f"{cache_path.stat().st_size / 1024:.2f} KB"
    )

    print(
        f"Total runtime: "
        f"{total_runtime:.4f} seconds"
    )

    print("\n[PASS] Full network channel cache ready")


if __name__ == "__main__":
    main()
