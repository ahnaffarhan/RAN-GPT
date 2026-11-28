
import time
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


config = load_config()

users = generate_users(config)[:10]

stations = (
    generate_macro_cells(config)[:2]
    + generate_small_cell_candidates(config)[:2]
)

geometry = calculate_link_geometry(
    users,
    stations
)

conditions = generate_link_conditions(
    geometry,
    stations,
    config
)

baseline = calculate_urban_propagation(
    geometry,
    conditions,
    stations,
    config
)

start = time.perf_counter()

result = calculate_sionna_propagation(
    users=users,
    base_stations=stations,
    config=config,
    conditions=conditions,
    device="cpu",
    chunk_size=32
)

elapsed = time.perf_counter() - start

print("\n" + "=" * 60)
print("SIONNA BACKEND RESULTS")
print("=" * 60)

print("Model:", result.model_name)
print("Shape:", result.shape)
print("Number of links:", result.num_links)
print("Station IDs:", result.station_ids)

print("\nCustom urban path loss (dB):")
print(np.round(baseline.path_loss_db, 2))

print("\nSionna effective channel loss (dB):")
print(np.round(result.path_loss_db, 2))

print("\nSionna linear channel gain:")
print(result.path_gain_linear)

print(
    "\nAverage custom path loss:",
    baseline.path_loss_db.mean()
)

print(
    "Average Sionna effective loss:",
    result.path_loss_db.mean()
)

print(f"Runtime: {elapsed:.3f} seconds")

assert result.shape == (10, 4)

assert result.user_ids == baseline.user_ids

assert result.station_ids == baseline.station_ids

assert np.all(
    np.isfinite(result.path_gain_linear)
)

assert np.all(
    result.path_gain_linear > 0
)

print("\n[PASS] Mixed-cell Sionna backend validated")
