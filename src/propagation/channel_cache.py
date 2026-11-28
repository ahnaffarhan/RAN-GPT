
"""
Channel cache loading and scenario selection.

Provides a common interface for analytical
and Sionna PHY propagation data.
"""

import json
from pathlib import Path
from dataclasses import dataclass

import numpy as np

from src.config import NetworkConfig
from src.propagation.path_loss import PropagationResult


@dataclass(frozen=True)
class ChannelCache:

    user_ids: tuple[str, ...]
    station_ids: tuple[str, ...]

    user_positions: np.ndarray
    station_positions: np.ndarray

    user_zones: np.ndarray
    station_types: np.ndarray

    station_transmit_power_dbm: np.ndarray
    station_num_prbs: np.ndarray

    distance_2d_m: np.ndarray
    distance_3d_m: np.ndarray

    is_los: np.ndarray
    los_probability: np.ndarray

    analytical_path_loss_db: np.ndarray
    analytical_path_gain_linear: np.ndarray

    sionna_effective_loss_db: np.ndarray
    sionna_path_gain_linear: np.ndarray

    metadata: dict

    @property
    def shape(self) -> tuple[int, int]:

        return self.sionna_path_gain_linear.shape

    @property
    def num_users(self) -> int:

        return len(self.user_ids)

    @property
    def num_stations(self) -> int:

        return len(self.station_ids)

    @property
    def num_links(self) -> int:

        return self.num_users * self.num_stations

    @property
    def macro_station_ids(self) -> tuple[str, ...]:

        return tuple(
            station_id
            for station_id, station_type in zip(
                self.station_ids,
                self.station_types
            )
            if station_type == "macro"
        )

    @property
    def small_station_ids(self) -> tuple[str, ...]:

        return tuple(
            station_id
            for station_id, station_type in zip(
                self.station_ids,
                self.station_types
            )
            if station_type == "small"
        )

    def get_station_indices(
        self,
        station_ids: list[str] | tuple[str, ...]
    ) -> np.ndarray:

        if not station_ids:
            raise ValueError(
                "At least one station is required."
            )

        if len(set(station_ids)) != len(station_ids):
            raise ValueError(
                "Duplicate station IDs are not allowed."
            )

        index_map = {
            station_id: index
            for index, station_id in enumerate(
                self.station_ids
            )
        }

        unknown = set(station_ids) - set(index_map)

        if unknown:
            raise ValueError(
                f"Unknown station IDs: {sorted(unknown)}"
            )

        return np.array(
            [
                index_map[station_id]
                for station_id in station_ids
            ],
            dtype=int
        )

    def get_active_station_ids(
        self,
        deployed_small_cells: list[str] | None = None
    ) -> tuple[str, ...]:

        deployed_small_cells = (
            [] if deployed_small_cells is None
            else deployed_small_cells
        )

        if len(set(deployed_small_cells)) != len(
            deployed_small_cells
        ):
            raise ValueError(
                "Duplicate small-cell deployments."
            )

        invalid = (
            set(deployed_small_cells)
            - set(self.small_station_ids)
        )

        if invalid:
            raise ValueError(
                f"Invalid small-cell candidates: "
                f"{sorted(invalid)}"
            )

        return (
            self.macro_station_ids
            + tuple(deployed_small_cells)
        )

    def get_propagation(
        self,
        model: str = "sionna",
        active_station_ids: (
            list[str] | tuple[str, ...] | None
        ) = None
    ) -> PropagationResult:

        if active_station_ids is None:

            active_station_ids = (
                self.macro_station_ids
            )

        indices = self.get_station_indices(
            active_station_ids
        )

        if model == "sionna":

            losses = self.sionna_effective_loss_db
            gains = self.sionna_path_gain_linear

            model_name = "sionna_phy_3gpp"

        elif model == "analytical":

            losses = self.analytical_path_loss_db
            gains = self.analytical_path_gain_linear

            model_name = "3gpp_urban"

        else:

            raise ValueError(
                f"Unsupported propagation model: {model}"
            )

        return PropagationResult(
            user_ids=self.user_ids,
            station_ids=tuple(active_station_ids),
            model_name=model_name,
            path_loss_db=losses[:, indices],
            path_gain_linear=gains[:, indices]
        )


def validate_channel_cache(
    cache: ChannelCache
) -> None:

    expected_shape = (
        cache.num_users,
        cache.num_stations
    )

    matrices = {
        "distance_2d_m": cache.distance_2d_m,
        "distance_3d_m": cache.distance_3d_m,
        "is_los": cache.is_los,
        "los_probability": cache.los_probability,
        "analytical_path_loss_db":
            cache.analytical_path_loss_db,
        "analytical_path_gain_linear":
            cache.analytical_path_gain_linear,
        "sionna_effective_loss_db":
            cache.sionna_effective_loss_db,
        "sionna_path_gain_linear":
            cache.sionna_path_gain_linear
    }

    for name, matrix in matrices.items():

        if matrix.shape != expected_shape:
            raise ValueError(
                f"Invalid matrix shape: {name}"
            )

        if not np.all(np.isfinite(matrix)):
            raise ValueError(
                f"Non-finite values in {name}"
            )

    if len(set(cache.user_ids)) != cache.num_users:
        raise ValueError("Duplicate user IDs.")

    if len(set(cache.station_ids)) != cache.num_stations:
        raise ValueError("Duplicate station IDs.")

    if cache.user_positions.shape != (
        cache.num_users, 3
    ):
        raise ValueError("Invalid user positions.")

    if cache.station_positions.shape != (
        cache.num_stations, 3
    ):
        raise ValueError("Invalid station positions.")

    for positions in (
        cache.user_positions,
        cache.station_positions
    ):
        if not np.all(np.isfinite(positions)):
            raise ValueError("Non-finite positions.")

    if cache.user_zones.shape != (cache.num_users,):
        raise ValueError("Invalid user zones.")

    station_arrays = (
        cache.station_types,
        cache.station_transmit_power_dbm,
        cache.station_num_prbs
    )

    for array in station_arrays:

        if array.shape != (cache.num_stations,):
            raise ValueError(
                "Invalid station parameter dimensions."
            )

    if not np.all(
        np.isin(cache.station_types, ["macro", "small"])
    ):
        raise ValueError("Invalid station types.")

    if not np.all(
        np.isfinite(cache.station_transmit_power_dbm)
    ):
        raise ValueError("Invalid transmit powers.")

    if not np.all(
        np.isfinite(cache.station_num_prbs)
    ) or np.any(cache.station_num_prbs <= 0):
        raise ValueError("Invalid PRB counts.")

    if np.any(cache.analytical_path_gain_linear <= 0):
        raise ValueError(
            "Invalid analytical channel gains."
        )

    if np.any(cache.sionna_path_gain_linear <= 0):
        raise ValueError(
            "Invalid Sionna channel gains."
        )

    if np.any(cache.los_probability < 0) or np.any(
        cache.los_probability > 1
    ):
        raise ValueError("Invalid LOS probabilities.")

    for losses, gains in (
        (
            cache.analytical_path_loss_db,
            cache.analytical_path_gain_linear
        ),
        (
            cache.sionna_effective_loss_db,
            cache.sionna_path_gain_linear
        )
    ):

        if not np.allclose(
            losses,
            -10.0 * np.log10(gains),
            rtol=1e-8,
            atol=1e-8
        ):
            raise ValueError(
                "Channel gain and loss inconsistency."
            )

    if cache.metadata["matrix_shape"] != list(
        expected_shape
    ):
        raise ValueError(
            "Metadata matrix shape mismatch."
        )


def load_channel_cache(
    cache_dir: str | Path = (
        "data/processed/channel_cache"
    ),
    config: NetworkConfig | None = None
) -> ChannelCache:

    cache_dir = Path(cache_dir)

    cache_path = cache_dir / "channel_gains.npz"

    metadata_path = cache_dir / "metadata.json"

    if not cache_path.exists():
        raise FileNotFoundError(cache_path)

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    with metadata_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if config is not None:

        current_configuration = config.model_dump(
            mode="json"
        )

        if metadata["configuration"] != (
            current_configuration
        ):
            raise ValueError(
                "Configuration differs from cached "
                "configuration. Regenerate the cache."
            )

    with np.load(
        cache_path,
        allow_pickle=False
    ) as data:

        cache = ChannelCache(

            user_ids=tuple(
                data["user_ids"].tolist()
            ),

            station_ids=tuple(
                data["station_ids"].tolist()
            ),

            user_positions=data["user_positions"],

            station_positions=data["station_positions"],

            user_zones=data["user_zones"],

            station_types=data["station_types"],

            station_transmit_power_dbm=(
                data["station_transmit_power_dbm"]
            ),

            station_num_prbs=(
                data["station_num_prbs"]
            ),

            distance_2d_m=data["distance_2d_m"],

            distance_3d_m=data["distance_3d_m"],

            is_los=data["is_los"],

            los_probability=data["los_probability"],

            analytical_path_loss_db=(
                data["analytical_path_loss_db"]
            ),

            analytical_path_gain_linear=(
                data["analytical_path_gain_linear"]
            ),

            sionna_effective_loss_db=(
                data["sionna_effective_loss_db"]
            ),

            sionna_path_gain_linear=(
                data["sionna_path_gain_linear"]
            ),

            metadata=metadata
        )

    validate_channel_cache(cache)

    return cache
