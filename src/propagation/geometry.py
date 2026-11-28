
"""
RAN-GPT Propagation Geometry Module.

Calculates vectorized 2D and 3D distances
between mobile users and base stations.
"""

from dataclasses import dataclass

import numpy as np

from src.environment.topology import BaseStation
from src.environment.users import UserEquipment


@dataclass(frozen=True)
class LinkGeometry:

    user_ids: tuple[str, ...]
    station_ids: tuple[str, ...]

    distance_2d_m: np.ndarray
    distance_3d_m: np.ndarray
    height_difference_m: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.distance_3d_m.shape

    @property
    def num_links(self) -> int:
        return self.distance_3d_m.size


def calculate_link_geometry(
    users: list[UserEquipment],
    base_stations: list[BaseStation]
) -> LinkGeometry:

    if not users:
        raise ValueError("User list cannot be empty.")

    if not base_stations:
        raise ValueError(
            "Base station list cannot be empty."
        )

    # User coordinate matrix: (U, 3)
    user_positions = np.array(
        [user.position for user in users],
        dtype=np.float64
    )

    # Base station coordinate matrix: (B, 3)
    station_positions = np.array(
        [station.position for station in base_stations],
        dtype=np.float64
    )

    # Coordinate differences: (U, B, 3)
    differences = (
        user_positions[:, np.newaxis, :]
        - station_positions[np.newaxis, :, :]
    )

    # Horizontal distance
    distance_2d = np.linalg.norm(
        differences[:, :, :2],
        axis=2
    )

    # Three-dimensional distance
    distance_3d = np.linalg.norm(
        differences,
        axis=2
    )

    # Absolute vertical distance
    height_difference = np.abs(
        differences[:, :, 2]
    )

    return LinkGeometry(
        user_ids=tuple(
            user.user_id for user in users
        ),
        station_ids=tuple(
            station.station_id
            for station in base_stations
        ),
        distance_2d_m=distance_2d,
        distance_3d_m=distance_3d,
        height_difference_m=height_difference
    )
