
"""
RAN-GPT Path Loss Module.

Implements wireless propagation models
for network capacity simulations.
"""

from dataclasses import dataclass

import numpy as np
from scipy.constants import speed_of_light

from src.config import NetworkConfig
from src.propagation.geometry import LinkGeometry


@dataclass(frozen=True)
class PropagationResult:

    user_ids: tuple[str, ...]
    station_ids: tuple[str, ...]

    model_name: str

    path_loss_db: np.ndarray
    path_gain_linear: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.path_loss_db.shape

    @property
    def num_links(self) -> int:
        return self.path_loss_db.size


def free_space_path_loss(
    distance_m: np.ndarray,
    frequency_hz: float
) -> np.ndarray:

    distance_m = np.asarray(
        distance_m,
        dtype=np.float64
    )

    if not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError(
            "Carrier frequency must be finite and positive."
        )

    if not np.all(np.isfinite(distance_m)):
        raise ValueError(
            "Distances must be finite."
        )

    if np.any(distance_m <= 0):
        raise ValueError(
            "Distances must be positive."
        )

    wavelength_m = speed_of_light / frequency_hz

    path_loss_db = 20.0 * np.log10(
        (4.0 * np.pi * distance_m) / wavelength_m
    )

    return path_loss_db


def path_loss_to_gain(
    path_loss_db: np.ndarray
) -> np.ndarray:

    return np.power(
        10.0,
        -np.asarray(path_loss_db, dtype=np.float64) / 10.0
    )


def calculate_free_space_propagation(
    geometry: LinkGeometry,
    config: NetworkConfig
) -> PropagationResult:

    path_loss_db = free_space_path_loss(
        distance_m=geometry.distance_3d_m,
        frequency_hz=config.radio.carrier_frequency_hz
    )

    path_gain_linear = path_loss_to_gain(
        path_loss_db
    )

    return PropagationResult(
        user_ids=geometry.user_ids,
        station_ids=geometry.station_ids,
        model_name="free_space",
        path_loss_db=path_loss_db,
        path_gain_linear=path_gain_linear
    )
