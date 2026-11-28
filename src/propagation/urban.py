
"""
RAN-GPT Urban Propagation Module.

Implements statistical LOS probabilities for
3GPP TR 38.901 Urban Macro and Urban Micro
scenarios with low-height user equipment.
"""

from dataclasses import dataclass

import numpy as np

from src.config import NetworkConfig
from src.environment.topology import BaseStation
from src.propagation.geometry import LinkGeometry


@dataclass(frozen=True)
class LinkConditions:

    user_ids: tuple[str, ...]
    station_ids: tuple[str, ...]

    los_probability: np.ndarray
    is_los: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.is_los.shape

    @property
    def num_los(self) -> int:
        return int(np.count_nonzero(self.is_los))

    @property
    def num_nlos(self) -> int:
        return self.is_los.size - self.num_los

    @property
    def los_fraction(self) -> float:
        return float(self.is_los.mean())


def calculate_los_probability(
    distance_2d_m: np.ndarray,
    cell_type: str
) -> np.ndarray:

    distances = np.asarray(
        distance_2d_m,
        dtype=np.float64
    )

    if not np.all(np.isfinite(distances)):
        raise ValueError(
            "Distances must be finite."
        )

    if np.any(distances < 0):
        raise ValueError(
            "Distances cannot be negative."
        )

    if cell_type == "macro":
        decay_distance = 63.0

    elif cell_type == "small":
        decay_distance = 36.0

    else:
        raise ValueError(
            f"Unsupported cell type: {cell_type}"
        )

    # Prevent division by zero
    safe_distances = np.maximum(
        distances, 1e-9
    )

    exponential = np.exp(
        -safe_distances / decay_distance
    )

    probability = (
        np.minimum(
            18.0 / safe_distances, 1.0
        )
        * (1.0 - exponential)
        + exponential
    )

    return np.clip(
        probability, 0.0, 1.0
    )


def generate_link_conditions(
    geometry: LinkGeometry,
    base_stations: list[BaseStation],
    config: NetworkConfig
) -> LinkConditions:

    station_ids = tuple(
        station.station_id
        for station in base_stations
    )

    if station_ids != geometry.station_ids:
        raise ValueError(
            "Base station order does not match geometry."
        )

    if config.users.antenna_height_m > 13.0:
        raise ValueError(
            "The simplified UMa LOS model requires "
            "user heights of at most 13 metres."
        )

    # Independent random stream for propagation
    seed = np.random.SeedSequence([
        config.simulation.random_seed,
        101
    ])

    rng = np.random.default_rng(seed)

    probabilities = np.empty(
        geometry.shape,
        dtype=np.float64
    )

    for index, station in enumerate(base_stations):

        probabilities[:, index] = (
            calculate_los_probability(
                geometry.distance_2d_m[:, index],
                station.cell_type
            )
        )

    random_values = rng.random(
        geometry.shape
    )

    is_los = random_values < probabilities

    return LinkConditions(
        user_ids=geometry.user_ids,
        station_ids=geometry.station_ids,
        los_probability=probabilities,
        is_los=is_los
    )



def calculate_breakpoint_distance(
    frequency_hz: float,
    bs_height_m: float,
    user_height_m: float,
    environment_height_m: float = 1.0
) -> float:

    from scipy.constants import speed_of_light

    effective_bs_height = (
        bs_height_m - environment_height_m
    )

    effective_user_height = (
        user_height_m - environment_height_m
    )

    if (
        effective_bs_height <= 0
        or effective_user_height <= 0
    ):
        raise ValueError(
            "Effective antenna heights must be positive."
        )

    if not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError(
            "Frequency must be finite and positive."
        )

    return (
        4.0
        * effective_bs_height
        * effective_user_height
        * frequency_hz
        / speed_of_light
    )


def calculate_urban_path_loss(
    distance_2d_m: np.ndarray,
    frequency_hz: float,
    bs_height_m: float,
    user_height_m: float,
    cell_type: str,
    is_los: np.ndarray
) -> np.ndarray:

    distance_2d_m = np.asarray(
        distance_2d_m,
        dtype=np.float64
    )

    is_los = np.asarray(
        is_los,
        dtype=bool
    )

    if distance_2d_m.shape != is_los.shape:
        raise ValueError(
            "Distance and LOS arrays must have matching shapes."
        )

    if not np.all(np.isfinite(distance_2d_m)):
        raise ValueError(
            "Distances must be finite."
        )

    if np.any(distance_2d_m < 0):
        raise ValueError(
            "Distances cannot be negative."
        )

    if np.any(distance_2d_m > 5000.0):
        raise ValueError(
            "Distance exceeds the supported model range."
        )

    if not 0.5e9 <= frequency_hz <= 100e9:
        raise ValueError(
            "Frequency is outside the supported range."
        )

    if not 1.5 <= user_height_m <= 13.0:
        raise ValueError(
            "Unsupported user antenna height."
        )

    if cell_type == "macro":
        expected_height = 25.0

    elif cell_type == "small":
        expected_height = 10.0

    else:
        raise ValueError(
            f"Unsupported cell type: {cell_type}"
        )

    if not np.isclose(bs_height_m, expected_height):
        raise ValueError(
            "Base station height does not match "
            "the selected urban scenario."
        )

    # Convert Hz to GHz for path loss equations
    frequency_ghz = frequency_hz / 1e9

    # Apply the model's minimum horizontal distance
    d2d = np.maximum(distance_2d_m, 10.0)

    height_difference = (
        bs_height_m - user_height_m
    )

    # Recalculate 3D distance after distance clipping
    d3d = np.sqrt(
        d2d ** 2 + height_difference ** 2
    )

    breakpoint = calculate_breakpoint_distance(
        frequency_hz=frequency_hz,
        bs_height_m=bs_height_m,
        user_height_m=user_height_m
    )

    log_distance = np.log10(d3d)

    log_frequency = np.log10(frequency_ghz)

    breakpoint_term = np.log10(
        breakpoint ** 2
        + height_difference ** 2
    )

    if cell_type == "macro":

        los_before = (
            28.0
            + 22.0 * log_distance
            + 20.0 * log_frequency
        )

        los_after = (
            28.0
            + 40.0 * log_distance
            + 20.0 * log_frequency
            - 9.0 * breakpoint_term
        )

        nlos_candidate = (
            13.54
            + 39.08 * log_distance
            + 20.0 * log_frequency
            - 0.6 * (user_height_m - 1.5)
        )

    else:

        los_before = (
            32.4
            + 21.0 * log_distance
            + 20.0 * log_frequency
        )

        los_after = (
            32.4
            + 40.0 * log_distance
            + 20.0 * log_frequency
            - 9.5 * breakpoint_term
        )

        nlos_candidate = (
            22.4
            + 35.3 * log_distance
            + 21.3 * log_frequency
            - 0.3 * (user_height_m - 1.5)
        )

    # Select LOS equation based on breakpoint
    los_path_loss = np.where(
        d2d <= breakpoint,
        los_before,
        los_after
    )

    # Ensure NLOS attenuation is not below LOS
    nlos_path_loss = np.maximum(
        los_path_loss,
        nlos_candidate
    )

    # Select propagation equation for every link
    path_loss = np.where(
        is_los,
        los_path_loss,
        nlos_path_loss
    )

    return path_loss


def calculate_urban_propagation(
    geometry: LinkGeometry,
    conditions: LinkConditions,
    base_stations: list[BaseStation],
    config: NetworkConfig
):

    from src.propagation.path_loss import (
        PropagationResult,
        path_loss_to_gain
    )

    station_ids = tuple(
        station.station_id
        for station in base_stations
    )

    if station_ids != geometry.station_ids:
        raise ValueError(
            "Base station order does not match geometry."
        )

    if conditions.station_ids != geometry.station_ids:
        raise ValueError(
            "LOS station IDs do not match geometry."
        )

    if conditions.user_ids != geometry.user_ids:
        raise ValueError(
            "LOS user IDs do not match geometry."
        )

    if conditions.shape != geometry.shape:
        raise ValueError(
            "LOS matrix shape does not match geometry."
        )

    path_loss_db = np.empty(
        geometry.shape,
        dtype=np.float64
    )

    for index, station in enumerate(base_stations):

        path_loss_db[:, index] = (
            calculate_urban_path_loss(
                distance_2d_m=(
                    geometry.distance_2d_m[:, index]
                ),
                frequency_hz=(
                    config.radio.carrier_frequency_hz
                ),
                bs_height_m=station.z_m,
                user_height_m=(
                    config.users.antenna_height_m
                ),
                cell_type=station.cell_type,
                is_los=conditions.is_los[:, index]
            )
        )

    path_gain_linear = path_loss_to_gain(
        path_loss_db
    )

    return PropagationResult(
        user_ids=geometry.user_ids,
        station_ids=geometry.station_ids,
        model_name="3gpp_urban",
        path_loss_db=path_loss_db,
        path_gain_linear=path_gain_linear
    )
