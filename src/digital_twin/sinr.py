
"""
Thermal noise, inter-cell interference and SINR
calculations for RAN-GPT.
"""

from dataclasses import dataclass

import numpy as np

from src.config import NetworkConfig

from src.digital_twin.received_power import (
    ReceivedPowerResult,
    dbm_to_watts
)

from src.digital_twin.association import (
    AssociationResult
)


def calculate_thermal_noise_dbm(
    bandwidth_hz: float,
    noise_figure_db: float = 7.0,
    noise_density_dbm_hz: float = -174.0
) -> float:

    if not np.isfinite(bandwidth_hz) or bandwidth_hz <= 0:
        raise ValueError(
            "Bandwidth must be finite and positive."
        )

    if not np.isfinite(noise_figure_db) or noise_figure_db < 0:
        raise ValueError(
            "Invalid noise figure."
        )

    if not np.isfinite(noise_density_dbm_hz):
        raise ValueError(
            "Noise density must be finite."
        )

    return float(
        noise_density_dbm_hz
        + 10.0 * np.log10(bandwidth_hz)
        + noise_figure_db
    )


@dataclass(frozen=True)
class SINRResult:

    user_ids: tuple[str, ...]
    station_ids: tuple[str, ...]

    serving_station_indices: np.ndarray

    signal_power_watts: np.ndarray
    interference_power_watts: np.ndarray

    noise_power_watts: float
    noise_power_dbm: float

    sinr_linear: np.ndarray
    sinr_db: np.ndarray

    snr_linear: np.ndarray
    snr_db: np.ndarray

    cell_activity_factors: np.ndarray

    @property
    def num_users(self) -> int:

        return len(self.user_ids)

    @property
    def median_sinr_db(self) -> float:

        return float(
            np.median(self.sinr_db)
        )

    @property
    def fifth_percentile_sinr_db(self) -> float:

        return float(
            np.percentile(self.sinr_db, 5)
        )

    @property
    def mean_sinr_db(self) -> float:

        return float(
            np.mean(self.sinr_db)
        )


def calculate_sinr(
    received_power: ReceivedPowerResult,
    association: AssociationResult,
    config: NetworkConfig,
    cell_activity_factors: np.ndarray | None = None
) -> SINRResult:

    # Validate user and station ordering

    if received_power.user_ids != association.user_ids:
        raise ValueError(
            "User IDs do not match."
        )

    if received_power.station_ids != association.station_ids:
        raise ValueError(
            "Station IDs do not match."
        )

    powers = received_power.received_power_prb_watts

    num_users, num_stations = powers.shape

    if num_users == 0 or num_stations == 0:
        raise ValueError(
            "Empty received power matrix."
        )

    if not np.all(np.isfinite(powers)):
        raise ValueError(
            "Non-finite received powers."
        )

    if np.any(powers <= 0):
        raise ValueError(
            "Received powers must be positive."
        )

    # Validate serving station indices

    serving_indices = association.serving_station_indices

    if serving_indices.shape != (num_users,):
        raise ValueError(
            "Invalid association dimensions."
        )

    if not np.issubdtype(serving_indices.dtype, np.integer):
        raise ValueError(
            "Serving indices must be integers."
        )

    if np.any(serving_indices < 0) or np.any(
        serving_indices >= num_stations
    ):
        raise ValueError(
            "Invalid serving station indices."
        )

    # Default: full-buffer interference

    if cell_activity_factors is None:

        activity = np.ones(
            num_stations,
            dtype=np.float64
        )

    else:

        activity = np.asarray(
            cell_activity_factors,
            dtype=np.float64
        ).copy()

    if activity.shape != (num_stations,):
        raise ValueError(
            "Invalid activity factor dimensions."
        )

    if not np.all(np.isfinite(activity)):
        raise ValueError(
            "Activity factors must be finite."
        )

    if np.any(activity < 0) or np.any(activity > 1):
        raise ValueError(
            "Activity factors must be between 0 and 1."
        )

    # Calculate thermal noise per PRB

    noise_dbm = calculate_thermal_noise_dbm(
        bandwidth_hz=config.radio.prb_bandwidth_hz,
        noise_figure_db=config.radio.noise_figure_db,
        noise_density_dbm_hz=(
            config.radio.thermal_noise_density_dbm_hz
        )
    )

    noise_watts = float(
        dbm_to_watts(noise_dbm)
    )

    # Extract desired signal power

    user_indices = np.arange(num_users)

    signal_power = powers[
        user_indices,
        serving_indices
    ]

    # Calculate activity-weighted interference

    weighted_powers = (
        powers * activity[None, :]
    )

    # Serving station must not interfere with itself

    weighted_powers[
        user_indices,
        serving_indices
    ] = 0.0

    interference_power = np.sum(
        weighted_powers,
        axis=1
    )

    # Calculate SINR

    sinr_linear = signal_power / (
        interference_power + noise_watts
    )

    sinr_db = 10.0 * np.log10(
        sinr_linear
    )

    # Calculate SNR without interference

    snr_linear = (
        signal_power / noise_watts
    )

    snr_db = 10.0 * np.log10(
        snr_linear
    )

    return SINRResult(
        user_ids=received_power.user_ids,
        station_ids=received_power.station_ids,

        serving_station_indices=serving_indices.copy(),

        signal_power_watts=signal_power,

        interference_power_watts=interference_power,

        noise_power_watts=noise_watts,
        noise_power_dbm=noise_dbm,

        sinr_linear=sinr_linear,
        sinr_db=sinr_db,

        snr_linear=snr_linear,
        snr_db=snr_db,

        cell_activity_factors=activity
    )
