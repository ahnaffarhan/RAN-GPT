
"""
Cell association module for RAN-GPT.

Implements maximum received power association
with optional cell-specific association biases.
"""

from dataclasses import dataclass

import numpy as np

from src.digital_twin.received_power import (
    ReceivedPowerResult
)


@dataclass(frozen=True)
class AssociationResult:

    user_ids: tuple[str, ...]
    station_ids: tuple[str, ...]

    serving_station_indices: np.ndarray
    serving_station_ids: np.ndarray

    serving_power_watts: np.ndarray
    serving_power_dbm: np.ndarray

    users_per_station: np.ndarray

    association_bias_db: np.ndarray

    @property
    def num_users(self) -> int:

        return len(self.user_ids)

    @property
    def num_stations(self) -> int:

        return len(self.station_ids)

    @property
    def user_distribution(self) -> dict[str, int]:

        return {
            station_id: int(count)
            for station_id, count in zip(
                self.station_ids,
                self.users_per_station
            )
        }


def associate_users(
    received_power: ReceivedPowerResult,
    bias_db: dict[str, float] | None = None
) -> AssociationResult:

    power_dbm = (
        received_power.received_power_prb_dbm
    )

    num_users, num_stations = power_dbm.shape

    if num_users == 0 or num_stations == 0:

        raise ValueError(
            "Users and stations cannot be empty."
        )

    if not np.all(np.isfinite(power_dbm)):

        raise ValueError(
            "Received powers must be finite."
        )

    # Default: no association bias

    biases = np.zeros(
        num_stations,
        dtype=np.float64
    )

    if bias_db is not None:

        unknown = (
            set(bias_db)
            - set(received_power.station_ids)
        )

        if unknown:

            raise ValueError(
                f"Unknown stations: {sorted(unknown)}"
            )

        for index, station_id in enumerate(
            received_power.station_ids
        ):

            biases[index] = bias_db.get(
                station_id,
                0.0
            )

    if not np.all(np.isfinite(biases)):

        raise ValueError(
            "Association biases must be finite."
        )

    # Association score

    association_score = (
        power_dbm + biases[None, :]
    )

    # Select the best station for each user

    serving_indices = np.argmax(
        association_score,
        axis=1
    )

    user_indices = np.arange(num_users)

    station_ids = np.array(
        received_power.station_ids
    )

    serving_ids = station_ids[
        serving_indices
    ]

    # Actual physical received powers

    serving_power_dbm = power_dbm[
        user_indices,
        serving_indices
    ]

    serving_power_watts = (
        received_power.received_power_prb_watts[
            user_indices,
            serving_indices
        ]
    )

    # Count users associated with each station

    users_per_station = np.bincount(
        serving_indices,
        minlength=num_stations
    )

    return AssociationResult(

        user_ids=received_power.user_ids,

        station_ids=received_power.station_ids,

        serving_station_indices=serving_indices,

        serving_station_ids=serving_ids,

        serving_power_watts=serving_power_watts,

        serving_power_dbm=serving_power_dbm,

        users_per_station=users_per_station,

        association_bias_db=biases
    )
