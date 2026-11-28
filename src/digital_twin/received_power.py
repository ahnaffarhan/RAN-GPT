
"""
Received signal power calculations for RAN-GPT.

Supports total carrier power and per-PRB power
for heterogeneous cellular networks.
"""

from dataclasses import dataclass

import numpy as np

from src.propagation.channel_cache import ChannelCache


def dbm_to_watts(power_dbm):

    power_dbm = np.asarray(
        power_dbm,
        dtype=np.float64
    )

    return np.power(
        10.0,
        (power_dbm - 30.0) / 10.0
    )


def watts_to_dbm(power_watts):

    power_watts = np.asarray(
        power_watts,
        dtype=np.float64
    )

    if not np.all(np.isfinite(power_watts)):
        raise ValueError(
            "Power must be finite."
        )

    if np.any(power_watts <= 0):
        raise ValueError(
            "Power must be positive."
        )

    return (
        10.0 * np.log10(power_watts) + 30.0
    )


@dataclass(frozen=True)
class ReceivedPowerResult:

    user_ids: tuple[str, ...]
    station_ids: tuple[str, ...]

    model_name: str

    transmit_power_total_watts: np.ndarray
    transmit_power_prb_watts: np.ndarray

    received_power_total_watts: np.ndarray
    received_power_total_dbm: np.ndarray

    received_power_prb_watts: np.ndarray
    received_power_prb_dbm: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:

        return self.received_power_prb_watts.shape

    @property
    def num_links(self) -> int:

        return self.received_power_prb_watts.size


def calculate_received_power(
    cache: ChannelCache,
    active_station_ids: (
        list[str] | tuple[str, ...] | None
    ) = None,
    model: str = "sionna"
) -> ReceivedPowerResult:

    # Default scenario: existing macro network

    if active_station_ids is None:

        active_station_ids = (
            cache.macro_station_ids
        )

    # Retrieve cached propagation gains

    propagation = cache.get_propagation(
        model=model,
        active_station_ids=active_station_ids
    )

    indices = cache.get_station_indices(
        active_station_ids
    )

    # Extract active station parameters

    transmit_power_dbm = (
        cache.station_transmit_power_dbm[indices]
    )

    num_prbs = (
        cache.station_num_prbs[indices]
    )

    if np.any(num_prbs <= 0):

        raise ValueError(
            "PRB counts must be positive."
        )

    # Convert total transmit power to watts

    transmit_power_total_watts = dbm_to_watts(
        transmit_power_dbm
    )

    # Uniform transmit power allocation

    transmit_power_prb_watts = (
        transmit_power_total_watts / num_prbs
    )

    # Channel power gain matrix

    gains = propagation.path_gain_linear

    # Calculate received total carrier power

    received_power_total_watts = (
        gains
        * transmit_power_total_watts[None, :]
    )

    # Calculate received power per PRB

    received_power_prb_watts = (
        gains
        * transmit_power_prb_watts[None, :]
    )

    # Convert received powers to dBm

    received_power_total_dbm = watts_to_dbm(
        received_power_total_watts
    )

    received_power_prb_dbm = watts_to_dbm(
        received_power_prb_watts
    )

    return ReceivedPowerResult(
        user_ids=propagation.user_ids,
        station_ids=propagation.station_ids,
        model_name=propagation.model_name,

        transmit_power_total_watts=(
            transmit_power_total_watts
        ),

        transmit_power_prb_watts=(
            transmit_power_prb_watts
        ),

        received_power_total_watts=(
            received_power_total_watts
        ),

        received_power_total_dbm=(
            received_power_total_dbm
        ),

        received_power_prb_watts=(
            received_power_prb_watts
        ),

        received_power_prb_dbm=(
            received_power_prb_dbm
        )
    )
