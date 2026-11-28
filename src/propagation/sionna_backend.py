
"""
RAN-GPT Sionna Propagation Backend.

Supports heterogeneous macro and small-cell
networks using Sionna PHY 2.2.0.
"""

import numpy as np
import torch

from sionna.phy import config as sionna_config

from sionna.phy.channel.tr38901 import (
    UMa,
    UMi,
    AntennaArray
)

from sionna.phy.channel import (
    cir_to_ofdm_channel,
    subcarrier_frequencies
)

from src.config import NetworkConfig
from src.environment.topology import BaseStation
from src.environment.users import UserEquipment
from src.propagation.urban import LinkConditions
from src.propagation.path_loss import PropagationResult


def create_antenna_array(
    frequency_hz: float,
    device: str = "cpu"
) -> AntennaArray:

    return AntennaArray(
        num_rows=1,
        num_cols=1,
        polarization="single",
        polarization_type="V",
        antenna_pattern="omni",
        carrier_frequency=frequency_hz,
        device=device
    )


def calculate_average_ofdm_gain(
    a: torch.Tensor,
    tau: torch.Tensor,
    frequencies: torch.Tensor,
    chunk_size: int = 32
) -> torch.Tensor:

    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be positive."
        )

    accumulated_gain = torch.zeros(
        (a.shape[0], a.shape[1], a.shape[3]),
        dtype=torch.float64,
        device=a.device
    )

    total_frequencies = frequencies.numel()

    if total_frequencies == 0:
        raise ValueError(
            "Frequency tensor cannot be empty."
        )

    for start in range(
        0,
        total_frequencies,
        chunk_size
    ):

        frequency_chunk = frequencies[
            start:start + chunk_size
        ]

        h_f = cir_to_ofdm_channel(
            frequencies=frequency_chunk,
            a=a,
            tau=tau,
            normalize=False
        )

        power_gain = torch.abs(h_f) ** 2

        chunk_gain = power_gain.mean(
            dim=(2, 4, 5)
        ).sum(
            dim=-1,
            dtype=torch.float64
        )

        accumulated_gain += chunk_gain

    return accumulated_gain / total_frequencies


@torch.no_grad()
def simulate_cell_group(
    users: list[UserEquipment],
    stations: list[BaseStation],
    config: NetworkConfig,
    cell_type: str,
    los_matrix: np.ndarray | None = None,
    device: str = "cpu",
    chunk_size: int = 32
) -> np.ndarray:

    if not users or not stations:
        raise ValueError(
            "Users and stations cannot be empty."
        )

    if cell_type not in ("macro", "small"):
        raise ValueError(
            f"Unsupported cell type: {cell_type}"
        )

    if any(
        station.cell_type != cell_type
        for station in stations
    ):
        raise ValueError(
            "All stations must have the same cell type."
        )

    frequency_hz = config.radio.carrier_frequency_hz

    num_users = len(users)
    num_stations = len(stations)

    ut_array = create_antenna_array(
        frequency_hz,
        device
    )

    bs_array = create_antenna_array(
        frequency_hz,
        device
    )

    model_class = (
        UMa if cell_type == "macro" else UMi
    )

    channel = model_class(
        carrier_frequency=frequency_hz,
        o2i_model="low",
        ut_array=ut_array,
        bs_array=bs_array,
        direction="downlink",
        enable_pathloss=True,
        enable_shadow_fading=True,
        always_generate_lsp=False,
        spec_version="19.2",
        device=device
    )

    ut_loc = torch.tensor(
        [[user.position for user in users]],
        dtype=torch.float32,
        device=device
    )

    bs_loc = torch.tensor(
        [[station.position for station in stations]],
        dtype=torch.float32,
        device=device
    )

    if los_matrix is None:

        los = "random"

    else:

        if los_matrix.shape != (
            num_users,
            num_stations
        ):
            raise ValueError(
                "Invalid LOS matrix shape."
            )

        # Sionna expects:
        # [batch, base stations, users]

        los = torch.tensor(
            los_matrix.T[None, :, :].copy(),
            dtype=torch.bool,
            device=device
        )

    channel.set_topology(
        ut_loc=ut_loc,
        bs_loc=bs_loc,
        ut_orientations=torch.zeros_like(ut_loc),
        bs_orientations=torch.zeros_like(bs_loc),
        ut_velocities=torch.zeros_like(ut_loc),
        in_state=torch.zeros(
            (1, num_users),
            dtype=torch.bool,
            device=device
        ),
        los=los
    )

    result = channel(
        num_time_samples=1,
        sampling_frequency=(
            config.radio.subcarrier_spacing_hz
        )
    )

    a, tau = result[:2]

    num_subcarriers = (
        config.radio.num_prbs
        * config.radio.subcarriers_per_prb
    )

    frequencies = subcarrier_frequencies(
        num_subcarriers=num_subcarriers,
        subcarrier_spacing=(
            config.radio.subcarrier_spacing_hz
        ),
        device=device
    )

    gain = calculate_average_ofdm_gain(
        a=a,
        tau=tau,
        frequencies=frequencies,
        chunk_size=chunk_size
    )

    gain_matrix = gain[0].cpu().numpy()

    if gain_matrix.shape != (
        num_users,
        num_stations
    ):
        raise RuntimeError(
            "Unexpected channel gain matrix shape."
        )

    if not np.all(np.isfinite(gain_matrix)):
        raise RuntimeError(
            "Non-finite channel gains detected."
        )

    if np.any(gain_matrix <= 0):
        raise RuntimeError(
            "Non-positive channel gains detected."
        )

    return gain_matrix


def calculate_sionna_propagation(
    users: list[UserEquipment],
    base_stations: list[BaseStation],
    config: NetworkConfig,
    conditions: LinkConditions | None = None,
    device: str = "cpu",
    chunk_size: int = 32
) -> PropagationResult:

    if not users or not base_stations:
        raise ValueError(
            "Users and base stations cannot be empty."
        )

    user_ids = tuple(
        user.user_id for user in users
    )

    station_ids = tuple(
        station.station_id
        for station in base_stations
    )

    if conditions is not None:

        if conditions.user_ids != user_ids:
            raise ValueError(
                "LOS user IDs do not match."
            )

        if conditions.station_ids != station_ids:
            raise ValueError(
                "LOS station IDs do not match."
            )

        if conditions.shape != (
            len(users),
            len(base_stations)
        ):
            raise ValueError(
                "Invalid link conditions shape."
            )

    if any(
        station.cell_type not in ("macro", "small")
        for station in base_stations
    ):
        raise ValueError(
            "Unsupported base station type."
        )

    gain_matrix = np.empty(
        (len(users), len(base_stations)),
        dtype=np.float64
    )

    for cell_type, seed_offset in [
        ("macro", 201),
        ("small", 202)
    ]:

        indices = [
            i
            for i, station in enumerate(base_stations)
            if station.cell_type == cell_type
        ]

        if not indices:
            continue

        stations = [
            base_stations[i]
            for i in indices
        ]

        los_matrix = (
            None if conditions is None
            else conditions.is_los[:, indices]
        )

        seed = int(
            np.random.SeedSequence([
                config.simulation.random_seed,
                seed_offset
            ]).generate_state(1)[0]
        )

        sionna_config.seed = seed

        print(
            f"Simulating {cell_type}: "
            f"{len(users)} users, "
            f"{len(stations)} stations, "
            f"{len(users) * len(stations)} links"
        )

        group_gain = simulate_cell_group(
            users=users,
            stations=stations,
            config=config,
            cell_type=cell_type,
            los_matrix=los_matrix,
            device=device,
            chunk_size=chunk_size
        )

        gain_matrix[:, indices] = group_gain

        print(f"[PASS] {cell_type} simulation complete")

    effective_loss_db = (
        -10.0 * np.log10(gain_matrix)
    )

    return PropagationResult(
        user_ids=user_ids,
        station_ids=station_ids,
        model_name="sionna_phy_3gpp",
        path_loss_db=effective_loss_db,
        path_gain_linear=gain_matrix
    )

