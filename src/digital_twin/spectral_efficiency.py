
"""
Spectral efficiency and achievable rate model
for RAN-GPT.

Uses a bounded Shannon-based approximation
for fast system-level capacity planning.
"""

from dataclasses import dataclass

import numpy as np

from src.config import NetworkConfig

from src.digital_twin.sinr import SINRResult


@dataclass(frozen=True)
class SpectralEfficiencyResult:

    user_ids: tuple[str, ...]
    station_ids: tuple[str, ...]

    serving_station_indices: np.ndarray

    sinr_db: np.ndarray

    shannon_efficiency: np.ndarray
    effective_efficiency: np.ndarray

    rate_per_prb_bps: np.ndarray
    rate_per_prb_mbps: np.ndarray

    efficiency_factor: float
    maximum_efficiency: float

    prb_bandwidth_hz: float

    @property
    def num_users(self) -> int:

        return len(self.user_ids)

    @property
    def mean_efficiency(self) -> float:

        return float(
            np.mean(self.effective_efficiency)
        )

    @property
    def median_efficiency(self) -> float:

        return float(
            np.median(self.effective_efficiency)
        )

    @property
    def fifth_percentile_efficiency(self) -> float:

        return float(
            np.percentile(
                self.effective_efficiency,
                5
            )
        )


def calculate_shannon_efficiency(
    sinr_linear: np.ndarray
) -> np.ndarray:

    sinr_linear = np.asarray(
        sinr_linear,
        dtype=np.float64
    )

    if not np.all(np.isfinite(sinr_linear)):
        raise ValueError(
            "SINR must be finite."
        )

    if np.any(sinr_linear < 0):
        raise ValueError(
            "Linear SINR cannot be negative."
        )

    return np.log1p(
        sinr_linear
    ) / np.log(2.0)


def calculate_effective_efficiency(
    sinr_linear: np.ndarray,
    efficiency_factor: float = 0.65,
    maximum_efficiency: float = 7.4063
) -> np.ndarray:

    if not np.isfinite(efficiency_factor):
        raise ValueError(
            "Efficiency factor must be finite."
        )

    if not 0 < efficiency_factor <= 1:
        raise ValueError(
            "Efficiency factor must be in (0, 1]."
        )

    if (
        not np.isfinite(maximum_efficiency)
        or maximum_efficiency <= 0
    ):
        raise ValueError(
            "Maximum efficiency must be positive."
        )

    shannon = calculate_shannon_efficiency(
        sinr_linear
    )

    effective = (
        efficiency_factor * shannon
    )

    return np.minimum(
        effective,
        maximum_efficiency
    )


def calculate_spectral_efficiency(
    sinr: SINRResult,
    config: NetworkConfig,
    efficiency_factor: float = 0.65,
    maximum_efficiency: float = 7.4063
) -> SpectralEfficiencyResult:

    shannon = calculate_shannon_efficiency(
        sinr.sinr_linear
    )

    effective = calculate_effective_efficiency(
        sinr_linear=sinr.sinr_linear,
        efficiency_factor=efficiency_factor,
        maximum_efficiency=maximum_efficiency
    )

    prb_bandwidth = (
        config.radio.prb_bandwidth_hz
    )

    # Achievable rate for one allocated PRB

    rate_per_prb_bps = (
        effective * prb_bandwidth
    )

    rate_per_prb_mbps = (
        rate_per_prb_bps / 1e6
    )

    return SpectralEfficiencyResult(

        user_ids=sinr.user_ids,

        station_ids=sinr.station_ids,

        serving_station_indices=(
            sinr.serving_station_indices.copy()
        ),

        sinr_db=sinr.sinr_db.copy(),

        shannon_efficiency=shannon,

        effective_efficiency=effective,

        rate_per_prb_bps=rate_per_prb_bps,

        rate_per_prb_mbps=rate_per_prb_mbps,

        efficiency_factor=efficiency_factor,

        maximum_efficiency=maximum_efficiency,

        prb_bandwidth_hz=prb_bandwidth
    )
