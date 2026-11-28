
"""
Synthetic spatial and temporal traffic demand
generation for RAN-GPT.
"""

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from src.config import NetworkConfig

from src.propagation.channel_cache import (
    ChannelCache
)


APPLICATION_NAMES = (
    "messaging",
    "web_browsing",
    "social_media",
    "hd_video",
    "video_conference",
    "4k_video",
    "file_download"
)


APPLICATION_RATES_MBPS = np.array([
    0.1,
    1.0,
    2.0,
    5.0,
    3.0,
    20.0,
    30.0
])


APPLICATION_PROBABILITIES = np.array([
    0.15,
    0.20,
    0.20,
    0.25,
    0.10,
    0.07,
    0.03
])


WEEKEND_MULTIPLIERS = {
    "residential": 1.15,
    "office": 0.35,
    "commercial": 1.20,
    "transport": 0.65,
    "background": 1.0
}


@dataclass(frozen=True)
class TrafficDemandResult:

    timestamp: datetime

    user_ids: tuple[str, ...]

    user_zones: np.ndarray

    application_names: np.ndarray

    is_active: np.ndarray

    demand_mbps: np.ndarray

    @property
    def num_users(self) -> int:

        return len(self.user_ids)

    @property
    def num_active_users(self) -> int:

        return int(
            np.count_nonzero(self.is_active)
        )

    @property
    def total_demand_mbps(self) -> float:

        return float(
            self.demand_mbps.sum()
        )

    @property
    def mean_demand_mbps(self) -> float:

        return float(
            self.demand_mbps.mean()
        )

    @property
    def demand_per_zone(self) -> dict[str, float]:

        return {
            str(zone): float(
                self.demand_mbps[
                    self.user_zones == zone
                ].sum()
            )
            for zone in np.unique(
                self.user_zones
            )
        }


def gaussian_peak(
    hour: float,
    center: float,
    spread: float
) -> float:

    if not np.isfinite(spread) or spread <= 0:

        raise ValueError(
            "Spread must be finite and positive."
        )

    distance = abs(
        (hour - center + 12.0) % 24.0 - 12.0
    )

    return float(
        np.exp(
            -(distance ** 2)
            / (2.0 * spread ** 2)
        )
    )


def calculate_zone_traffic_factor(
    zone: str,
    timestamp: datetime
) -> float:

    hour = (
        timestamp.hour
        + timestamp.minute / 60.0
    )

    if zone == "residential":

        factor = (
            0.15
            + 0.35 * gaussian_peak(hour, 8, 2)
            + 0.85 * gaussian_peak(hour, 21, 3)
        )

    elif zone == "office":

        factor = (
            0.10
            + 0.90 * gaussian_peak(hour, 12, 3.5)
        )

    elif zone == "commercial":

        factor = (
            0.10
            + 0.45 * gaussian_peak(hour, 12, 3)
            + 0.85 * gaussian_peak(hour, 18, 3)
        )

    elif zone == "transport":

        factor = (
            0.10
            + 0.90 * gaussian_peak(hour, 8, 1.5)
            + 0.90 * gaussian_peak(hour, 18, 1.5)
        )

    elif zone == "background":

        factor = (
            0.25
            + 0.50 * gaussian_peak(hour, 15, 5)
        )

    else:

        raise ValueError(
            f"Unsupported traffic zone: {zone}"
        )

    # Saturday and Sunday

    if timestamp.weekday() >= 5:

        factor *= WEEKEND_MULTIPLIERS[zone]

    return float(
        np.clip(factor, 0.0, 1.5)
    )


def generate_traffic_demand(
    cache: ChannelCache,
    config: NetworkConfig,
    timestamp: datetime,
    demand_multiplier: float = 1.0
) -> TrafficDemandResult:

    if (
        not np.isfinite(demand_multiplier)
        or demand_multiplier < 0
    ):

        raise ValueError(
            "Demand multiplier must be "
            "finite and non-negative."
        )

    num_users = cache.num_users

    # Persistent user application profiles.
    # These remain consistent across timestamps.

    profile_rng = np.random.default_rng(
        np.random.SeedSequence([
            config.simulation.random_seed,
            301
        ])
    )

    application_indices = profile_rng.choice(
        len(APPLICATION_NAMES),
        size=num_users,
        p=APPLICATION_PROBABILITIES
    )

    applications = np.array(
        APPLICATION_NAMES
    )[application_indices]

    base_rates = APPLICATION_RATES_MBPS[
        application_indices
    ]

    # Timestamp-specific random generator

    timestamp_rng = np.random.default_rng(
        np.random.SeedSequence([
            config.simulation.random_seed,
            302,
            timestamp.toordinal(),
            timestamp.hour,
            timestamp.minute,
            timestamp.second,
            timestamp.microsecond
        ])
    )

    # Geographical and temporal factors

    zone_factors = np.array([
        calculate_zone_traffic_factor(
            str(zone),
            timestamp
        )
        for zone in cache.user_zones
    ])

    # Probability of generating traffic

    activity_probability = np.clip(
        0.10 + 0.70 * zone_factors,
        0.0,
        0.95
    )

    is_active = (
        timestamp_rng.random(num_users)
        < activity_probability
    )

    # Positive random demand variation.
    # Mean multiplier is approximately one.

    sigma = 0.35

    random_variation = timestamp_rng.lognormal(
        mean=-(sigma ** 2) / 2.0,
        sigma=sigma,
        size=num_users
    )

    # Final traffic demand

    demand_mbps = (
        is_active.astype(np.float64)
        * base_rates
        * zone_factors
        * random_variation
        * demand_multiplier
    )

    return TrafficDemandResult(

        timestamp=timestamp,

        user_ids=cache.user_ids,

        user_zones=cache.user_zones.copy(),

        application_names=applications,

        is_active=is_active,

        demand_mbps=demand_mbps
    )
