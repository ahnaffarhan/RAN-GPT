
"""
RAN-GPT User Generation Module.

Generates spatially distributed mobile users
with heterogeneous urban hotspots.
"""

from dataclasses import dataclass

import numpy as np

from src.config import NetworkConfig


@dataclass(frozen=True)
class UserEquipment:

    user_id: str
    x_m: float
    y_m: float
    z_m: float
    zone: str

    @property
    def position(self) -> tuple[float, float, float]:
        return self.x_m, self.y_m, self.z_m


@dataclass(frozen=True)
class Hotspot:

    name: str
    center_x_fraction: float
    center_y_fraction: float
    spread_fraction: float
    population_fraction: float


HOTSPOTS = (
    Hotspot(
        "residential", 0.25, 0.75, 0.10, 0.30
    ),
    Hotspot(
        "office", 0.75, 0.75, 0.08, 0.25
    ),
    Hotspot(
        "commercial", 0.70, 0.25, 0.09, 0.20
    ),
    Hotspot(
        "transport", 0.25, 0.25, 0.06, 0.15
    ),
)


def generate_users(
    config: NetworkConfig
) -> list[UserEquipment]:

    rng = np.random.default_rng(
        config.simulation.random_seed
    )

    width = config.area.width_m
    height = config.area.height_m

    total_users = config.users.count
    antenna_height = config.users.antenna_height_m

    users = []

    # Generate users within urban hotspots
    for hotspot in HOTSPOTS:

        count = int(
            total_users * hotspot.population_fraction
        )

        center_x = hotspot.center_x_fraction * width
        center_y = hotspot.center_y_fraction * height

        spread_x = hotspot.spread_fraction * width
        spread_y = hotspot.spread_fraction * height

        accepted = 0

        while accepted < count:

            x = rng.normal(center_x, spread_x)
            y = rng.normal(center_y, spread_y)

            # Reject positions outside the city
            if not (0 <= x <= width and 0 <= y <= height):
                continue

            user = UserEquipment(
                user_id=f"U{len(users) + 1:04d}",
                x_m=float(x),
                y_m=float(y),
                z_m=antenna_height,
                zone=hotspot.name
            )

            users.append(user)
            accepted += 1

    # Distribute remaining users uniformly
    remaining = total_users - len(users)

    for _ in range(remaining):

        x = rng.uniform(0, width)
        y = rng.uniform(0, height)

        user = UserEquipment(
            user_id=f"U{len(users) + 1:04d}",
            x_m=float(x),
            y_m=float(y),
            z_m=antenna_height,
            zone="background"
        )

        users.append(user)

    return users
