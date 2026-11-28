
"""
RAN-GPT Network Topology Module.

Generates the physical locations and properties
of cellular base stations.
"""

from dataclasses import dataclass
import math

from src.config import NetworkConfig


@dataclass(frozen=True)
class BaseStation:
    station_id: str
    cell_type: str

    x_m: float
    y_m: float
    z_m: float

    transmit_power_dbm: float
    num_prbs: int

    @property
    def position(self) -> tuple[float, float, float]:
        return self.x_m, self.y_m, self.z_m


def generate_macro_cells(
    config: NetworkConfig
) -> list[BaseStation]:

    macro = config.macro_cells

    if macro.count != 7:
        raise ValueError(
            "The current hexagonal topology requires "
            "exactly 7 macro cells."
        )

    center_x = config.area.width_m / 2
    center_y = config.area.height_m / 2

    isd = macro.inter_site_distance_m

    positions = [(center_x, center_y)]

    # Generate six surrounding base stations
    for i in range(6):

        angle = math.radians(i * 60)

        x = center_x + isd * math.cos(angle)
        y = center_y + isd * math.sin(angle)

        positions.append((x, y))

    base_stations = []

    for i, (x, y) in enumerate(positions):

        if not (
            0 <= x <= config.area.width_m
            and 0 <= y <= config.area.height_m
        ):
            raise ValueError(
                f"Macro cell M{i + 1} is outside "
                "the simulation area."
            )

        station = BaseStation(
            station_id=f"M{i + 1}",
            cell_type="macro",
            x_m=x,
            y_m=y,
            z_m=macro.antenna_height_m,
            transmit_power_dbm=macro.transmit_power_dbm,
            num_prbs=config.radio.num_prbs
        )

        base_stations.append(station)

    return base_stations


def generate_small_cell_candidates(
    config: NetworkConfig
) -> list[BaseStation]:
    """
    Generate potential small-cell deployment locations
    using a regular spatial grid.

    Candidate sites are not active base stations
    until explicitly selected for deployment.
    """

    small = config.small_cells

    count = small.candidate_count

    if count == 0:
        return []

    width = config.area.width_m
    height = config.area.height_m

    # Determine the grid dimensions
    columns = math.ceil(
        math.sqrt(count * width / height)
    )

    rows = math.ceil(count / columns)

    # Calculate grid spacing
    spacing_x = width / columns
    spacing_y = height / rows

    candidates = []

    for row in range(rows):

        for col in range(columns):

            if len(candidates) >= count:
                break

            x = (col + 0.5) * spacing_x
            y = (row + 0.5) * spacing_y

            station = BaseStation(
                station_id=f"S{len(candidates) + 1}",
                cell_type="small",
                x_m=x,
                y_m=y,
                z_m=small.antenna_height_m,
                transmit_power_dbm=small.transmit_power_dbm,
                num_prbs=config.radio.num_prbs
            )

            candidates.append(station)

    return candidates
