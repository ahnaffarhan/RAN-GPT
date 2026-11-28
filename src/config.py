
"""
RAN-GPT Configuration Module.

Loads and validates network simulation parameters.
"""

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class SimulationConfig(BaseModel):
    name: str
    random_seed: int = Field(ge=0)


class AreaConfig(BaseModel):
    width_m: float = Field(gt=0)
    height_m: float = Field(gt=0)


class RadioConfig(BaseModel):
    carrier_frequency_hz: float = Field(gt=0)
    bandwidth_hz: float = Field(gt=0)
    subcarrier_spacing_hz: float = Field(gt=0)
    subcarriers_per_prb: int = Field(gt=0)
    num_prbs: int = Field(gt=0)
    noise_figure_db: float = Field(ge=0)
    thermal_noise_density_dbm_hz: float

    @property
    def prb_bandwidth_hz(self) -> float:
        return (
            self.subcarrier_spacing_hz
            * self.subcarriers_per_prb
        )

    @property
    def occupied_bandwidth_hz(self) -> float:
        return self.num_prbs * self.prb_bandwidth_hz

    @model_validator(mode="after")
    def validate_bandwidth(self):
        if self.occupied_bandwidth_hz > self.bandwidth_hz:
            raise ValueError(
                "Occupied PRB bandwidth exceeds carrier bandwidth."
            )

        return self


class MacroCellConfig(BaseModel):
    count: int = Field(gt=0)
    transmit_power_dbm: float
    antenna_height_m: float = Field(gt=0)
    inter_site_distance_m: float = Field(gt=0)


class SmallCellConfig(BaseModel):
    candidate_count: int = Field(ge=0)
    transmit_power_dbm: float
    antenna_height_m: float = Field(gt=0)


class UserConfig(BaseModel):
    count: int = Field(gt=0)
    antenna_height_m: float = Field(gt=0)


class TrafficConfig(BaseModel):
    interval_minutes: int = Field(gt=0, le=1440)
    history_days: int = Field(gt=0)


class NetworkConfig(BaseModel):
    simulation: SimulationConfig
    area: AreaConfig
    radio: RadioConfig
    macro_cells: MacroCellConfig
    small_cells: SmallCellConfig
    users: UserConfig
    traffic: TrafficConfig


def load_config(
    config_path: str | Path = "configs/network.yaml"
) -> NetworkConfig:

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    return NetworkConfig.model_validate(raw_config)
