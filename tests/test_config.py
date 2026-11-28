
import pytest
from pydantic import ValidationError

from src.config import load_config, NetworkConfig


def test_config_loading():
    config = load_config()

    assert config.macro_cells.count == 7
    assert config.small_cells.candidate_count == 15
    assert config.users.count == 500
    assert config.simulation.random_seed == 42


def test_prb_bandwidth():
    config = load_config()

    assert config.radio.prb_bandwidth_hz == 360000


def test_occupied_bandwidth():
    config = load_config()

    assert config.radio.occupied_bandwidth_hz == 38160000


def test_invalid_bandwidth():
    config = load_config().model_dump()

    config["radio"]["bandwidth_hz"] = 10e6

    with pytest.raises(ValidationError):
        NetworkConfig.model_validate(config)


def test_invalid_user_count():
    config = load_config().model_dump()

    config["users"]["count"] = -10

    with pytest.raises(ValidationError):
        NetworkConfig.model_validate(config)


def test_invalid_carrier_frequency():
    config = load_config().model_dump()

    config["radio"]["carrier_frequency_hz"] = 0

    with pytest.raises(ValidationError):
        NetworkConfig.model_validate(config)


def test_missing_configuration_file():
    with pytest.raises(FileNotFoundError):
        load_config("configs/nonexistent.yaml")
