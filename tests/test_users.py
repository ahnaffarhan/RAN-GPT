
"""
Automated tests for RAN-GPT spatial user generation.
"""

from collections import Counter

import numpy as np
import pytest

from src.config import load_config, NetworkConfig
from src.environment.users import generate_users


def test_user_count():
    config = load_config()
    users = generate_users(config)

    assert len(users) == config.users.count


def test_unique_user_ids():
    users = generate_users(load_config())

    ids = [user.user_id for user in users]

    assert len(set(ids)) == len(users)


def test_users_inside_simulation_area():
    config = load_config()
    users = generate_users(config)

    for user in users:

        assert 0 <= user.x_m <= config.area.width_m
        assert 0 <= user.y_m <= config.area.height_m


def test_user_antenna_height():
    config = load_config()
    users = generate_users(config)

    for user in users:

        assert user.z_m == config.users.antenna_height_m


def test_zone_distribution():
    users = generate_users(load_config())

    counts = Counter(user.zone for user in users)

    expected = {
        "residential": 150,
        "office": 125,
        "commercial": 100,
        "transport": 75,
        "background": 50
    }

    assert counts == expected


def test_user_reproducibility():
    config = load_config()

    first = generate_users(config)
    second = generate_users(config)

    assert first == second


def test_different_random_seed():
    config = load_config()

    first = generate_users(config)

    raw_config = config.model_dump()
    raw_config["simulation"]["random_seed"] = 123

    new_config = NetworkConfig.model_validate(raw_config)

    second = generate_users(new_config)

    assert first != second


def test_hotspot_spatial_centers():
    users = generate_users(load_config())

    expected_centers = {
        "residential": (250, 750),
        "office": (750, 750),
        "commercial": (700, 250),
        "transport": (250, 250)
    }

    for zone, expected in expected_centers.items():

        positions = np.array([
            [user.x_m, user.y_m]
            for user in users
            if user.zone == zone
        ])

        actual_center = positions.mean(axis=0)

        assert actual_center[0] == pytest.approx(
            expected[0], abs=40
        )

        assert actual_center[1] == pytest.approx(
            expected[1], abs=40
        )


def test_position_dimensions():
    users = generate_users(load_config())

    positions = np.array([
        user.position for user in users
    ])

    assert positions.shape == (500, 3)

    assert np.all(np.isfinite(positions))


def test_custom_user_count():
    raw_config = load_config().model_dump()

    raw_config["users"]["count"] = 1000

    config = NetworkConfig.model_validate(raw_config)

    users = generate_users(config)

    assert len(users) == 1000
