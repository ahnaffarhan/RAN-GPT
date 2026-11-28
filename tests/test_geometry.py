
"""
Automated tests for RAN-GPT propagation geometry.
"""

import numpy as np
import pytest

from src.config import load_config

from src.environment.topology import (
    BaseStation,
    generate_macro_cells,
    generate_small_cell_candidates
)

from src.environment.users import (
    UserEquipment,
    generate_users
)

from src.propagation.geometry import (
    calculate_link_geometry
)


@pytest.fixture
def network_geometry():

    config = load_config()

    users = generate_users(config)

    stations = (
        generate_macro_cells(config)
        + generate_small_cell_candidates(config)
    )

    geometry = calculate_link_geometry(
        users, stations
    )

    return users, stations, geometry


def test_geometry_matrix_shape(network_geometry):

    _, _, geometry = network_geometry

    assert geometry.shape == (500, 22)

    assert geometry.distance_2d_m.shape == (500, 22)

    assert geometry.height_difference_m.shape == (500, 22)


def test_total_radio_links(network_geometry):

    _, _, geometry = network_geometry

    assert geometry.num_links == 11000


def test_positive_distances(network_geometry):

    _, _, geometry = network_geometry

    assert np.all(geometry.distance_2d_m >= 0)

    assert np.all(geometry.distance_3d_m > 0)


def test_finite_distances(network_geometry):

    _, _, geometry = network_geometry

    assert np.all(
        np.isfinite(geometry.distance_2d_m)
    )

    assert np.all(
        np.isfinite(geometry.distance_3d_m)
    )

    assert np.all(
        np.isfinite(geometry.height_difference_m)
    )


def test_3d_distance_not_smaller_than_2d(
    network_geometry
):

    _, _, geometry = network_geometry

    assert np.all(
        geometry.distance_3d_m
        >= geometry.distance_2d_m
    )


def test_pythagorean_relationship(network_geometry):

    _, _, geometry = network_geometry

    expected = (
        geometry.distance_2d_m ** 2
        + geometry.height_difference_m ** 2
    )

    np.testing.assert_allclose(
        geometry.distance_3d_m ** 2,
        expected,
        rtol=1e-10,
        atol=1e-10
    )


def test_height_differences(network_geometry):

    _, _, geometry = network_geometry

    # Macro stations: 25 - 1.5 = 23.5 m
    np.testing.assert_allclose(
        geometry.height_difference_m[:, :7],
        23.5
    )

    # Small cells: 10 - 1.5 = 8.5 m
    np.testing.assert_allclose(
        geometry.height_difference_m[:, 7:],
        8.5
    )


def test_id_mapping(network_geometry):

    users, stations, geometry = network_geometry

    assert geometry.user_ids == tuple(
        user.user_id for user in users
    )

    assert geometry.station_ids == tuple(
        station.station_id for station in stations
    )


def test_known_geometry():

    user = UserEquipment(
        user_id="U_TEST",
        x_m=3.0,
        y_m=4.0,
        z_m=1.5,
        zone="test"
    )

    station = BaseStation(
        station_id="B_TEST",
        cell_type="macro",
        x_m=0.0,
        y_m=0.0,
        z_m=13.5,
        transmit_power_dbm=46.0,
        num_prbs=106
    )

    geometry = calculate_link_geometry(
        [user], [station]
    )

    assert geometry.distance_2d_m[0, 0] == pytest.approx(5.0)

    assert geometry.height_difference_m[0, 0] == pytest.approx(12.0)

    assert geometry.distance_3d_m[0, 0] == pytest.approx(13.0)


def test_empty_user_list(network_geometry):

    _, stations, _ = network_geometry

    with pytest.raises(ValueError):

        calculate_link_geometry([], stations)


def test_empty_station_list(network_geometry):

    users, _, _ = network_geometry

    with pytest.raises(ValueError):

        calculate_link_geometry(users, [])
