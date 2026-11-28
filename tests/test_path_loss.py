
"""
Automated tests for RAN-GPT propagation models.
"""

import numpy as np
import pytest

from src.config import load_config

from src.environment.topology import (
    generate_macro_cells,
    generate_small_cell_candidates
)

from src.environment.users import generate_users

from src.propagation.geometry import (
    calculate_link_geometry
)

from src.propagation.path_loss import (
    free_space_path_loss,
    path_loss_to_gain,
    calculate_free_space_propagation
)


@pytest.fixture
def propagation_data():

    config = load_config()

    users = generate_users(config)

    stations = (
        generate_macro_cells(config)
        + generate_small_cell_candidates(config)
    )

    geometry = calculate_link_geometry(
        users, stations
    )

    propagation = calculate_free_space_propagation(
        geometry, config
    )

    return geometry, propagation


def test_known_free_space_path_loss():

    result = free_space_path_loss(
        np.array([100.0]),
        3.5e9
    )

    assert result[0] == pytest.approx(
        83.3292, abs=0.01
    )


def test_distance_doubling():

    result = free_space_path_loss(
        np.array([100.0, 200.0]),
        3.5e9
    )

    difference = result[1] - result[0]

    assert difference == pytest.approx(
        6.0206, abs=1e-4
    )


def test_frequency_doubling():

    distance = np.array([100.0])

    loss_1 = free_space_path_loss(
        distance, 3.5e9
    )

    loss_2 = free_space_path_loss(
        distance, 7.0e9
    )

    assert (loss_2 - loss_1)[0] == pytest.approx(
        6.0206, abs=1e-4
    )


def test_path_loss_increases_with_distance():

    distances = np.array([
        10.0, 50.0, 100.0, 500.0, 1000.0
    ])

    losses = free_space_path_loss(
        distances, 3.5e9
    )

    assert np.all(np.diff(losses) > 0)


def test_path_loss_to_linear_gain():

    losses = np.array([
        0.0, 10.0, 20.0, 100.0
    ])

    expected = np.array([
        1.0, 0.1, 0.01, 1e-10
    ])

    gains = path_loss_to_gain(losses)

    np.testing.assert_allclose(
        gains,
        expected,
        rtol=1e-10,
        atol=0
    )


def test_propagation_matrix_shape(
    propagation_data
):

    _, propagation = propagation_data

    assert propagation.shape == (500, 22)

    assert propagation.num_links == 11000

    assert propagation.path_gain_linear.shape == (
        500, 22
    )


def test_finite_propagation_values(
    propagation_data
):

    _, propagation = propagation_data

    assert np.all(
        np.isfinite(propagation.path_loss_db)
    )

    assert np.all(
        np.isfinite(propagation.path_gain_linear)
    )


def test_valid_path_gains(propagation_data):

    _, propagation = propagation_data

    assert np.all(
        propagation.path_gain_linear > 0
    )

    assert np.all(
        propagation.path_gain_linear <= 1
    )


def test_propagation_id_mapping(
    propagation_data
):

    geometry, propagation = propagation_data

    assert propagation.user_ids == geometry.user_ids

    assert (
        propagation.station_ids
        == geometry.station_ids
    )


def test_propagation_model_name(
    propagation_data
):

    _, propagation = propagation_data

    assert propagation.model_name == "free_space"


def test_invalid_zero_distance():

    with pytest.raises(ValueError):

        free_space_path_loss(
            np.array([0.0]), 3.5e9
        )


def test_invalid_negative_distance():

    with pytest.raises(ValueError):

        free_space_path_loss(
            np.array([-100.0]), 3.5e9
        )


def test_invalid_frequency():

    with pytest.raises(ValueError):

        free_space_path_loss(
            np.array([100.0]), 0.0
        )


def test_invalid_nan_distance():

    with pytest.raises(ValueError):

        free_space_path_loss(
            np.array([np.nan]), 3.5e9
        )


def test_invalid_infinite_frequency():

    with pytest.raises(ValueError):

        free_space_path_loss(
            np.array([100.0]), np.inf
        )


def test_path_gain_loss_consistency(
    propagation_data
):

    _, propagation = propagation_data

    reconstructed_loss = (
        -10.0 * np.log10(
            propagation.path_gain_linear
        )
    )

    np.testing.assert_allclose(
        reconstructed_loss,
        propagation.path_loss_db,
        rtol=1e-10,
        atol=1e-10
    )
