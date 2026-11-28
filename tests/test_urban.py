
"""
Automated tests for RAN-GPT urban propagation.

Validates LOS probabilities, breakpoint distances,
UMa and UMi path loss, and reproducibility.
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

from src.propagation.urban import (
    calculate_los_probability,
    generate_link_conditions,
    calculate_breakpoint_distance,
    calculate_urban_path_loss,
    calculate_urban_propagation
)


@pytest.fixture
def urban_data():

    config = load_config()

    users = generate_users(config)

    stations = (
        generate_macro_cells(config)
        + generate_small_cell_candidates(config)
    )

    geometry = calculate_link_geometry(
        users, stations
    )

    conditions = generate_link_conditions(
        geometry, stations, config
    )

    propagation = calculate_urban_propagation(
        geometry, conditions, stations, config
    )

    return (
        config,
        stations,
        geometry,
        conditions,
        propagation
    )


# ==========================================
# LOS probability tests
# ==========================================

def test_los_probability_bounds():

    distances = np.linspace(0, 5000, 1000)

    for cell_type in ["macro", "small"]:

        probabilities = calculate_los_probability(
            distances, cell_type
        )

        assert np.all(probabilities >= 0)

        assert np.all(probabilities <= 1)


def test_short_distance_los_probability():

    distances = np.array([0.0, 5.0, 10.0, 18.0])

    for cell_type in ["macro", "small"]:

        probabilities = calculate_los_probability(
            distances, cell_type
        )

        np.testing.assert_allclose(
            probabilities, 1.0
        )


def test_los_probability_decreases():

    distances = np.array([
        20.0, 50.0, 100.0, 500.0, 1000.0
    ])

    for cell_type in ["macro", "small"]:

        probabilities = calculate_los_probability(
            distances, cell_type
        )

        assert np.all(
            np.diff(probabilities) < 0
        )


def test_macro_los_probability():

    result = calculate_los_probability(
        np.array([100.0]),
        "macro"
    )

    assert result[0] == pytest.approx(
        0.3477, abs=0.001
    )


def test_small_cell_los_probability():

    result = calculate_los_probability(
        np.array([100.0]),
        "small"
    )

    assert result[0] == pytest.approx(
        0.2310, abs=0.001
    )


def test_macro_los_probability_higher():

    distances = np.array([
        50.0, 100.0, 200.0, 500.0
    ])

    macro = calculate_los_probability(
        distances, "macro"
    )

    small = calculate_los_probability(
        distances, "small"
    )

    assert np.all(macro > small)


# ==========================================
# Link classification tests
# ==========================================

def test_link_condition_shape(urban_data):

    _, _, _, conditions, _ = urban_data

    assert conditions.shape == (500, 22)

    assert conditions.los_probability.shape == (
        500, 22
    )


def test_total_link_classifications(urban_data):

    _, _, _, conditions, _ = urban_data

    assert (
        conditions.num_los
        + conditions.num_nlos
        == 11000
    )


def test_los_boolean_type(urban_data):

    _, _, _, conditions, _ = urban_data

    assert conditions.is_los.dtype == np.bool_


def test_los_reproducibility(urban_data):

    config, stations, geometry, conditions, _ = (
        urban_data
    )

    repeated = generate_link_conditions(
        geometry, stations, config
    )

    np.testing.assert_array_equal(
        conditions.is_los,
        repeated.is_los
    )


def test_los_probability_consistency(urban_data):

    _, _, _, conditions, _ = urban_data

    expected = conditions.los_probability.mean()

    observed = conditions.los_fraction

    assert abs(expected - observed) < 0.02


# ==========================================
# Breakpoint distance tests
# ==========================================

def test_macro_breakpoint_distance():

    breakpoint = calculate_breakpoint_distance(
        frequency_hz=3.5e9,
        bs_height_m=25.0,
        user_height_m=1.5
    )

    assert breakpoint == pytest.approx(
        560.39, abs=0.01
    )


def test_small_cell_breakpoint_distance():

    breakpoint = calculate_breakpoint_distance(
        frequency_hz=3.5e9,
        bs_height_m=10.0,
        user_height_m=1.5
    )

    assert breakpoint == pytest.approx(
        210.15, abs=0.01
    )


# ==========================================
# Urban path loss tests
# ==========================================

@pytest.mark.parametrize(
    "cell_type, bs_height",
    [
        ("macro", 25.0),
        ("small", 10.0)
    ]
)
def test_nlos_not_below_los(
    cell_type, bs_height
):

    distances = np.linspace(
        10.0, 1500.0, 100
    )

    los = calculate_urban_path_loss(
        distances,
        3.5e9,
        bs_height,
        1.5,
        cell_type,
        np.ones(100, dtype=bool)
    )

    nlos = calculate_urban_path_loss(
        distances,
        3.5e9,
        bs_height,
        1.5,
        cell_type,
        np.zeros(100, dtype=bool)
    )

    assert np.all(nlos >= los)


@pytest.mark.parametrize(
    "cell_type, bs_height",
    [
        ("macro", 25.0),
        ("small", 10.0)
    ]
)
def test_los_breakpoint_continuity(
    cell_type, bs_height
):

    breakpoint = calculate_breakpoint_distance(
        3.5e9, bs_height, 1.5
    )

    distances = np.array([
        breakpoint - 0.001,
        breakpoint + 0.001
    ])

    losses = calculate_urban_path_loss(
        distances,
        3.5e9,
        bs_height,
        1.5,
        cell_type,
        np.array([True, True])
    )

    assert abs(losses[1] - losses[0]) < 0.001


def test_minimum_distance_clipping():

    losses = calculate_urban_path_loss(
        np.array([1.0, 5.0, 10.0]),
        3.5e9,
        25.0,
        1.5,
        "macro",
        np.array([True, True, True])
    )

    np.testing.assert_allclose(
        losses, losses[0]
    )


def test_known_first_link(urban_data):

    _, _, _, conditions, propagation = urban_data

    assert not conditions.is_los[0, 0]

    assert propagation.path_loss_db[0, 0] == (
        pytest.approx(119.102015, abs=0.001)
    )


def test_urban_matrix_shape(urban_data):

    _, _, _, _, propagation = urban_data

    assert propagation.shape == (500, 22)

    assert propagation.num_links == 11000


def test_urban_finite_values(urban_data):

    _, _, _, _, propagation = urban_data

    assert np.all(
        np.isfinite(propagation.path_loss_db)
    )

    assert np.all(
        np.isfinite(propagation.path_gain_linear)
    )


def test_urban_valid_path_gains(urban_data):

    _, _, _, _, propagation = urban_data

    assert np.all(
        propagation.path_gain_linear > 0
    )

    assert np.all(
        propagation.path_gain_linear <= 1
    )


def test_urban_gain_loss_consistency(urban_data):

    _, _, _, _, propagation = urban_data

    reconstructed = -10.0 * np.log10(
        propagation.path_gain_linear
    )

    np.testing.assert_allclose(
        reconstructed,
        propagation.path_loss_db,
        rtol=1e-10,
        atol=1e-10
    )


def test_invalid_cell_type():

    with pytest.raises(ValueError):

        calculate_los_probability(
            np.array([100.0]),
            "unknown"
        )


def test_invalid_negative_distance():

    with pytest.raises(ValueError):

        calculate_los_probability(
            np.array([-100.0]),
            "macro"
        )
