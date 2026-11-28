
import numpy as np
import pytest
import torch

from sionna.phy.channel import (
    cir_to_ofdm_channel,
    subcarrier_frequencies
)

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
    generate_link_conditions
)

from src.propagation.sionna_backend import (
    create_antenna_array,
    calculate_average_ofdm_gain,
    simulate_cell_group,
    calculate_sionna_propagation
)


@pytest.fixture(scope="module")
def network_data():

    config = load_config()

    users = generate_users(config)[:10]

    stations = (
        generate_macro_cells(config)[:2]
        + generate_small_cell_candidates(config)[:2]
    )

    geometry = calculate_link_geometry(
        users,
        stations
    )

    conditions = generate_link_conditions(
        geometry,
        stations,
        config
    )

    return config, users, stations, conditions


@pytest.fixture(scope="module")
def propagation(network_data):

    config, users, stations, conditions = network_data

    return calculate_sionna_propagation(
        users=users,
        base_stations=stations,
        config=config,
        conditions=conditions,
        device="cpu",
        chunk_size=32
    )


def test_antenna_configuration():

    antenna = create_antenna_array(
        frequency_hz=3.5e9,
        device="cpu"
    )

    assert antenna.num_ant == 1


def test_gain_matrix_shape(propagation):

    assert propagation.shape == (10, 4)


def test_number_of_links(propagation):

    assert propagation.num_links == 40


def test_model_name(propagation):

    assert propagation.model_name == "sionna_phy_3gpp"


def test_station_ids(propagation):

    assert propagation.station_ids == (
        "M1", "M2", "S1", "S2"
    )


def test_user_ids(propagation, network_data):

    _, users, _, _ = network_data

    expected = tuple(
        user.user_id for user in users
    )

    assert propagation.user_ids == expected


def test_finite_channel_gains(propagation):

    assert np.all(
        np.isfinite(propagation.path_gain_linear)
    )


def test_positive_channel_gains(propagation):

    assert np.all(
        propagation.path_gain_linear > 0
    )


def test_finite_channel_losses(propagation):

    assert np.all(
        np.isfinite(propagation.path_loss_db)
    )


def test_gain_loss_consistency(propagation):

    expected = -10.0 * np.log10(
        propagation.path_gain_linear
    )

    np.testing.assert_allclose(
        propagation.path_loss_db,
        expected,
        rtol=1e-10
    )


def test_single_path_gain():

    a = torch.full(
        (1, 1, 1, 1, 1, 1, 1),
        0.001,
        dtype=torch.complex64
    )

    tau = torch.zeros(
        (1, 1, 1, 1),
        dtype=torch.float32
    )

    frequencies = subcarrier_frequencies(
        num_subcarriers=64,
        subcarrier_spacing=30e3,
        device="cpu"
    )

    gain = calculate_average_ofdm_gain(
        a,
        tau,
        frequencies,
        chunk_size=16
    )

    assert gain.item() == pytest.approx(
        1e-6,
        rel=1e-6
    )


@pytest.mark.parametrize(
    "chunk_size",
    [1, 7, 16, 32, 64, 128]
)
def test_frequency_chunking_equivalence(chunk_size):

    generator = torch.Generator()
    generator.manual_seed(42)

    real = torch.randn(
        (1, 3, 1, 2, 1, 4, 1),
        generator=generator
    )

    imag = torch.randn(
        (1, 3, 1, 2, 1, 4, 1),
        generator=generator
    )

    a = torch.complex(real, imag) * 1e-5

    tau = torch.rand(
        (1, 3, 2, 4),
        generator=generator
    ) * 1e-6

    frequencies = subcarrier_frequencies(
        num_subcarriers=64,
        subcarrier_spacing=30e3,
        device="cpu"
    )

    full_channel = cir_to_ofdm_channel(
        frequencies,
        a,
        tau,
        normalize=False
    )

    expected = (
        torch.abs(full_channel) ** 2
    ).to(torch.float64).mean(
        dim=(2, 4, 5, 6)
    )

    chunked = calculate_average_ofdm_gain(
        a,
        tau,
        frequencies,
        chunk_size=chunk_size
    )

    torch.testing.assert_close(
        chunked,
        expected,
        rtol=1e-5,
        atol=0.0
    )


def test_reproducibility(
    propagation,
    network_data
):

    config, users, stations, conditions = network_data

    repeated = calculate_sionna_propagation(
        users=users,
        base_stations=stations,
        config=config,
        conditions=conditions,
        device="cpu",
        chunk_size=32
    )

    np.testing.assert_allclose(
        propagation.path_gain_linear,
        repeated.path_gain_linear,
        rtol=1e-5,
        atol=0.0
    )


def test_empty_users(network_data):

    config, _, stations, _ = network_data

    with pytest.raises(ValueError):

        calculate_sionna_propagation(
            [],
            stations,
            config
        )


def test_empty_stations(network_data):

    config, users, _, _ = network_data

    with pytest.raises(ValueError):

        calculate_sionna_propagation(
            users,
            [],
            config
        )


def test_invalid_cell_type(network_data):

    config, users, stations, _ = network_data

    with pytest.raises(ValueError):

        simulate_cell_group(
            users,
            stations,
            config,
            cell_type="invalid"
        )


def test_invalid_los_shape(network_data):

    config, users, stations, _ = network_data

    with pytest.raises(ValueError):

        simulate_cell_group(
            users=users,
            stations=stations[:2],
            config=config,
            cell_type="macro",
            los_matrix=np.zeros(
                (2, 2),
                dtype=bool
            )
        )
