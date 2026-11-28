
import numpy as np
from scipy.constants import speed_of_light


def test_wavelength_at_3_5_ghz():
    frequency_hz = 3.5e9
    wavelength_m = speed_of_light / frequency_hz

    assert np.isclose(
        wavelength_m,
        0.085654988,
        atol=1e-8,
        rtol=0
    )


def test_wavelength_decreases_with_frequency():
    wavelength_700mhz = speed_of_light / 700e6
    wavelength_3500mhz = speed_of_light / 3.5e9
    wavelength_28ghz = speed_of_light / 28e9

    assert (
        wavelength_700mhz
        > wavelength_3500mhz
        > wavelength_28ghz
    )


def test_numpy_matrix_operations():
    matrix = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    assert matrix.shape == (2, 2)
    assert np.sum(matrix) == 10.0
