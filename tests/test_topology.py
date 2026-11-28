
"""
Automated tests for the RAN-GPT network topology.
"""

import math
import pytest

from src.config import load_config, NetworkConfig
from src.environment.topology import generate_macro_cells


def test_macro_cell_count():
    config = load_config()
    cells = generate_macro_cells(config)

    assert len(cells) == 7


def test_unique_station_ids():
    cells = generate_macro_cells(load_config())

    station_ids = [cell.station_id for cell in cells]

    assert len(set(station_ids)) == len(cells)


def test_center_cell_position():
    config = load_config()
    cells = generate_macro_cells(config)

    center = cells[0]

    assert center.x_m == pytest.approx(
        config.area.width_m / 2
    )

    assert center.y_m == pytest.approx(
        config.area.height_m / 2
    )


def test_inter_site_distance():
    config = load_config()
    cells = generate_macro_cells(config)

    center = cells[0]

    for cell in cells[1:]:

        distance = math.hypot(
            cell.x_m - center.x_m,
            cell.y_m - center.y_m
        )

        assert distance == pytest.approx(
            config.macro_cells.inter_site_distance_m
        )


def test_adjacent_outer_cell_distance():
    config = load_config()
    cells = generate_macro_cells(config)

    outer_cells = cells[1:]

    for i in range(len(outer_cells)):

        cell_a = outer_cells[i]
        cell_b = outer_cells[
            (i + 1) % len(outer_cells)
        ]

        distance = math.hypot(
            cell_a.x_m - cell_b.x_m,
            cell_a.y_m - cell_b.y_m
        )

        assert distance == pytest.approx(
            config.macro_cells.inter_site_distance_m
        )


def test_cells_inside_simulation_area():
    config = load_config()
    cells = generate_macro_cells(config)

    for cell in cells:

        assert 0 <= cell.x_m <= config.area.width_m
        assert 0 <= cell.y_m <= config.area.height_m


def test_macro_cell_properties():
    config = load_config()
    cells = generate_macro_cells(config)

    for cell in cells:

        assert cell.cell_type == "macro"

        assert cell.z_m == (
            config.macro_cells.antenna_height_m
        )

        assert cell.transmit_power_dbm == (
            config.macro_cells.transmit_power_dbm
        )

        assert cell.num_prbs == config.radio.num_prbs


def test_invalid_macro_cell_count():
    raw_config = load_config().model_dump()

    raw_config["macro_cells"]["count"] = 5

    config = NetworkConfig.model_validate(raw_config)

    with pytest.raises(ValueError):
        generate_macro_cells(config)


def test_invalid_inter_site_distance():
    raw_config = load_config().model_dump()

    raw_config["macro_cells"]["inter_site_distance_m"] = 800

    config = NetworkConfig.model_validate(raw_config)

    with pytest.raises(ValueError):
        generate_macro_cells(config)


from src.environment.topology import generate_small_cell_candidates


def test_small_cell_candidate_count():
    config = load_config()

    candidates = generate_small_cell_candidates(config)

    assert len(candidates) == 15


def test_unique_candidate_ids():
    candidates = generate_small_cell_candidates(
        load_config()
    )

    ids = [cell.station_id for cell in candidates]

    assert len(set(ids)) == len(candidates)


def test_unique_candidate_positions():
    candidates = generate_small_cell_candidates(
        load_config()
    )

    positions = [
        (cell.x_m, cell.y_m)
        for cell in candidates
    ]

    assert len(set(positions)) == len(candidates)


def test_candidates_inside_simulation_area():
    config = load_config()

    candidates = generate_small_cell_candidates(config)

    for cell in candidates:

        assert 0 <= cell.x_m <= config.area.width_m
        assert 0 <= cell.y_m <= config.area.height_m


def test_small_cell_properties():
    config = load_config()

    candidates = generate_small_cell_candidates(config)

    for cell in candidates:

        assert cell.cell_type == "small"

        assert cell.z_m == (
            config.small_cells.antenna_height_m
        )

        assert cell.transmit_power_dbm == (
            config.small_cells.transmit_power_dbm
        )

        assert cell.num_prbs == config.radio.num_prbs


def test_no_duplicate_ids_across_network():
    config = load_config()

    macro_cells = generate_macro_cells(config)
    small_cells = generate_small_cell_candidates(config)

    all_cells = macro_cells + small_cells

    ids = [cell.station_id for cell in all_cells]

    assert len(set(ids)) == len(all_cells)


def test_no_macro_candidate_colocation():
    config = load_config()

    macro_cells = generate_macro_cells(config)
    candidates = generate_small_cell_candidates(config)

    for macro in macro_cells:

        for small in candidates:

            distance = math.hypot(
                macro.x_m - small.x_m,
                macro.y_m - small.y_m
            )

            assert distance > 1e-6


def test_candidate_reproducibility():
    config = load_config()

    first = generate_small_cell_candidates(config)
    second = generate_small_cell_candidates(config)

    assert first == second


def test_zero_small_cell_candidates():
    raw_config = load_config().model_dump()

    raw_config["small_cells"]["candidate_count"] = 0

    config = NetworkConfig.model_validate(raw_config)

    candidates = generate_small_cell_candidates(config)

    assert candidates == []
