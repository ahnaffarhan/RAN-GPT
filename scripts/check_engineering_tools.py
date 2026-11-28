import json
import time

from src.agent.tools import EngineeringTools


def main():

    print("=" * 65)
    print("RAN-GPT ENGINEERING TOOLS VALIDATION")
    print("=" * 65)

    initialization_start = time.perf_counter()

    tools = EngineeringTools()

    initialization_time = (
        time.perf_counter() - initialization_start
    )

    print(
        f"\nInitialization time: "
        f"{initialization_time:.6f} s"
    )

    start = time.perf_counter()

    overview = tools.get_network_overview()

    execution_time = (
        time.perf_counter() - start
    )

    print("\nNETWORK OVERVIEW")
    print(
        json.dumps(
            overview,
            indent=2,
            allow_nan=False,
        )
    )

    infrastructure = overview["infrastructure"]
    population = overview["population"]
    radio = overview["radio_configuration"]

    # Validate known network configuration.

    assert population["total_users"] == 500

    assert (
        infrastructure["active_macro_cells"] == 7
    )

    assert (
        infrastructure["candidate_small_cells"] == 15
    )

    assert radio["prbs_per_cell"] == 106

    assert (
        infrastructure["baseline_total_prbs"] == 742
    )

    assert (
        overview["propagation"]["cached_radio_links"]
        == 11000
    )

    assert sum(
        population["users_per_zone"].values()
    ) == 500

    macro_ids = {
        station["station_id"]
        for station in infrastructure["macro_cells"]
    }

    small_ids = {
        station["station_id"]
        for station in
        infrastructure["small_cell_candidates"]
    }

    assert len(macro_ids) == 7
    assert len(small_ids) == 15

    assert macro_ids.isdisjoint(small_ids)

    # Verify that results are JSON serializable.

    serialized = json.dumps(
        overview,
        allow_nan=False,
    )

    restored = json.loads(serialized)

    assert restored == overview

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print("Configuration loading: PASS")
    print("Channel cache loading: PASS")
    print("Digital twin initialization: PASS")
    print("Network topology validation: PASS")
    print("Population validation: PASS")
    print("Radio configuration validation: PASS")
    print("Station ID validation: PASS")
    print("JSON serialization: PASS")

    print(
        f"\nTool execution time: "
        f"{execution_time:.6f} s"
    )

    print(
        f"JSON response size: "
        f"{len(serialized.encode('utf-8'))} bytes"
    )

    print("\nALL ENGINEERING TOOL TESTS PASSED")


if __name__ == "__main__":
    main()