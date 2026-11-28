import json
import math
import time

from src.agent.network_tools import (
    NetworkEngineeringTools,
)

from src.agent.congestion import (
    classify_congestion,
)


def main():

    print("=" * 65)
    print("RAN-GPT CONGESTION TOOL VALIDATION")
    print("=" * 65)

    tools = NetworkEngineeringTools()

    timestamp = "2026-11-23 18:00:00"

    start = time.perf_counter()

    report = tools.analyze_congestion(
        timestamp=timestamp,
    )

    runtime = time.perf_counter() - start

    print("\nNETWORK SUMMARY")

    summary = report["network_summary"]

    print(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        )
    )

    print("\nCELL CONGESTION RANKING")

    print(
        f"{'Cell':<8}"
        f"{'Load (%)':>12}"
        f"{'Required':>12}"
        f"{'Deficit':>12}"
        f"{'Unmet Mbps':>14}"
        f"{'Status':>18}"
    )

    print("-" * 76)

    cells = report[
        "cells_ranked_by_congestion"
    ]

    for cell in cells:

        print(
            f"{cell['station_id']:<8}"
            f"{cell['offered_load_percent']:>12.2f}"
            f"{cell['required_prbs']:>12.2f}"
            f"{cell['resource_deficit_prbs']:>12.2f}"
            f"{cell['unmet_demand_mbps']:>14.2f}"
            f"{cell['congestion_status']:>18}"
        )

    print("\nCONGESTION CLASSIFICATION")

    print(
        json.dumps(
            report["congestion_classification"],
            indent=2,
        )
    )

    # Validate baseline network results.

    assert summary["total_cells"] == 7

    assert summary["total_users"] == 500

    assert summary["active_users"] == 493

    assert summary["total_available_prbs"] == 742

    assert summary["num_overloaded_cells"] == 6

    assert summary["converged"]

    assert math.isclose(
        summary["total_demand_mbps"],
        1164.8148,
        abs_tol=0.01,
    )

    assert math.isclose(
        summary["total_throughput_mbps"],
        474.9981,
        abs_tol=0.01,
    )

    assert math.isclose(
        summary["total_resource_deficit_prbs"],
        982.2022,
        abs_tol=0.01,
    )

    # Validate congestion ranking.

    loads = [
        cell["offered_load_percent"]
        for cell in cells
    ]

    assert loads == sorted(
        loads,
        reverse=True,
    )

    # Validate resource utilization.

    for cell in cells:

        assert (
            0 <= cell["utilization_percent"]
            <= 100.0001
        )

        assert (
            cell["resource_deficit_prbs"] >= 0
        )

    # Validate cell-level conservation.

    assert sum(
        cell["associated_users"]
        for cell in cells
    ) == 500

    assert math.isclose(
        sum(
            cell["demand_mbps"]
            for cell in cells
        ),
        summary["total_demand_mbps"],
        abs_tol=0.001,
    )

    assert math.isclose(
        sum(
            cell["unmet_demand_mbps"]
            for cell in cells
        ),
        summary["total_unmet_demand_mbps"],
        abs_tol=0.001,
    )

    # Validate classification boundaries.

    assert classify_congestion(0.5) == "normal"

    assert (
        classify_congestion(0.85)
        == "near_capacity"
    )

    assert (
        classify_congestion(1.0)
        == "near_capacity"
    )

    assert (
        classify_congestion(1.01)
        == "overloaded"
    )

    assert (
        classify_congestion(2.0)
        == "critical"
    )

    # Verify inherited functionality.

    overview = tools.get_network_overview()

    assert (
        overview["population"]["total_users"]
        == 500
    )

    forecast = tools.forecast_traffic(
        timestamp
    )

    assert forecast["num_zones"] == 5

    # Compare against a low-demand period.

    night_report = tools.analyze_congestion(
        timestamp="2026-11-23 03:00:00",
    )

    print("\nNIGHT-TIME NETWORK SUMMARY")

    print(
        json.dumps(
            night_report["network_summary"],
            indent=2,
            allow_nan=False,
        )
    )

    assert (
        night_report["network_summary"][
            "total_demand_mbps"
        ]
        < summary["total_demand_mbps"]
    )

    # Validate JSON serialization.

    serialized = json.dumps(
        report,
        allow_nan=False,
    )

    json.loads(serialized)

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print("Baseline network validation: PASS")
    print("Congestion ranking: PASS")
    print("Resource utilization bounds: PASS")
    print("Cell demand conservation: PASS")
    print("Congestion classification: PASS")
    print("Inherited engineering tools: PASS")
    print("Night-time comparison: PASS")
    print("JSON serialization: PASS")

    print(
        f"\nCongestion analysis time: "
        f"{runtime:.6f} s"
    )

    print(
        f"JSON response size: "
        f"{len(serialized.encode('utf-8'))} bytes"
    )

    print("\nALL CONGESTION TOOL TESTS PASSED")


if __name__ == "__main__":
    main()