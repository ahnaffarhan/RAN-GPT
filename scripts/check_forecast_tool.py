import json
import math
import time

from src.agent.tools import EngineeringTools


def main():

    print("=" * 65)
    print("RAN-GPT FORECASTING TOOL VALIDATION")
    print("=" * 65)

    start = time.perf_counter()

    tools = EngineeringTools()

    print(
        f"\nInitialization time: "
        f"{time.perf_counter() - start:.6f} s"
    )

    timestamp = "2026-11-23 18:00:00"

    # Test XGBoost forecast.
    start = time.perf_counter()

    forecast = tools.forecast_traffic(
        timestamp=timestamp,
        model="xgboost",
    )

    forecast_time = time.perf_counter() - start

    print("\nXGBOOST FORECAST")

    print(
        json.dumps(
            forecast,
            indent=2,
            allow_nan=False,
        )
    )

    assert forecast["num_zones"] == 5

    assert math.isclose(
        forecast["total_predicted_demand_mbps"],
        1164.8148,
        abs_tol=0.01,
    )

    zone_total = sum(
        forecast[
            "predicted_demand_per_zone_mbps"
        ].values()
    )

    assert math.isclose(
        zone_total,
        forecast["total_predicted_demand_mbps"],
        abs_tol=0.001,
    )

    # Test persistence forecast.
    persistence = tools.forecast_traffic(
        timestamp=timestamp,
        model="persistence",
    )

    print("\nPERSISTENCE FORECAST")

    print(
        json.dumps(
            persistence,
            indent=2,
            allow_nan=False,
        )
    )

    # Test user-level demand reconstruction.
    start = time.perf_counter()

    traffic = tools._build_forecast_traffic(
        timestamp=timestamp,
        model="xgboost",
    )

    reconstruction_time = (
        time.perf_counter() - start
    )

    print("\nRECONSTRUCTED USER DEMAND")

    print(f"Total users: {traffic.num_users}")

    print(
        f"Active users: "
        f"{traffic.num_active_users}"
    )

    print(
        f"Total demand: "
        f"{traffic.total_demand_mbps:.4f} Mbps"
    )

    print(
        json.dumps(
            traffic.demand_per_zone,
            indent=2,
        )
    )

    assert traffic.num_users == 500

    assert math.isclose(
        traffic.total_demand_mbps,
        forecast["total_predicted_demand_mbps"],
        abs_tol=0.001,
    )

    # Verify integration with the digital twin.
    start = time.perf_counter()

    simulation = tools.twin.simulate(
        timestamp=traffic.timestamp,
        traffic=traffic,
        propagation_model="sionna",
        allocation_policy="proportional",
        load_coupling=True,
    )

    simulation_time = time.perf_counter() - start

    print("\nDIGITAL TWIN INTEGRATION")

    print(
        json.dumps(
            simulation.summary(),
            indent=2,
            allow_nan=False,
        )
    )

    assert simulation.converged

    assert math.isclose(
        simulation.allocation.total_throughput_mbps,
        475.0,
        abs_tol=0.1,
    )

    # Verify invalid input rejection.
    invalid_requests = [
        ("2026-12-30 18:00:00", "xgboost"),
        ("2026-11-23 18:07:00", "xgboost"),
        ("2026-11-23 18:00:00", "unknown"),
    ]

    for invalid_timestamp, invalid_model in (
        invalid_requests
    ):
        try:
            tools.forecast_traffic(
                timestamp=invalid_timestamp,
                model=invalid_model,
            )
        except ValueError as error:
            print(f"\nCorrectly rejected: {error}")
        else:
            raise AssertionError(
                "Invalid forecast request was accepted."
            )

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print("Prediction loading: PASS")
    print("XGBoost forecast: PASS")
    print("Persistence forecast: PASS")
    print("Zone demand conservation: PASS")
    print("User demand reconstruction: PASS")
    print("Digital twin integration: PASS")
    print("Invalid input rejection: PASS")

    print(
        f"\nForecast retrieval time: "
        f"{forecast_time:.6f} s"
    )

    print(
        f"Demand reconstruction time: "
        f"{reconstruction_time:.6f} s"
    )

    print(
        f"Digital twin execution time: "
        f"{simulation_time:.6f} s"
    )

    print("\nALL FORECAST TOOL TESTS PASSED")


if __name__ == "__main__":
    main()