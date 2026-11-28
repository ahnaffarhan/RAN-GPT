"""
Evaluate forecast-driven network digital twin simulations.

Compare:
1. Actual held-out user traffic
2. Persistence-based predicted traffic
3. XGBoost-based predicted traffic
4. Actual zone totals with reconstructed user demand

The fourth scenario isolates reconstruction error.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.config import load_config

from src.propagation.channel_cache import (
    load_channel_cache
)

from src.environment.traffic import (
    TrafficDemandResult
)

from src.forecasting.demand_reconstruction import (
    load_user_traffic_history,
    reconstruct_user_demand
)

from src.digital_twin.engine import (
    RANDigitalTwin
)


def create_actual_traffic(history, timestamp):
    """
    Retrieve actual held-out individual user demand.

    Used only for evaluation, never for forecasting.
    """

    target = pd.Timestamp(
        timestamp
    ).to_datetime64()

    indices = np.flatnonzero(
        history.timestamps == target
    )

    if len(indices) != 1:
        raise ValueError(
            f"Timestamp not found: {timestamp}"
        )

    demand = history.demand_mbps[
        indices[0]
    ].astype(np.float64)

    return TrafficDemandResult(
        timestamp=pd.Timestamp(
            timestamp
        ).to_pydatetime(),

        user_ids=history.user_ids,

        user_zones=history.user_zones.copy(),

        application_names=np.full(
            history.num_users,
            "historical",
            dtype="U16"
        ),

        is_active=demand > 0,

        demand_mbps=demand
    )


def evaluate_congestion(actual, predicted):
    """
    Compare predicted and actual overloaded cells.
    """

    actual = np.asarray(actual, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)

    tp = int(np.sum(actual & predicted))

    fp = int(np.sum(~actual & predicted))

    fn = int(np.sum(actual & ~predicted))

    tn = int(np.sum(~actual & ~predicted))

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    accuracy = (
        (tp + tn)
        / len(actual)
    )

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy
    }


def compare_results(
    actual_result,
    predicted_result,
    model_name
):

    actual_load = (
        actual_result.resources.offered_load
    )

    predicted_load = (
        predicted_result.resources.offered_load
    )

    congestion = evaluate_congestion(
        actual_result.resources.overloaded,
        predicted_result.resources.overloaded
    )

    return {
        "model": model_name,

        "cell_load_mae_percentage_points":
            float(
                np.mean(
                    np.abs(
                        actual_load - predicted_load
                    )
                ) * 100
            ),

        "throughput_error_mbps":
            abs(
                actual_result.allocation
                .total_throughput_mbps
                -
                predicted_result.allocation
                .total_throughput_mbps
            ),

        "unmet_demand_error_mbps":
            abs(
                actual_result.allocation
                .total_unmet_demand_mbps
                -
                predicted_result.allocation
                .total_unmet_demand_mbps
            ),

        "user_satisfaction_error_pp":
            abs(
                actual_result.allocation
                .user_satisfaction
                -
                predicted_result.allocation
                .user_satisfaction
            ) * 100,

        **congestion
    }


def main():

    start = time.perf_counter()

    config = load_config()

    cache = load_channel_cache(
        config=config
    )

    history = load_user_traffic_history()

    twin = RANDigitalTwin(
        config=config,
        cache=cache
    )

    predictions = pd.read_csv(
        "results/forecasting/test_predictions.csv",
        parse_dates=["timestamp"]
    )

    assert history.user_ids == cache.user_ids

    np.testing.assert_array_equal(
        history.user_zones,
        cache.user_zones
    )

    print("=" * 75)
    print("FORECAST-DRIVEN DIGITAL TWIN")
    print("=" * 75)

    print("Users:", history.num_users)
    print("Historical timestamps:",
          history.num_timestamps)

    print("Test predictions:", len(predictions))

    # Fixed evaluation timestamps covering
    # different traffic conditions.

    timestamps = [
        "2026-11-23 03:00:00",
        "2026-11-23 08:00:00",
        "2026-11-23 12:00:00",
        "2026-11-23 18:00:00",
        "2026-11-23 21:00:00",
        "2026-11-21 12:00:00"
    ]

    scenario_records = []
    comparison_records = []
    cell_records = []

    for timestamp_string in timestamps:

        timestamp = pd.Timestamp(
            timestamp_string
        ).to_pydatetime()

        print("\n" + "=" * 75)
        print("TIMESTAMP:", timestamp)
        print("=" * 75)

        rows = predictions[
            predictions["timestamp"] == timestamp
        ]

        if len(rows) != len(history.zones):
            raise ValueError(
                f"Incomplete predictions: {timestamp}"
            )

        if rows["zone"].duplicated().any():
            raise ValueError(
                "Duplicate zone predictions."
            )

        # Extract predictions for each zone.

        persistence_zones = dict(
            zip(
                rows["zone"],
                rows["persistence_mbps"]
            )
        )

        xgboost_zones = dict(
            zip(
                rows["zone"],
                rows["xgboost_mbps"]
            )
        )

        # Reconstruct user demand using only
        # historical observations.

        persistence = reconstruct_user_demand(
            history=history,
            timestamp=timestamp,
            predicted_zone_demand_mbps=
                persistence_zones
        )

        xgboost = reconstruct_user_demand(
            history=history,
            timestamp=timestamp,
            predicted_zone_demand_mbps=
                xgboost_zones
        )

        # Actual demand is retrieved separately
        # for ground-truth evaluation.

        actual_traffic = create_actual_traffic(
            history,
            timestamp
        )

        actual_zones = {
            zone: float(
                actual_traffic.demand_mbps[
                    history.user_zones == zone
                ].sum()
            )
            for zone in history.zones
        }

        # Diagnostic scenario:
        # Perfect zone-level predictions, but
        # reconstructed individual user demand.

        oracle = reconstruct_user_demand(
            history=history,
            timestamp=timestamp,
            predicted_zone_demand_mbps=
                actual_zones
        )

        # Validate absence of future information
        # in historical reconstruction.

        for reconstruction in [
            persistence,
            xgboost,
            oracle
        ]:

            assert (
                reconstruction
                .latest_historical_timestamp
                <
                pd.Timestamp(timestamp)
                .to_datetime64()
            )

            for zone, demand in (
                reconstruction
                .predicted_zone_demand_mbps.items()
            ):

                np.testing.assert_allclose(
                    reconstruction
                    .demand_per_zone[zone],
                    demand,
                    rtol=1e-9,
                    atol=1e-9
                )

        # Run identical network configurations
        # using different traffic inputs.

        traffic_inputs = {
            "actual": actual_traffic,

            "persistence":
                persistence.to_traffic_demand(),

            "xgboost":
                xgboost.to_traffic_demand(),

            "oracle_zone_totals":
                oracle.to_traffic_demand()
        }

        results = {}

        for name, traffic in (
            traffic_inputs.items()
        ):

            result = twin.simulate(
                timestamp=timestamp,
                traffic=traffic,
                propagation_model="sionna",
                allocation_policy="proportional",
                load_coupling=True
            )

            results[name] = result

            if not result.converged:
                raise RuntimeError(
                    f"Digital twin did not converge: "
                    f"{name}, {timestamp}"
                )

            record = {
                "timestamp": timestamp,

                "model": name,

                "demand_mbps":
                    result.allocation
                    .total_demand_mbps,

                "throughput_mbps":
                    result.allocation
                    .total_throughput_mbps,

                "unmet_demand_mbps":
                    result.allocation
                    .total_unmet_demand_mbps,

                "traffic_satisfaction_percent":
                    result.allocation
                    .traffic_satisfaction * 100,

                "user_satisfaction_percent":
                    result.allocation
                    .user_satisfaction * 100,

                "active_users":
                    result.allocation
                    .num_active_users,

                "overloaded_cells":
                    result.resources
                    .num_overloaded_stations,

                "converged":
                    result.converged,

                "iterations":
                    result.iterations
            }

            scenario_records.append(record)

            print(f"\n{name.upper()}")

            print(
                f"Demand: "
                f"{record['demand_mbps']:.2f} Mbps"
            )

            print(
                f"Throughput: "
                f"{record['throughput_mbps']:.2f} Mbps"
            )

            print(
                f"Traffic satisfaction: "
                f"{record['traffic_satisfaction_percent']:.2f}%"
            )

            print(
                f"User satisfaction: "
                f"{record['user_satisfaction_percent']:.2f}%"
            )

            print(
                "Active users:",
                record["active_users"]
            )

            print(
                "Overloaded cells:",
                result.resources
                .overloaded_station_ids
            )

            for index, station_id in enumerate(
                result.station_ids
            ):

                cell_records.append({
                    "timestamp": timestamp,

                    "model": name,

                    "station_id": station_id,

                    "offered_load":
                        result.resources
                        .offered_load[index],

                    "overloaded":
                        bool(
                            result.resources
                            .overloaded[index]
                        )
                })

        # Compare forecast-driven simulations
        # against actual user traffic.

        actual_result = results["actual"]

        for name in [
            "persistence",
            "xgboost",
            "oracle_zone_totals"
        ]:

            assert (
                actual_result.station_ids
                == results[name].station_ids
            )

            comparison = compare_results(
                actual_result,
                results[name],
                name
            )

            comparison["timestamp"] = timestamp

            comparison_records.append(
                comparison
            )

        print(
            "\nHistorical reconstruction:",
            xgboost.historical_selection_method
        )

        print(
            "Historical samples:",
            xgboost.historical_sample_count
        )

        print(
            "Latest historical observation:",
            xgboost.latest_historical_timestamp
        )

    # =====================================
    # Aggregate experimental results
    # =====================================

    scenarios = pd.DataFrame(
        scenario_records
    )

    comparisons = pd.DataFrame(
        comparison_records
    )

    cells = pd.DataFrame(
        cell_records
    )

    error_columns = [
        "cell_load_mae_percentage_points",
        "throughput_error_mbps",
        "unmet_demand_error_mbps",
        "user_satisfaction_error_pp"
    ]

    summary = comparisons.groupby(
        "model"
    )[error_columns].mean().reset_index()

    # Aggregate congestion classification
    # across all timestamps and cells.

    classification_records = []

    for name, group in comparisons.groupby(
        "model"
    ):

        tp = int(group["true_positives"].sum())
        fp = int(group["false_positives"].sum())
        fn = int(group["false_negatives"].sum())
        tn = int(group["true_negatives"].sum())

        precision = (
            tp / (tp + fp)
            if tp + fp else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall else 0.0
        )

        classification_records.append({
            "model": name,

            "precision": precision,

            "recall": recall,

            "f1": f1,

            "accuracy":
                (tp + tn) / (tp + fp + fn + tn),

            "true_positives": tp,

            "false_positives": fp,

            "false_negatives": fn,

            "true_negatives": tn
        })

    classification = pd.DataFrame(
        classification_records
    )

    print("\n" + "=" * 75)
    print("AGGREGATE NETWORK PREDICTION ERRORS")
    print("=" * 75)

    print(
        summary.round(4)
        .to_string(index=False)
    )

    print("\nCONGESTION CLASSIFICATION")

    print(
        classification.round(4)
        .to_string(index=False)
    )

    # Save experimental results.

    output_dir = Path(
        "results/forecast_integration"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    scenarios.to_csv(
        output_dir / "scenarios.csv",
        index=False
    )

    comparisons.to_csv(
        output_dir / "comparisons.csv",
        index=False
    )

    cells.to_csv(
        output_dir / "cell_loads.csv",
        index=False
    )

    summary.to_csv(
        output_dir / "summary.csv",
        index=False
    )

    classification.to_csv(
        output_dir / "congestion_metrics.csv",
        index=False
    )

    # Final validations.

    assert len(scenarios) == (
        len(timestamps) * 4
    )

    assert len(comparisons) == (
        len(timestamps) * 3
    )

    assert scenarios["converged"].all()

    print(
        f"\nTotal runtime: "
        f"{time.perf_counter() - start:.4f} seconds"
    )

    print("\n[PASS] Historical user alignment validated")
    print("[PASS] Demand conservation validated")
    print("[PASS] Historical cutoff validated")
    print("[PASS] Forecast-driven simulation completed")
    print("[PASS] Ground-truth comparison completed")
    print("[PASS] Reconstruction diagnostic completed")
    print("[PASS] Congestion classification completed")
    print("[PASS] Experimental results saved")


if __name__ == "__main__":
    main()