"""
Compare historical averaging and activity-aware
traffic reconstruction in the RAN-GPT digital twin.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.config import load_config

from src.propagation.channel_cache import (
    load_channel_cache
)

from src.digital_twin.engine import (
    RANDigitalTwin
)

from src.forecasting.demand_reconstruction import (
    load_user_traffic_history,
    reconstruct_user_demand
)

from src.forecasting.activity_reconstruction import (
    reconstruct_activity_aware_demand
)

from scripts.check_forecast_integration import (
    create_actual_traffic,
    compare_results
)


TIMESTAMPS = [
    "2026-11-23 03:00:00",
    "2026-11-23 08:00:00",
    "2026-11-23 12:00:00",
    "2026-11-23 18:00:00",
    "2026-11-23 21:00:00",
    "2026-11-21 12:00:00"
]


def validate_reconstruction(reconstruction):

    demand = reconstruction.reconstructed_demand_mbps

    assert np.isfinite(demand).all()

    assert np.all(demand >= 0)

    assert (
        reconstruction.latest_historical_timestamp
        <
        pd.Timestamp(
            reconstruction.timestamp
        ).to_datetime64()
    )

    for zone, expected in (
        reconstruction.predicted_zone_demand_mbps.items()
    ):

        actual = reconstruction.demand_per_zone[zone]

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-9,
            atol=1e-9
        )


def run_simulation(twin, timestamp, traffic):

    result = twin.simulate(
        timestamp=timestamp,
        traffic=traffic,
        propagation_model="sionna",
        allocation_policy="proportional",
        load_coupling=True
    )

    if not result.converged:

        raise RuntimeError(
            f"Simulation did not converge: {timestamp}"
        )

    return result


def create_scenario_record(
    timestamp,
    method,
    result
):

    allocation = result.allocation

    return {
        "timestamp": timestamp,

        "method": method,

        "demand_mbps":
            allocation.total_demand_mbps,

        "active_users":
            allocation.num_active_users,

        "throughput_mbps":
            allocation.total_throughput_mbps,

        "unmet_demand_mbps":
            allocation.total_unmet_demand_mbps,

        "traffic_satisfaction_percent":
            allocation.traffic_satisfaction * 100,

        "user_satisfaction_percent":
            allocation.user_satisfaction * 100,

        "overloaded_cells":
            result.resources.num_overloaded_stations,

        "converged":
            result.converged,

        "iterations":
            result.iterations
    }


def aggregate_classification(comparisons):

    records = []

    for method, group in comparisons.groupby("model"):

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

        records.append({
            "method": method,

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

    return pd.DataFrame(records)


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
    print("DEMAND RECONSTRUCTION BENCHMARK")
    print("=" * 75)

    print("Users:", history.num_users)
    print("Evaluation timestamps:", len(TIMESTAMPS))
    print("Random seed:", 42)

    scenario_records = []
    comparison_records = []
    zone_records = []

    # =====================================
    # 1. Evaluate each timestamp
    # =====================================

    for timestamp_string in TIMESTAMPS:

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
                "Incomplete zone predictions."
            )

        if rows["zone"].duplicated().any():

            raise ValueError(
                "Duplicate zone predictions."
            )

        predicted_zones = dict(
            zip(
                rows["zone"],
                rows["xgboost_mbps"]
            )
        )

        # Retrieve actual held-out traffic.

        actual_traffic = create_actual_traffic(
            history,
            timestamp
        )

        actual_zones = {
            str(zone): float(
                actual_traffic.demand_mbps[
                    history.user_zones == zone
                ].sum()
            )
            for zone in history.zones
        }

        # =================================
        # 2. Generate reconstruction methods
        # =================================

        mean_forecast = reconstruct_user_demand(
            history=history,
            timestamp=timestamp,
            predicted_zone_demand_mbps=predicted_zones
        )

        activity_forecast = (
            reconstruct_activity_aware_demand(
                history=history,
                timestamp=timestamp,
                predicted_zone_demand_mbps=predicted_zones,
                random_seed=42
            )
        )

        mean_oracle = reconstruct_user_demand(
            history=history,
            timestamp=timestamp,
            predicted_zone_demand_mbps=actual_zones
        )

        activity_oracle = (
            reconstruct_activity_aware_demand(
                history=history,
                timestamp=timestamp,
                predicted_zone_demand_mbps=actual_zones,
                random_seed=42
            )
        )

        reconstructions = {
            "xgboost_mean": mean_forecast,

            "xgboost_activity": activity_forecast,

            "oracle_mean": mean_oracle,

            "oracle_activity": activity_oracle
        }

        for reconstruction in reconstructions.values():

            validate_reconstruction(
                reconstruction
            )

        # =================================
        # 3. Check reproducibility
        # =================================

        repeated = reconstruct_activity_aware_demand(
            history=history,
            timestamp=timestamp,
            predicted_zone_demand_mbps=predicted_zones,
            random_seed=42
        )

        np.testing.assert_array_equal(
            activity_forecast.reconstructed_demand_mbps,
            repeated.reconstructed_demand_mbps
        )

        # =================================
        # 4. Prepare traffic scenarios
        # =================================

        traffic_inputs = {
            "actual": actual_traffic
        }

        for name, reconstruction in (
            reconstructions.items()
        ):

            traffic_inputs[name] = (
                reconstruction.to_traffic_demand()
            )

        results = {}

        # =================================
        # 5. Run the digital twin
        # =================================

        for name, traffic in traffic_inputs.items():

            result = run_simulation(
                twin,
                timestamp,
                traffic
            )

            results[name] = result

            record = create_scenario_record(
                timestamp,
                name,
                result
            )

            scenario_records.append(record)

            print(f"\n{name.upper()}")

            print(
                f"Demand: "
                f"{record['demand_mbps']:.2f} Mbps"
            )

            print(
                "Active users:",
                record["active_users"]
            )

            print(
                f"Throughput: "
                f"{record['throughput_mbps']:.2f} Mbps"
            )

            print(
                f"User satisfaction: "
                f"{record['user_satisfaction_percent']:.2f}%"
            )

            print(
                "Overloaded cells:",
                result.resources.overloaded_station_ids
            )

            # Record activity in each zone.

            for zone in history.zones:

                mask = (
                    history.user_zones == zone
                )

                zone_demand = (
                    traffic.demand_mbps[mask]
                )

                zone_records.append({
                    "timestamp": timestamp,

                    "method": name,

                    "zone": str(zone),

                    "active_users":
                        int(np.sum(zone_demand > 0)),

                    "demand_mbps":
                        float(zone_demand.sum())
                })

        # =================================
        # 6. Compare against actual traffic
        # =================================

        actual_result = results["actual"]

        actual_active_users = (
            actual_result.allocation.num_active_users
        )

        for name in reconstructions:

            predicted_result = results[name]

            assert (
                actual_result.station_ids
                == predicted_result.station_ids
            )

            comparison = compare_results(
                actual_result,
                predicted_result,
                name
            )

            predicted_active_users = (
                predicted_result.allocation
                .num_active_users
            )

            comparison["timestamp"] = timestamp

            comparison["actual_active_users"] = (
                actual_active_users
            )

            comparison["predicted_active_users"] = (
                predicted_active_users
            )

            comparison["active_user_absolute_error"] = (
                abs(
                    actual_active_users
                    - predicted_active_users
                )
            )

            comparison_records.append(comparison)

    # =====================================
    # 7. Aggregate results
    # =====================================

    scenarios = pd.DataFrame(
        scenario_records
    )

    comparisons = pd.DataFrame(
        comparison_records
    )

    zone_results = pd.DataFrame(
        zone_records
    )

    metrics = [
        "actual_active_users",
        "predicted_active_users",
        "active_user_absolute_error",
        "cell_load_mae_percentage_points",
        "throughput_error_mbps",
        "unmet_demand_error_mbps",
        "user_satisfaction_error_pp"
    ]

    summary = comparisons.groupby(
        "model"
    )[metrics].mean().reset_index()

    classification = aggregate_classification(
        comparisons
    )

    print("\n" + "=" * 75)
    print("AGGREGATE RECONSTRUCTION RESULTS")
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

    # =====================================
    # 8. Calculate relative improvements
    # =====================================

    indexed = summary.set_index("model")

    improvement_records = []

    error_metrics = [
        "active_user_absolute_error",
        "cell_load_mae_percentage_points",
        "throughput_error_mbps",
        "unmet_demand_error_mbps",
        "user_satisfaction_error_pp"
    ]

    for experiment in ["xgboost", "oracle"]:

        for metric in error_metrics:

            baseline = float(
                indexed.loc[
                    f"{experiment}_mean",
                    metric
                ]
            )

            improved = float(
                indexed.loc[
                    f"{experiment}_activity",
                    metric
                ]
            )

            reduction = (
                100 * (baseline - improved) / baseline
                if baseline > 0 else np.nan
            )

            improvement_records.append({
                "experiment": experiment,

                "metric": metric,

                "historical_mean": baseline,

                "activity_aware": improved,

                "error_reduction_percent": reduction
            })

    improvements = pd.DataFrame(
        improvement_records
    )

    print("\nACTIVITY-AWARE IMPROVEMENTS")

    print(
        improvements.round(4)
        .to_string(index=False)
    )

    # =====================================
    # 9. Save results
    # =====================================

    output_dir = Path(
        "results/reconstruction_comparison"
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

    zone_results.to_csv(
        output_dir / "zone_activity.csv",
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

    improvements.to_csv(
        output_dir / "improvements.csv",
        index=False
    )

    # =====================================
    # 10. Final validations
    # =====================================

    assert len(scenarios) == (
        len(TIMESTAMPS) * 5
    )

    assert len(comparisons) == (
        len(TIMESTAMPS) * 4
    )

    assert scenarios["converged"].all()

    print(
        f"\nTotal runtime: "
        f"{time.perf_counter() - start:.4f} seconds"
    )

    print("\n[PASS] Historical user alignment validated")
    print("[PASS] Zone demand conservation validated")
    print("[PASS] Historical cutoff validated")
    print("[PASS] Random seed reproducibility validated")
    print("[PASS] Both reconstruction methods evaluated")
    print("[PASS] Oracle diagnostic completed")
    print("[PASS] All digital twin simulations converged")
    print("[PASS] Experimental results saved")


if __name__ == "__main__":

    main()