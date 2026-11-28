"""
Forecast-driven exhaustive capacity optimization.

Select infrastructure using predicted traffic,
then evaluate the recommendation on actual
held-out user demand.
"""

from pathlib import Path
from datetime import datetime
import json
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

from src.optimization.exhaustive import (
    evaluate_deployment,
    exhaustive_search
)

from scripts.check_forecast_integration import (
    create_actual_traffic
)


TIMESTAMP = datetime(2026, 11, 23, 18, 0)

MAX_DEPLOYMENTS = 3

PROPAGATION_MODEL = "sionna"

ALLOCATION_POLICY = "proportional"

SMALL_CELL_BIAS_DB = 0.0


def calculate_improvements(baseline, optimized):

    unmet_reduction = (
        baseline.unmet_demand_mbps
        - optimized.unmet_demand_mbps
    )

    throughput_gain = (
        optimized.throughput_mbps
        - baseline.throughput_mbps
    )

    return {
        "throughput_gain_mbps":
            throughput_gain,

        "throughput_gain_percent":
            (
                100 * throughput_gain
                / baseline.throughput_mbps
                if baseline.throughput_mbps > 0
                else None
            ),

        "unmet_demand_reduction_mbps":
            unmet_reduction,

        "unmet_demand_reduction_percent":
            (
                100 * unmet_reduction
                / baseline.unmet_demand_mbps
                if baseline.unmet_demand_mbps > 0
                else None
            ),

        "traffic_satisfaction_gain_pp":
            100 * (
                optimized.traffic_satisfaction
                - baseline.traffic_satisfaction
            ),

        "user_satisfaction_gain_pp":
            100 * (
                optimized.user_satisfaction
                - baseline.user_satisfaction
            ),

        "overloaded_cells_reduction":
            (
                baseline.num_overloaded_cells
                - optimized.num_overloaded_cells
            ),

        "fairness_gain":
            (
                optimized.satisfaction_fairness
                - baseline.satisfaction_fairness
            )
    }


def print_evaluation(title, evaluation):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    print(
        "Deployment:",
        evaluation.scenario_id
    )

    print(
        "New small cells:",
        evaluation.num_deployments
    )

    print(
        f"Total demand: "
        f"{evaluation.total_demand_mbps:.2f} Mbps"
    )

    print(
        f"Throughput: "
        f"{evaluation.throughput_mbps:.2f} Mbps"
    )

    print(
        f"Unmet demand: "
        f"{evaluation.unmet_demand_mbps:.2f} Mbps"
    )

    print(
        f"Traffic satisfaction: "
        f"{evaluation.traffic_satisfaction * 100:.2f}%"
    )

    print(
        f"User satisfaction: "
        f"{evaluation.user_satisfaction * 100:.2f}%"
    )

    print(
        f"Satisfaction fairness: "
        f"{evaluation.satisfaction_fairness:.4f}"
    )

    print(
        f"5th percentile throughput: "
        f"{evaluation.fifth_percentile_throughput_mbps:.4f} Mbps"
    )

    print(
        "Overloaded cells:",
        evaluation.overloaded_cells
    )

    print(
        f"Maximum offered load: "
        f"{evaluation.maximum_offered_load * 100:.2f}%"
    )

    print(
        f"Mean utilization: "
        f"{evaluation.mean_utilization * 100:.2f}%"
    )

    print(
        "Converged:",
        evaluation.converged
    )


def main():

    start = time.perf_counter()

    # =====================================
    # 1. Load existing project components
    # =====================================

    config = load_config()

    cache = load_channel_cache(
        config=config
    )

    history = load_user_traffic_history()

    twin = RANDigitalTwin(
        config=config,
        cache=cache
    )

    assert history.user_ids == cache.user_ids

    np.testing.assert_array_equal(
        history.user_zones,
        cache.user_zones
    )

    predictions = pd.read_csv(
        "results/forecasting/test_predictions.csv",
        parse_dates=["timestamp"]
    )

    rows = predictions[
        predictions["timestamp"] == TIMESTAMP
    ]

    if len(rows) != len(history.zones):

        raise ValueError(
            "Incomplete forecast predictions."
        )

    if rows["zone"].duplicated().any():

        raise ValueError(
            "Duplicate forecast zones."
        )

    predicted_zones = dict(
        zip(
            rows["zone"],
            rows["xgboost_mbps"]
        )
    )

    # =====================================
    # 2. Reconstruct predicted user demand
    # =====================================

    reconstruction = reconstruct_user_demand(
        history=history,
        timestamp=TIMESTAMP,
        predicted_zone_demand_mbps=predicted_zones
    )

    forecast_traffic = (
        reconstruction.to_traffic_demand()
    )

    assert (
        reconstruction.latest_historical_timestamp
        <
        np.datetime64(TIMESTAMP)
    )

    print("=" * 70)
    print("RAN-GPT CAPACITY PLANNING EXPERIMENT")
    print("=" * 70)

    print("Timestamp:", TIMESTAMP)

    print("Forecast model: XGBoost")

    print("Reconstruction: Historical averaging")

    print("Forecast horizon: 15 minutes")

    print(
        "Candidate sites:",
        len(cache.small_station_ids)
    )

    print("Maximum deployments:", MAX_DEPLOYMENTS)

    print("\nPredicted demand by zone:")

    for zone, demand in predicted_zones.items():

        print(
            f"  {zone:15s}: "
            f"{demand:8.2f} Mbps"
        )

    print(
        f"\nTotal predicted demand: "
        f"{forecast_traffic.total_demand_mbps:.2f} Mbps"
    )

    # =====================================
    # 3. Exhaustive forecast-driven search
    # =====================================

    search = exhaustive_search(

        twin=twin,

        traffic=forecast_traffic,

        candidate_ids=cache.small_station_ids,

        max_deployments=MAX_DEPLOYMENTS,

        propagation_model=PROPAGATION_MODEL,

        allocation_policy=ALLOCATION_POLICY,

        small_cell_bias_db=SMALL_CELL_BIAS_DB,

        verbose=True,

        progress_interval=50

    )

    baseline = search.baseline

    best = search.best

    print_evaluation(
        "FORECAST: BASELINE NETWORK",
        baseline
    )

    print_evaluation(
        "FORECAST: OPTIMIZED NETWORK",
        best
    )

    # =====================================
    # 4. Budget-performance trade-off
    # =====================================

    budget_records = []

    for budget in range(MAX_DEPLOYMENTS + 1):

        evaluation = search.best_for_budget(
            budget
        )

        record = evaluation.to_record()

        record["maximum_budget"] = budget

        record.update(
            calculate_improvements(
                baseline,
                evaluation
            )
        )

        budget_records.append(record)

    budget_results = pd.DataFrame(
        budget_records
    )

    print("\n" + "=" * 70)
    print("BUDGET-PERFORMANCE TRADE-OFF")
    print("=" * 70)

    budget_columns = [
        "maximum_budget",
        "scenario_id",
        "num_deployments",
        "throughput_mbps",
        "unmet_demand_mbps",
        "traffic_satisfaction_percent",
        "user_satisfaction_percent"
    ]

    print(
        budget_results[budget_columns]
        .round(4)
        .to_string(index=False)
    )

    # =====================================
    # 5. Display top ten configurations
    # =====================================

    ranked = search.to_dataframe()

    top_ten = ranked[
        ranked["converged"]
    ].head(10)

    ranking_columns = [
        "scenario_id",
        "num_deployments",
        "throughput_mbps",
        "unmet_demand_mbps",
        "user_satisfaction_percent",
        "num_overloaded_cells"
    ]

    print("\nTOP TEN DEPLOYMENT CONFIGURATIONS")

    print(
        top_ten[ranking_columns]
        .round(4)
        .to_string(index=False)
    )

    # =====================================
    # 6. Evaluate selected infrastructure
    #    using actual held-out user demand
    # =====================================

    actual_traffic = create_actual_traffic(
        history,
        TIMESTAMP
    )

    actual_baseline = evaluate_deployment(

        twin=twin,

        scenario=baseline.scenario,

        traffic=actual_traffic,

        propagation_model=PROPAGATION_MODEL,

        allocation_policy=ALLOCATION_POLICY,

        small_cell_bias_db=SMALL_CELL_BIAS_DB

    )

    actual_optimized = evaluate_deployment(

        twin=twin,

        scenario=best.scenario,

        traffic=actual_traffic,

        propagation_model=PROPAGATION_MODEL,

        allocation_policy=ALLOCATION_POLICY,

        small_cell_bias_db=SMALL_CELL_BIAS_DB

    )

    if not (
        actual_baseline.converged
        and actual_optimized.converged
    ):

        raise RuntimeError(
            "Held-out evaluation did not converge."
        )

    print_evaluation(
        "ACTUAL TRAFFIC: BASELINE NETWORK",
        actual_baseline
    )

    print_evaluation(
        "ACTUAL TRAFFIC: FORECAST-SELECTED DEPLOYMENT",
        actual_optimized
    )

    # =====================================
    # 7. Compare forecast and actual gains
    # =====================================

    forecast_improvements = (
        calculate_improvements(
            baseline,
            best
        )
    )

    actual_improvements = (
        calculate_improvements(
            actual_baseline,
            actual_optimized
        )
    )

    improvement_comparison = pd.DataFrame({

        "forecast": forecast_improvements,

        "actual": actual_improvements

    })

    print("\n" + "=" * 70)
    print("FORECAST VS ACTUAL IMPROVEMENTS")
    print("=" * 70)

    print(
        improvement_comparison
        .round(4)
        .to_string()
    )

    # =====================================
    # 8. Record selected site coordinates
    # =====================================

    selected_sites = []

    for station_id in best.scenario.small_cell_ids:

        index = cache.get_station_indices(
            [station_id]
        )[0]

        position = cache.station_positions[index]

        selected_sites.append({

            "station_id": station_id,

            "x_m": float(position[0]),

            "y_m": float(position[1]),

            "z_m": float(position[2])

        })

    print("\nSELECTED SMALL-CELL LOCATIONS")

    for site in selected_sites:

        print(
            f"{site['station_id']}: "
            f"({site['x_m']:.2f}, "
            f"{site['y_m']:.2f}, "
            f"{site['z_m']:.2f}) m"
        )

    # =====================================
    # 9. Save experimental results
    # =====================================

    output_dir = Path(
        "results/exhaustive_optimization"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    ranked.to_csv(
        output_dir / "all_configurations.csv",
        index=False
    )

    top_ten.to_csv(
        output_dir / "top_10_configurations.csv",
        index=False
    )

    budget_results.to_csv(
        output_dir / "budget_tradeoff.csv",
        index=False
    )

    improvement_comparison.to_csv(
        output_dir / "improvements.csv"
    )

    evaluation_records = []

    for label, evaluation in [

        ("forecast_baseline", baseline),

        ("forecast_optimized", best),

        ("actual_baseline", actual_baseline),

        ("actual_optimized", actual_optimized)

    ]:

        record = evaluation.to_record()

        record["evaluation_type"] = label

        evaluation_records.append(record)

    pd.DataFrame(
        evaluation_records
    ).to_csv(
        output_dir / "held_out_evaluation.csv",
        index=False
    )

    pd.DataFrame(
        selected_sites,
        columns=[
            "station_id",
            "x_m",
            "y_m",
            "z_m"
        ]
    ).to_csv(
        output_dir / "selected_sites.csv",
        index=False
    )

    summary = {

        "timestamp": TIMESTAMP.isoformat(),

        "forecast_model": "xgboost",

        "forecast_horizon_minutes": 15,

        "reconstruction_method": "historical_mean",

        "propagation_model": PROPAGATION_MODEL,

        "allocation_policy": ALLOCATION_POLICY,

        "maximum_deployments": MAX_DEPLOYMENTS,

        "small_cell_bias_db": SMALL_CELL_BIAS_DB,

        "num_configurations":
            search.num_evaluations,

        "num_failed_configurations":
            search.num_failed_evaluations,

        "search_runtime_seconds":
            search.runtime_seconds,

        "selected_deployment":
            list(best.scenario.small_cell_ids),

        "selected_sites": selected_sites,

        "forecast_baseline":
            baseline.to_record(),

        "forecast_optimized":
            best.to_record(),

        "actual_baseline":
            actual_baseline.to_record(),

        "actual_optimized":
            actual_optimized.to_record(),

        "forecast_improvements":
            forecast_improvements,

        "actual_improvements":
            actual_improvements,

        "synthetic_data": True,

        "global_optimum_certified_within_model":
            search.num_failed_evaluations == 0

    }

    with open(
        output_dir / "summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    # =====================================
    # 10. Final validations
    # =====================================

    assert search.num_evaluations == 576

    assert best.num_deployments <= MAX_DEPLOYMENTS

    assert (
        best.unmet_demand_mbps
        <= baseline.unmet_demand_mbps + 1e-8
    )

    np.testing.assert_allclose(

        baseline.total_demand_mbps,

        best.total_demand_mbps,

        rtol=1e-9,

        atol=1e-9

    )

    np.testing.assert_allclose(

        actual_baseline.total_demand_mbps,

        actual_optimized.total_demand_mbps,

        rtol=1e-9,

        atol=1e-9

    )

    budget_unmet = (
        budget_results["unmet_demand_mbps"]
        .to_numpy()
    )

    assert np.all(
        np.diff(budget_unmet) <= 1e-8
    )

    print("\n" + "=" * 70)
    print("FINAL VALIDATION")
    print("=" * 70)

    print("[PASS] All 576 configurations evaluated")

    print("[PASS] Deployment budget respected")

    print("[PASS] Forecast demand held constant")

    print("[PASS] Historical cutoff validated")

    print("[PASS] Forecast objective improved or preserved")

    print("[PASS] Budget-performance monotonicity validated")

    print("[PASS] Held-out actual demand evaluated")

    print("[PASS] Experimental results saved")

    if search.num_failed_evaluations == 0:

        print(
            "[PASS] All configurations converged"
        )

    else:

        print(
            "[WARNING] Non-converged configurations:",
            search.num_failed_evaluations
        )

    print(
        f"\nTotal experiment runtime: "
        f"{time.perf_counter() - start:.4f} seconds"
    )


if __name__ == "__main__":

    main()