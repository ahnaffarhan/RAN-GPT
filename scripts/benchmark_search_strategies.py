"""
Benchmark exhaustive and greedy capacity optimization.

Measures:
- Search optimality gap
- Computational savings
- Realized network performance
- Decision regret against an actual-demand oracle
"""

from pathlib import Path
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
    exhaustive_search,
    evaluate_deployment
)

from src.optimization.greedy import (
    greedy_search
)

from scripts.check_forecast_integration import (
    create_actual_traffic
)

from scripts.run_exhaustive_optimization import (
    TIMESTAMP,
    MAX_DEPLOYMENTS,
    PROPAGATION_MODEL,
    ALLOCATION_POLICY,
    SMALL_CELL_BIAS_DB,
    calculate_improvements,
    print_evaluation
)


def calculate_relative_gap(value, reference):

    """
    Relative objective gap in percent.

    Returns None when the reference is zero
    and the relative gap is undefined.
    """

    difference = value - reference

    if abs(difference) <= 1e-8:

        difference = 0.0

    if reference <= 1e-8:

        if difference == 0:

            return 0.0

        return None

    return 100 * difference / reference


def calculate_decision_regret(
    selected_evaluation,
    oracle_evaluation
):

    absolute_regret = (

        selected_evaluation.unmet_demand_mbps

        - oracle_evaluation.unmet_demand_mbps

    )

    if abs(absolute_regret) <= 1e-8:

        absolute_regret = 0.0

    return {

        "decision_regret_mbps":
            absolute_regret,

        "decision_regret_percent":
            calculate_relative_gap(

                selected_evaluation.unmet_demand_mbps,

                oracle_evaluation.unmet_demand_mbps

            )

    }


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

        < np.datetime64(TIMESTAMP)

    )

    search_settings = {

        "twin": twin,

        "candidate_ids": cache.small_station_ids,

        "max_deployments": MAX_DEPLOYMENTS,

        "propagation_model": PROPAGATION_MODEL,

        "allocation_policy": ALLOCATION_POLICY,

        "small_cell_bias_db": SMALL_CELL_BIAS_DB

    }

    print("=" * 75)
    print("RAN-GPT SEARCH STRATEGY BENCHMARK")
    print("=" * 75)

    print("Timestamp:", TIMESTAMP)

    print("Candidate sites:", len(cache.small_station_ids))

    print("Maximum deployments:", MAX_DEPLOYMENTS)

    print(
        f"Forecast demand: "
        f"{forecast_traffic.total_demand_mbps:.2f} Mbps"
    )

    # =====================================
    # 2. Forecast-driven exhaustive search
    # =====================================

    print("\nEXPERIMENT A: FORECAST EXHAUSTIVE")

    forecast_exhaustive = exhaustive_search(

        traffic=forecast_traffic,

        verbose=True,

        progress_interval=100,

        **search_settings

    )

    # =====================================
    # 3. Forecast-driven greedy search
    # =====================================

    print("\nEXPERIMENT B: FORECAST GREEDY")

    forecast_greedy = greedy_search(

        traffic=forecast_traffic,

        verbose=True,

        **search_settings

    )

    # =====================================
    # 4. Compare search strategies
    # =====================================

    exhaustive_best = forecast_exhaustive.best

    greedy_best = forecast_greedy.best

    absolute_gap = (

        greedy_best.unmet_demand_mbps

        - exhaustive_best.unmet_demand_mbps

    )

    if abs(absolute_gap) <= 1e-8:

        absolute_gap = 0.0

    relative_gap = calculate_relative_gap(

        greedy_best.unmet_demand_mbps,

        exhaustive_best.unmet_demand_mbps

    )

    evaluation_reduction = 100 * (

        1 - forecast_greedy.num_evaluations

        / forecast_exhaustive.num_evaluations

    )

    speedup = (

        forecast_exhaustive.runtime_seconds

        / forecast_greedy.runtime_seconds

    )

    same_deployment = (

        set(exhaustive_best.scenario.small_cell_ids)

        == set(greedy_best.scenario.small_cell_ids)

    )

    print("\n" + "=" * 75)
    print("FORECAST SEARCH COMPARISON")
    print("=" * 75)

    print(
        "Exhaustive deployment:",
        exhaustive_best.scenario_id
    )

    print(
        "Greedy deployment:",
        greedy_best.scenario_id
    )

    print("Same deployment:", same_deployment)

    print(
        "Exhaustive evaluations:",
        forecast_exhaustive.num_evaluations
    )

    print(
        "Greedy evaluations:",
        forecast_greedy.num_evaluations
    )

    print(
        f"Evaluation reduction: "
        f"{evaluation_reduction:.4f}%"
    )

    print(
        f"Runtime speedup: "
        f"{speedup:.4f}x"
    )

    print(
        f"Absolute optimality gap: "
        f"{absolute_gap:.8f} Mbps"
    )

    print(
        "Relative optimality gap:",
        relative_gap
    )

    # =====================================
    # 5. Reveal actual held-out traffic
    # =====================================

    actual_traffic = create_actual_traffic(

        history,

        TIMESTAMP

    )

    print("\nEXPERIMENT C: ACTUAL-DEMAND ORACLE")

    print(
        f"Actual demand: "
        f"{actual_traffic.total_demand_mbps:.2f} Mbps"
    )

    actual_oracle = exhaustive_search(

        traffic=actual_traffic,

        verbose=True,

        progress_interval=100,

        **search_settings

    )

    oracle_best = actual_oracle.best

    actual_baseline = actual_oracle.baseline

    # =====================================
    # 6. Evaluate forecast-selected sites
    #    under actual user demand
    # =====================================

    evaluation_settings = {

        "twin": twin,

        "traffic": actual_traffic,

        "propagation_model": PROPAGATION_MODEL,

        "allocation_policy": ALLOCATION_POLICY,

        "small_cell_bias_db": SMALL_CELL_BIAS_DB

    }

    actual_exhaustive = evaluate_deployment(

        scenario=exhaustive_best.scenario,

        **evaluation_settings

    )

    actual_greedy = evaluate_deployment(

        scenario=greedy_best.scenario,

        **evaluation_settings

    )

    for evaluation in [

        actual_baseline,

        actual_exhaustive,

        actual_greedy,

        oracle_best

    ]:

        if not evaluation.converged:

            raise RuntimeError(
                "Actual-demand evaluation failed."
            )

    print_evaluation(

        "ACTUAL TRAFFIC: BASELINE",

        actual_baseline

    )

    print_evaluation(

        "ACTUAL TRAFFIC: FORECAST EXHAUSTIVE",

        actual_exhaustive

    )

    print_evaluation(

        "ACTUAL TRAFFIC: FORECAST GREEDY",

        actual_greedy

    )

    print_evaluation(

        "ACTUAL TRAFFIC: ORACLE OPTIMUM",

        oracle_best

    )

    # =====================================
    # 7. Calculate decision regret
    # =====================================

    exhaustive_regret = calculate_decision_regret(

        actual_exhaustive,

        oracle_best

    )

    greedy_regret = calculate_decision_regret(

        actual_greedy,

        oracle_best

    )

    print("\n" + "=" * 75)
    print("DECISION REGRET")
    print("=" * 75)

    print(
        "Forecast exhaustive:",
        exhaustive_regret
    )

    print(
        "Forecast greedy:",
        greedy_regret
    )

    # =====================================
    # 8. Build search comparison table
    # =====================================

    search_records = []

    for name, result in [

        ("forecast_exhaustive", forecast_exhaustive),

        ("forecast_greedy", forecast_greedy),

        ("actual_oracle", actual_oracle)

    ]:

        record = result.best.to_record()

        record.update({

            "method": name,

            "search_evaluations":
                result.num_evaluations,

            "search_runtime_seconds":
                result.runtime_seconds,

            "failed_evaluations":
                result.num_failed_evaluations

        })

        search_records.append(record)

    search_comparison = pd.DataFrame(
        search_records
    )

    search_columns = [

        "method",

        "scenario_id",

        "throughput_mbps",

        "unmet_demand_mbps",

        "search_evaluations",

        "search_runtime_seconds"

    ]

    print("\nSEARCH STRATEGY RESULTS")

    print(

        search_comparison[search_columns]

        .round(4)

        .to_string(index=False)

    )

    # =====================================
    # 9. Build realized performance table
    # =====================================

    actual_records = []

    for name, evaluation in [

        ("baseline", actual_baseline),

        ("forecast_exhaustive", actual_exhaustive),

        ("forecast_greedy", actual_greedy),

        ("actual_oracle", oracle_best)

    ]:

        record = evaluation.to_record()

        record["method"] = name

        record.update(

            calculate_improvements(

                actual_baseline,

                evaluation

            )

        )

        record.update(

            calculate_decision_regret(

                evaluation,

                oracle_best

            )

        )

        actual_records.append(record)

    actual_comparison = pd.DataFrame(
        actual_records
    )

    actual_columns = [

        "method",

        "scenario_id",

        "throughput_mbps",

        "unmet_demand_mbps",

        "user_satisfaction_percent",

        "decision_regret_mbps",

        "decision_regret_percent"

    ]

    print("\nREALIZED NETWORK PERFORMANCE")

    print(

        actual_comparison[actual_columns]

        .round(4)

        .to_string(index=False)

    )

    # =====================================
    # 10. Compare decisions by budget
    # =====================================

    budget_records = []

    for budget in range(MAX_DEPLOYMENTS + 1):

        forecast_choice = (
            forecast_exhaustive.best_for_budget(
                budget
            )
        )

        oracle_choice = (
            actual_oracle.best_for_budget(
                budget
            )
        )

        realized = evaluate_deployment(

            scenario=forecast_choice.scenario,

            **evaluation_settings

        )

        if not realized.converged:

            raise RuntimeError(
                "Budget evaluation failed."
            )

        regret = calculate_decision_regret(

            realized,

            oracle_choice

        )

        budget_records.append({

            "maximum_budget": budget,

            "forecast_selected_deployment":
                forecast_choice.scenario_id,

            "oracle_selected_deployment":
                oracle_choice.scenario_id,

            "realized_throughput_mbps":
                realized.throughput_mbps,

            "oracle_throughput_mbps":
                oracle_choice.throughput_mbps,

            **regret

        })

    budget_comparison = pd.DataFrame(
        budget_records
    )

    print("\nDECISION REGRET BY BUDGET")

    print(

        budget_comparison

        .round(4)

        .to_string(index=False)

    )

    # =====================================
    # 11. Validate experimental results
    # =====================================

    assert forecast_exhaustive.num_evaluations == 576

    assert actual_oracle.num_evaluations == 576

    assert forecast_greedy.num_evaluations <= 43

    assert forecast_greedy.num_failed_evaluations == 0

    assert forecast_exhaustive.num_failed_evaluations == 0

    assert actual_oracle.num_failed_evaluations == 0

    assert absolute_gap >= -1e-8

    assert exhaustive_regret[
        "decision_regret_mbps"
    ] >= -1e-8

    assert greedy_regret[
        "decision_regret_mbps"
    ] >= -1e-8

    assert (

        budget_comparison["decision_regret_mbps"]

        >= -1e-8

    ).all()

    np.testing.assert_allclose(

        forecast_exhaustive.baseline.unmet_demand_mbps,

        forecast_greedy.baseline.unmet_demand_mbps,

        rtol=1e-9,

        atol=1e-9

    )

    # =====================================
    # 12. Save results
    # =====================================

    output_dir = Path(
        "results/search_benchmark"
    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    search_comparison.to_csv(

        output_dir / "search_comparison.csv",

        index=False

    )

    actual_comparison.to_csv(

        output_dir / "realized_performance.csv",

        index=False

    )

    budget_comparison.to_csv(

        output_dir / "budget_regret.csv",

        index=False

    )

    forecast_greedy.iteration_dataframe().to_csv(

        output_dir / "greedy_iterations.csv",

        index=False

    )

    forecast_greedy.to_dataframe().to_csv(

        output_dir / "greedy_evaluations.csv",

        index=False

    )

    actual_oracle.to_dataframe().to_csv(

        output_dir / "oracle_configurations.csv",

        index=False

    )

    summary = {

        "timestamp": TIMESTAMP.isoformat(),

        "forecast_horizon_minutes": 15,

        "maximum_deployments": MAX_DEPLOYMENTS,

        "synthetic_data": True,

        "forecast_exhaustive_deployment":
            list(
                exhaustive_best.scenario.small_cell_ids
            ),

        "forecast_greedy_deployment":
            list(
                greedy_best.scenario.small_cell_ids
            ),

        "oracle_deployment":
            list(
                oracle_best.scenario.small_cell_ids
            ),

        "same_forecast_deployment":
            same_deployment,

        "absolute_optimality_gap_mbps":
            absolute_gap,

        "relative_optimality_gap_percent":
            relative_gap,

        "evaluation_reduction_percent":
            evaluation_reduction,

        "runtime_speedup":
            speedup,

        "exhaustive_evaluations":
            forecast_exhaustive.num_evaluations,

        "greedy_evaluations":
            forecast_greedy.num_evaluations,

        "oracle_evaluations":
            actual_oracle.num_evaluations,

        "exhaustive_decision_regret":
            exhaustive_regret,

        "greedy_decision_regret":
            greedy_regret,

        "forecast_exhaustive":
            exhaustive_best.to_record(),

        "forecast_greedy":
            greedy_best.to_record(),

        "actual_oracle":
            oracle_best.to_record(),

        "realized_exhaustive":
            actual_exhaustive.to_record(),

        "realized_greedy":
            actual_greedy.to_record(),

        "total_runtime_seconds":
            time.perf_counter() - start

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

    print("\n" + "=" * 75)
    print("FINAL VALIDATION")
    print("=" * 75)

    print("[PASS] Forecast demand reconstruction validated")

    print("[PASS] Exhaustive search completed")

    print("[PASS] Greedy search completed")

    print("[PASS] Actual-demand oracle completed")

    print("[PASS] All search evaluations converged")

    print("[PASS] Search optimality gap validated")

    print("[PASS] Decision regret validated")

    print("[PASS] Budget-level regret evaluated")

    print("[PASS] Experimental results saved")

    print(

        f"\nTotal benchmark runtime: "

        f"{time.perf_counter() - start:.4f} seconds"

    )


if __name__ == "__main__":

    main()