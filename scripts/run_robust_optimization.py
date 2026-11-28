"""
Multi-scenario robust capacity planning experiment.

Select one infrastructure configuration across
multiple forecast traffic scenarios and evaluate
the decision against actual synthetic traffic.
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

from src.optimization.robust import (
    robust_exhaustive_search
)

from scripts.check_forecast_integration import (
    create_actual_traffic
)

from scripts.run_exhaustive_optimization import (
    MAX_DEPLOYMENTS,
    PROPAGATION_MODEL,
    ALLOCATION_POLICY,
    SMALL_CELL_BIAS_DB
)


TRAFFIC_SCENARIOS = {

    "night":
        datetime(2026, 11, 23, 3, 0),

    "morning":
        datetime(2026, 11, 23, 8, 0),

    "office":
        datetime(2026, 11, 23, 12, 0),

    "evening":
        datetime(2026, 11, 23, 18, 0),

    "late_evening":
        datetime(2026, 11, 23, 21, 0),

    "weekend":
        datetime(2026, 11, 21, 12, 0)

}


RISK_WEIGHTS = [
    0.0,
    0.25,
    0.5,
    0.75,
    1.0
]


def build_traffic_scenarios(
    history,
    predictions
):

    forecast_scenarios = []

    actual_scenarios = []

    records = []

    for name, timestamp in TRAFFIC_SCENARIOS.items():

        rows = predictions[
            predictions["timestamp"] == timestamp
        ]

        if len(rows) != len(history.zones):

            raise ValueError(
                f"Incomplete forecasts for {name}."
            )

        if rows["zone"].duplicated().any():

            raise ValueError(
                f"Duplicate zones for {name}."
            )

        predicted_zones = dict(
            zip(
                rows["zone"],
                rows["xgboost_mbps"]
            )
        )

        reconstruction = reconstruct_user_demand(

            history=history,

            timestamp=timestamp,

            predicted_zone_demand_mbps=predicted_zones

        )

        assert (

            reconstruction.latest_historical_timestamp

            < np.datetime64(timestamp)

        )

        forecast = (
            reconstruction.to_traffic_demand()
        )

        actual = create_actual_traffic(
            history,
            timestamp
        )

        forecast_scenarios.append(forecast)

        actual_scenarios.append(actual)

        records.append({

            "scenario": name,

            "timestamp": timestamp,

            "forecast_demand_mbps":
                forecast.total_demand_mbps,

            "actual_demand_mbps":
                actual.total_demand_mbps,

            "absolute_forecast_error_mbps":
                abs(
                    forecast.total_demand_mbps
                    - actual.total_demand_mbps
                )

        })

    return (

        tuple(forecast_scenarios),

        tuple(actual_scenarios),

        pd.DataFrame(records)

    )


def create_lookup(search_result):

    return {

        frozenset(
            evaluation.scenario.small_cell_ids
        ): evaluation

        for evaluation in search_result.evaluations

    }


def calculate_regret(
    realized,
    oracle,
    risk_weight
):

    realized_objective = realized.objective(
        risk_weight
    )

    oracle_objective = oracle.objective(
        risk_weight
    )

    regret = (
        realized_objective - oracle_objective
    )

    if abs(regret) <= 1e-8:

        regret = 0.0

    relative_regret = (

        100 * regret / oracle_objective

        if oracle_objective > 1e-8

        else (
            0.0 if regret == 0 else None
        )

    )

    return {

        "decision_regret_mbps": regret,

        "decision_regret_percent":
            relative_regret

    }


def main():

    start = time.perf_counter()

    # =====================================
    # 1. Load existing components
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

    (
        forecast_scenarios,
        actual_scenarios,
        traffic_table

    ) = build_traffic_scenarios(
        history,
        predictions
    )

    print("=" * 75)
    print("RAN-GPT ROBUST CAPACITY PLANNING")
    print("=" * 75)

    print(
        "\nTraffic scenarios:",
        len(forecast_scenarios)
    )

    print(
        traffic_table
        .round(4)
        .to_string(index=False)
    )

    search_settings = {

        "twin": twin,

        "candidate_ids":
            cache.small_station_ids,

        "max_deployments":
            MAX_DEPLOYMENTS,

        "propagation_model":
            PROPAGATION_MODEL,

        "allocation_policy":
            ALLOCATION_POLICY,

        "small_cell_bias_db":
            SMALL_CELL_BIAS_DB,

        "risk_weight": 0.5,

        "verbose": True,

        "progress_interval": 100

    }

    # =====================================
    # 2. Forecast-driven robust search
    # =====================================

    print("\nFORECAST-DRIVEN ROBUST SEARCH")

    forecast_search = robust_exhaustive_search(

        traffic_scenarios=forecast_scenarios,

        **search_settings

    )

    # Freeze all forecast-based decisions
    # before performing the oracle search.

    forecast_choices = {

        weight: forecast_search.best(
            risk_weight=weight
        )

        for weight in RISK_WEIGHTS

    }

    forecast_budget_choices = {

        (budget, weight): forecast_search.best(

            risk_weight=weight,

            budget=budget

        )

        for budget in range(MAX_DEPLOYMENTS + 1)

        for weight in RISK_WEIGHTS

    }

    # Retrieve the previous peak-only decision.

    with open(
        "results/exhaustive_optimization/summary.json"
    ) as file:

        peak_summary = json.load(file)

    peak_ids = frozenset(
        peak_summary["selected_deployment"]
    )

    forecast_lookup = create_lookup(
        forecast_search
    )

    peak_choice = forecast_lookup[peak_ids]

    # =====================================
    # 3. Actual-demand oracle search
    # =====================================

    print("\nACTUAL-DEMAND ROBUST ORACLE")

    actual_search = robust_exhaustive_search(

        traffic_scenarios=actual_scenarios,

        **search_settings

    )

    actual_lookup = create_lookup(
        actual_search
    )

    assert forecast_search.num_failed_configurations == 0

    assert actual_search.num_failed_configurations == 0

    # =====================================
    # 4. Risk sensitivity analysis
    # =====================================

    risk_records = []

    for weight in RISK_WEIGHTS:

        forecast_choice = forecast_choices[weight]

        oracle_choice = actual_search.best(
            risk_weight=weight
        )

        selected_ids = frozenset(
            forecast_choice.scenario.small_cell_ids
        )

        realized = actual_lookup[selected_ids]

        regret = calculate_regret(

            realized,

            oracle_choice,

            weight

        )

        risk_records.append({

            "risk_weight": weight,

            "forecast_deployment":
                forecast_choice.scenario_id,

            "oracle_deployment":
                oracle_choice.scenario_id,

            "forecast_objective":
                forecast_choice.objective(weight),

            "realized_objective":
                realized.objective(weight),

            "oracle_objective":
                oracle_choice.objective(weight),

            "realized_mean_unmet_mbps":
                realized.mean_unmet_demand_mbps,

            "realized_worst_unmet_mbps":
                realized.worst_unmet_demand_mbps,

            **regret

        })

    risk_table = pd.DataFrame(risk_records)

    print("\n" + "=" * 75)
    print("RISK SENSITIVITY ANALYSIS")
    print("=" * 75)

    print(
        risk_table
        .round(4)
        .to_string(index=False)
    )

    # =====================================
    # 5. Compare deployment strategies
    # =====================================

    strategies = {

        "baseline":
            forecast_search.baseline,

        "peak_only":
            peak_choice,

        "average_case":
            forecast_choices[0.0],

        "balanced_robust":
            forecast_choices[0.5],

        "worst_case":
            forecast_choices[1.0]

    }

    actual_baseline = actual_search.baseline

    strategy_records = []

    scenario_records = []

    for name, forecast_choice in strategies.items():

        selected_ids = frozenset(
            forecast_choice.scenario.small_cell_ids
        )

        realized = actual_lookup[selected_ids]

        record = realized.to_record(
            risk_weight=0.5
        )

        record["strategy"] = name

        record["mean_throughput_gain_mbps"] = (

            realized.mean_throughput_mbps

            - actual_baseline.mean_throughput_mbps

        )

        record["mean_unmet_reduction_percent"] = (

            100 * (

                actual_baseline.mean_unmet_demand_mbps

                - realized.mean_unmet_demand_mbps

            )

            / actual_baseline.mean_unmet_demand_mbps

            if actual_baseline.mean_unmet_demand_mbps > 0

            else None

        )

        record["worst_unmet_reduction_percent"] = (

            100 * (

                actual_baseline.worst_unmet_demand_mbps

                - realized.worst_unmet_demand_mbps

            )

            / actual_baseline.worst_unmet_demand_mbps

            if actual_baseline.worst_unmet_demand_mbps > 0

            else None

        )

        strategy_records.append(record)

        for scenario_name, evaluation in zip(

            TRAFFIC_SCENARIOS,

            realized.scenario_evaluations

        ):

            scenario_record = evaluation.to_record()

            scenario_record.update({

                "strategy": name,

                "traffic_scenario": scenario_name,

                "timestamp":
                    TRAFFIC_SCENARIOS[scenario_name]

            })

            scenario_records.append(
                scenario_record
            )

    strategy_table = pd.DataFrame(
        strategy_records
    )

    scenario_table = pd.DataFrame(
        scenario_records
    )

    strategy_columns = [

        "strategy",

        "scenario_id",

        "mean_throughput_mbps",

        "mean_unmet_demand_mbps",

        "worst_unmet_demand_mbps",

        "mean_user_satisfaction_percent",

        "mean_unmet_reduction_percent",

        "worst_unmet_reduction_percent"

    ]

    print("\n" + "=" * 75)
    print("REALIZED STRATEGY PERFORMANCE")
    print("=" * 75)

    print(

        strategy_table[strategy_columns]

        .round(4)

        .to_string(index=False)

    )

    # =====================================
    # 6. Per-scenario performance
    # =====================================

    print("\nTHROUGHPUT BY TRAFFIC SCENARIO")

    throughput_table = scenario_table.pivot(

        index="traffic_scenario",

        columns="strategy",

        values="throughput_mbps"

    ).reindex(
        list(TRAFFIC_SCENARIOS)
    )

    print(
        throughput_table
        .round(2)
        .to_string()
    )

    print("\nUNMET DEMAND BY TRAFFIC SCENARIO")

    unmet_table = scenario_table.pivot(

        index="traffic_scenario",

        columns="strategy",

        values="unmet_demand_mbps"

    ).reindex(
        list(TRAFFIC_SCENARIOS)
    )

    print(
        unmet_table
        .round(2)
        .to_string()
    )

    # =====================================
    # 7. Budget and risk trade-off
    # =====================================

    budget_records = []

    for budget in range(MAX_DEPLOYMENTS + 1):

        for weight in RISK_WEIGHTS:

            forecast_choice = (
                forecast_budget_choices[
                    (budget, weight)
                ]
            )

            oracle_choice = actual_search.best(

                risk_weight=weight,

                budget=budget

            )

            realized = actual_lookup[

                frozenset(
                    forecast_choice.scenario.small_cell_ids
                )

            ]

            regret = calculate_regret(

                realized,

                oracle_choice,

                weight

            )

            budget_records.append({

                "maximum_budget": budget,

                "risk_weight": weight,

                "forecast_deployment":
                    forecast_choice.scenario_id,

                "oracle_deployment":
                    oracle_choice.scenario_id,

                "forecast_objective":
                    forecast_choice.objective(weight),

                "realized_objective":
                    realized.objective(weight),

                "oracle_objective":
                    oracle_choice.objective(weight),

                **regret

            })

    budget_table = pd.DataFrame(
        budget_records
    )

    print("\nBUDGET TRADE-OFF: BALANCED ROBUST OBJECTIVE")

    print(

        budget_table[
            budget_table["risk_weight"] == 0.5
        ]

        .round(4)

        .to_string(index=False)

    )

    # =====================================
    # 8. Validate results
    # =====================================

    assert len(forecast_scenarios) == 6

    assert len(actual_scenarios) == 6

    assert forecast_search.num_configurations == 576

    assert actual_search.num_configurations == 576

    assert forecast_search.num_simulations == 3456

    assert actual_search.num_simulations == 3456

    assert len(scenario_table) == 30

    assert len(budget_table) == 20

    assert (
        risk_table["decision_regret_mbps"] >= -1e-8
    ).all()

    assert (
        budget_table["decision_regret_mbps"] >= -1e-8
    ).all()

    for weight in RISK_WEIGHTS:

        rows = budget_table[
            budget_table["risk_weight"] == weight
        ].sort_values("maximum_budget")

        assert np.all(

            np.diff(
                rows["forecast_objective"]
            ) <= 1e-8

        )

        assert np.all(

            np.diff(
                rows["oracle_objective"]
            ) <= 1e-8

        )

        assert (

            forecast_choices[weight].objective(weight)

            <= forecast_search.baseline.objective(weight)

            + 1e-8

        )

    # =====================================
    # 9. Save experimental results
    # =====================================

    output_dir = Path(
        "results/robust_optimization"
    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    traffic_table.to_csv(

        output_dir / "traffic_scenarios.csv",

        index=False

    )

    risk_table.to_csv(

        output_dir / "risk_sensitivity.csv",

        index=False

    )

    strategy_table.to_csv(

        output_dir / "strategy_comparison.csv",

        index=False

    )

    scenario_table.to_csv(

        output_dir / "scenario_performance.csv",

        index=False

    )

    budget_table.to_csv(

        output_dir / "budget_tradeoff.csv",

        index=False

    )

    forecast_search.to_dataframe(
        risk_weight=0.5
    ).to_csv(

        output_dir / "forecast_configurations.csv",

        index=False

    )

    actual_search.to_dataframe(
        risk_weight=0.5
    ).to_csv(

        output_dir / "oracle_configurations.csv",

        index=False

    )

    # Save individual scenario evaluations
    # for every infrastructure configuration.

    detailed_records = []

    for source, search in [

        ("forecast", forecast_search),

        ("actual", actual_search)

    ]:

        for configuration in search.evaluations:

            for scenario_name, evaluation in zip(

                TRAFFIC_SCENARIOS,

                configuration.scenario_evaluations

            ):

                record = evaluation.to_record()

                record.update({

                    "source": source,

                    "traffic_scenario": scenario_name,

                    "timestamp":
                        TRAFFIC_SCENARIOS[scenario_name]

                })

                detailed_records.append(record)

    assert len(detailed_records) == 6912

    pd.DataFrame(detailed_records).to_csv(

        output_dir / "all_scenario_evaluations.csv",

        index=False

    )

    summary = {

        "synthetic_data": True,

        "reconstruction_method": "historical_mean",

        "propagation_model": PROPAGATION_MODEL,

        "allocation_policy": ALLOCATION_POLICY,

        "maximum_deployments": MAX_DEPLOYMENTS,

        "traffic_scenarios": {

            name: timestamp.isoformat()

            for name, timestamp
            in TRAFFIC_SCENARIOS.items()

        },

        "risk_weights": RISK_WEIGHTS,

        "forecast_simulations":
            forecast_search.num_simulations,

        "oracle_simulations":
            actual_search.num_simulations,

        "total_simulations": (

            forecast_search.num_simulations

            + actual_search.num_simulations

        ),

        "forecast_runtime_seconds":
            forecast_search.runtime_seconds,

        "oracle_runtime_seconds":
            actual_search.runtime_seconds,

        "selected_deployments": {

            name: list(
                evaluation.scenario.small_cell_ids
            )

            for name, evaluation
            in strategies.items()

        },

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

    print("[PASS] Six traffic scenarios reconstructed")

    print("[PASS] Historical cutoff validated")

    print("[PASS] 3456 forecast simulations completed")

    print("[PASS] 3456 oracle simulations completed")

    print("[PASS] All configurations converged")

    print("[PASS] Five risk preferences evaluated")

    print("[PASS] Decision regret validated")

    print("[PASS] Budget monotonicity validated")

    print("[PASS] Scenario-level performance saved")

    print("[PASS] Experimental results saved")

    print(

        f"\nTotal experiment runtime: "

        f"{time.perf_counter() - start:.4f} seconds"

    )


if __name__ == "__main__":

    main()