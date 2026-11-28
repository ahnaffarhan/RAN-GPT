"""
Train, evaluate and benchmark XGBoost traffic
forecasting models for RAN-GPT.
"""

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from src.forecasting.features import (
    load_traffic_history,
    build_forecasting_features,
    chronological_split,
    TARGET_COLUMN
)

from src.forecasting.metrics import (
    evaluate_forecast
)

from src.forecasting.xgboost_model import (
    TrafficForecaster
)


EXPERIMENTS = {
    "shallow": {
        "max_depth": 3,
        "learning_rate": 0.05
    },
    "balanced": {
        "max_depth": 5,
        "learning_rate": 0.05
    },
    "deep": {
        "max_depth": 7,
        "learning_rate": 0.05
    },
    "slow_learning": {
        "max_depth": 5,
        "learning_rate": 0.02,
        "n_estimators": 1500
    }
}


def main():

    start = time.perf_counter()

    # =====================================
    # 1. Load and prepare the dataset
    # =====================================

    raw = load_traffic_history()

    dataframe, feature_columns = (
        build_forecasting_features(raw)
    )

    train, validation, test = (
        chronological_split(dataframe)
    )

    print("=" * 75)
    print("RAN-GPT XGBOOST TRAINING")
    print("=" * 75)

    print("Training rows:", len(train))
    print("Validation rows:", len(validation))
    print("Test rows:", len(test))
    print("Features:", len(feature_columns))
    print("Hardware: CPU")

    # =====================================
    # 2. Hyperparameter selection
    # =====================================

    records = []

    best_model = None
    best_name = None
    best_mae = float("inf")

    for name, parameters in EXPERIMENTS.items():

        print(f"\nTraining: {name}")

        experiment_start = time.perf_counter()

        forecaster = TrafficForecaster(
            feature_columns=feature_columns,
            parameters=parameters,
            random_seed=42
        )

        forecaster.fit(train, validation)

        metrics = forecaster.evaluate(
            validation
        )

        runtime = (
            time.perf_counter()
            - experiment_start
        )

        record = {
            "experiment": name,
            "best_iteration":
                int(forecaster.model.best_iteration),
            "runtime_seconds": runtime,
            **metrics
        }

        records.append(record)

        print(
            f"Best iteration: "
            f"{record['best_iteration']}"
        )

        print(
            f"Validation MAE: "
            f"{metrics['mae_mbps']:.4f} Mbps"
        )

        print(
            f"Validation WAPE: "
            f"{metrics['wape_percent']:.4f}%"
        )

        print(
            f"Runtime: {runtime:.2f} seconds"
        )

        if metrics["mae_mbps"] < best_mae:

            best_mae = metrics["mae_mbps"]
            best_model = forecaster
            best_name = name

    experiment_results = pd.DataFrame(
        records
    ).sort_values("mae_mbps")

    print("\nHYPERPARAMETER COMPARISON")

    print(
        experiment_results.round(4)
        .to_string(index=False)
    )

    print("\nSelected model:", best_name)

    # =====================================
    # 3. Compare against persistence
    # =====================================

    validation_predictions = best_model.predict(
        validation
    )

    test_predictions = best_model.predict(
        test
    )

    validation_metrics = evaluate_forecast(
        validation[TARGET_COLUMN],
        validation_predictions
    )

    test_metrics = evaluate_forecast(
        test[TARGET_COLUMN],
        test_predictions
    )

    persistence_validation = evaluate_forecast(
        validation[TARGET_COLUMN],
        validation["lag_1"]
    )

    persistence_test = evaluate_forecast(
        test[TARGET_COLUMN],
        test["lag_1"]
    )

    comparison = pd.DataFrame([
        {
            "split": "validation",
            "model": "persistence",
            **persistence_validation
        },
        {
            "split": "validation",
            "model": "xgboost",
            **validation_metrics
        },
        {
            "split": "test",
            "model": "persistence",
            **persistence_test
        },
        {
            "split": "test",
            "model": "xgboost",
            **test_metrics
        }
    ])

    print("\nFORECASTING PERFORMANCE")

    print(
        comparison.round(4)
        .to_string(index=False)
    )

    mae_improvement = 100 * (
        persistence_test["mae_mbps"]
        - test_metrics["mae_mbps"]
    ) / persistence_test["mae_mbps"]

    rmse_improvement = 100 * (
        persistence_test["rmse_mbps"]
        - test_metrics["rmse_mbps"]
    ) / persistence_test["rmse_mbps"]

    print(
        f"\nTest MAE improvement: "
        f"{mae_improvement:.2f}%"
    )

    print(
        f"Test RMSE improvement: "
        f"{rmse_improvement:.2f}%"
    )

    # =====================================
    # 4. Store individual predictions
    # =====================================

    predictions = test[
        ["timestamp", "zone", TARGET_COLUMN]
    ].copy()

    predictions = predictions.rename(
        columns={
            TARGET_COLUMN: "actual_mbps"
        }
    )

    predictions["xgboost_mbps"] = (
        test_predictions
    )

    predictions["persistence_mbps"] = (
        test["lag_1"].to_numpy()
    )

    predictions["absolute_error_mbps"] = (
        predictions["xgboost_mbps"]
        - predictions["actual_mbps"]
    ).abs()

    # =====================================
    # 5. Geographical evaluation
    # =====================================

    zone_records = []

    for zone, group in predictions.groupby(
        "zone"
    ):

        for model in [
            "persistence",
            "xgboost"
        ]:

            metrics = evaluate_forecast(
                group["actual_mbps"],
                group[f"{model}_mbps"]
            )

            zone_records.append({
                "zone": zone,
                "model": model,
                **metrics
            })

    zone_results = pd.DataFrame(
        zone_records
    )

    print("\nTEST PERFORMANCE BY ZONE")

    print(
        zone_results.round(4)
        .to_string(index=False)
    )

    # =====================================
    # 6. Network-wide evaluation
    # =====================================

    network_predictions = predictions.groupby(
        "timestamp"
    )[
        [
            "actual_mbps",
            "xgboost_mbps",
            "persistence_mbps"
        ]
    ].sum().reset_index()

    network_results = pd.DataFrame([
        {
            "model": model,
            **evaluate_forecast(
                network_predictions["actual_mbps"],
                network_predictions[f"{model}_mbps"]
            )
        }
        for model in [
            "persistence",
            "xgboost"
        ]
    ])

    print("\nNETWORK-WIDE TEST PERFORMANCE")

    print(
        network_results.round(4)
        .to_string(index=False)
    )

    # =====================================
    # 7. Feature importance
    # =====================================

    importance = best_model.feature_importance()

    print("\nTOP 15 FEATURES")

    print(
        importance.head(15)
        .round(6)
        .to_string(index=False)
    )

    # =====================================
    # 8. Validate predictions
    # =====================================

    assert test_predictions.shape == (
        len(test),
    )

    assert np.isfinite(
        test_predictions
    ).all()

    assert np.all(
        test_predictions >= 0
    )

    assert len(predictions) == len(test)

    assert not predictions.duplicated(
        ["timestamp", "zone"]
    ).any()

    assert (
        len(network_predictions)
        == test["timestamp"].nunique()
    )

    # =====================================
    # 9. Save model and results
    # =====================================

    model_dir = Path(
        "models/traffic_xgboost"
    )

    results_dir = Path(
        "results/forecasting"
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_model.save(model_dir)

    experiment_results.to_csv(
        results_dir / "hyperparameters.csv",
        index=False
    )

    comparison.to_csv(
        results_dir / "model_comparison.csv",
        index=False
    )

    zone_results.to_csv(
        results_dir / "zone_metrics.csv",
        index=False
    )

    network_results.to_csv(
        results_dir / "network_metrics.csv",
        index=False
    )

    predictions.to_csv(
        results_dir / "test_predictions.csv",
        index=False
    )

    network_predictions.to_csv(
        results_dir / "network_predictions.csv",
        index=False
    )

    importance.to_csv(
        results_dir / "feature_importance.csv",
        index=False
    )

    summary = {
        "selected_experiment": best_name,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "persistence_test_metrics":
            persistence_test,
        "mae_improvement_percent":
            mae_improvement,
        "rmse_improvement_percent":
            rmse_improvement,
        "training_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "train_end":
            str(train["timestamp"].max()),
        "validation_end":
            str(validation["timestamp"].max()),
        "test_end":
            str(test["timestamp"].max()),
        "evaluation_protocol":
            "rolling_one_step_ahead",
        "forecast_horizon_minutes": 15,
        "synthetic_data": True
    }

    with (
        results_dir / "summary.json"
    ).open("w") as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # =====================================
    # 10. Validate model serialization
    # =====================================

    loaded_model = TrafficForecaster.load(
        model_dir
    )

    reloaded_predictions = loaded_model.predict(
        test
    )

    np.testing.assert_allclose(
        test_predictions,
        reloaded_predictions,
        rtol=1e-6,
        atol=1e-6
    )

    print(
        f"\nTotal runtime: "
        f"{time.perf_counter() - start:.2f} seconds"
    )

    print("\n[PASS] XGBoost training completed")
    print("[PASS] Validation-based model selection completed")
    print("[PASS] Prediction dimensions validated")
    print("[PASS] Non-negative predictions validated")
    print("[PASS] Geographical predictions validated")
    print("[PASS] Network-wide evaluation completed")
    print("[PASS] Model serialization validated")
    print("[PASS] Forecasting results saved")


if __name__ == "__main__":
    main()