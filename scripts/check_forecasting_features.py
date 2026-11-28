
from pathlib import Path

import json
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


BASELINES = {

    "persistence": "lag_1",

    "daily_seasonal_naive": "lag_96",

    "weekly_seasonal_naive": "lag_672",

    "rolling_hour_mean": "rolling_mean_4"

}


def print_split(name, df):

    print(f"\n{name}")

    print("Rows:", len(df))

    print(
        "Timestamps:",
        df["timestamp"].nunique()
    )

    print(
        "Start:",
        df["timestamp"].min()
    )

    print(
        "End:",
        df["timestamp"].max()
    )


def evaluate_baselines(df):

    records = []

    for name, column in BASELINES.items():

        metrics = evaluate_forecast(

            df[TARGET_COLUMN],

            df[column]

        )

        records.append({

            "model": name,

            **metrics

        })

    return pd.DataFrame(
        records
    ).sort_values("mae_mbps")


def main():

    raw = load_traffic_history()

    df, feature_columns = (
        build_forecasting_features(raw)
    )

    train, validation, test = (
        chronological_split(df)
    )

    print("=" * 75)

    print("FORECASTING FEATURE DATASET")

    print("=" * 75)

    print("Original rows:", len(raw))

    print("Feature rows:", len(df))

    print(
        "Removed warm-up rows:",
        len(raw) - len(df)
    )

    print(
        "Number of features:",
        len(feature_columns)
    )

    print("\nFEATURES")

    for i, column in enumerate(
        feature_columns,
        start=1
    ):

        print(f"{i:02d}. {column}")

    print_split("TRAINING SET", train)

    print_split(
        "VALIDATION SET",
        validation
    )

    print_split("TEST SET", test)

    # =====================================
    # Validate chronological separation
    # =====================================

    assert (
        train["timestamp"].max()
        < validation["timestamp"].min()
    )

    assert (
        validation["timestamp"].max()
        < test["timestamp"].min()
    )

    assert (
        len(train)
        + len(validation)
        + len(test)
        == len(df)
    )

    assert TARGET_COLUMN not in feature_columns

    assert "active_users" not in feature_columns

    assert not df[
        feature_columns
    ].isna().any().any()

    assert np.isfinite(
        df[feature_columns].to_numpy()
    ).all()

    # =====================================
    # Validate historical feature alignment
    # =====================================

    raw_lookup = raw.set_index(
        ["zone", "timestamp"]
    )[TARGET_COLUMN]

    sample = df.sample(
        n=100,
        random_state=42
    )

    for _, row in sample.iterrows():

        for lag in [1, 4, 96, 672]:

            previous_time = (

                row["timestamp"]

                - pd.Timedelta(
                    minutes=15 * lag
                )

            )

            expected = raw_lookup.loc[
                (
                    row["zone"],
                    previous_time
                )
            ]

            np.testing.assert_allclose(

                row[f"lag_{lag}"],

                expected

            )

        # Rolling hour must exclude target.

        previous_values = [

            raw_lookup.loc[
                (
                    row["zone"],

                    row["timestamp"]
                    - pd.Timedelta(minutes=15 * k)
                )
            ]

            for k in range(1, 5)

        ]

        np.testing.assert_allclose(

            row["rolling_mean_4"],

            np.mean(previous_values)

        )

    # =====================================
    # Evaluate forecasting baselines
    # =====================================

    validation_results = evaluate_baselines(
        validation
    )

    test_results = evaluate_baselines(
        test
    )

    print("\nVALIDATION BASELINE RESULTS")

    print(
        validation_results.round(4)
        .to_string(index=False)
    )

    print("\nTEST BASELINE RESULTS")

    print(
        test_results.round(4)
        .to_string(index=False)
    )

    # Select baseline using validation only.

    best_baseline = (
        validation_results.iloc[0]["model"]
    )

    best_column = BASELINES[
        best_baseline
    ]

    print(
        "\nBest validation baseline:",
        best_baseline
    )

    print("\nTEST RESULTS BY ZONE")

    zone_records = []

    for zone, group in test.groupby("zone"):

        metrics = evaluate_forecast(

            group[TARGET_COLUMN],

            group[best_column]

        )

        zone_records.append({

            "zone": zone,

            **metrics

        })

    zone_results = pd.DataFrame(
        zone_records
    )

    print(
        zone_results.round(4)
        .to_string(index=False)
    )

    # =====================================
    # Save processed forecasting dataset
    # =====================================

    output_dir = Path(
        "data/processed/forecasting"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output_dir / "features.csv",
        index=False
    )

    metadata = {

        "target_column": TARGET_COLUMN,

        "feature_columns": feature_columns,

        "forecast_horizon_minutes": 15,

        "evaluation_protocol":
            "rolling_one_step_ahead",

        "train_end":
            train["timestamp"].max().isoformat(),

        "validation_end":
            validation["timestamp"].max().isoformat(),

        "test_end":
            test["timestamp"].max().isoformat(),

        "best_validation_baseline":
            best_baseline

    }

    with (
        output_dir / "metadata.json"
    ).open("w") as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    validation_results.to_csv(

        output_dir / "baseline_validation.csv",

        index=False

    )

    test_results.to_csv(

        output_dir / "baseline_test.csv",

        index=False

    )

    zone_results.to_csv(

        output_dir / "baseline_zone_results.csv",

        index=False

    )

    print("\n[PASS] Feature construction validated")

    print("[PASS] Chronological splitting validated")

    print("[PASS] Target exclusion validated")

    print("[PASS] Historical lag alignment validated")

    print("[PASS] Rolling feature alignment validated")

    print("[PASS] Forecasting baselines evaluated")

    print("[PASS] Forecasting dataset saved")


if __name__ == "__main__":

    main()
