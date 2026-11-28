
"""
Leakage-safe feature engineering for spatial
RAN traffic forecasting.
"""

from pathlib import Path

import numpy as np
import pandas as pd


LAGS = [1, 2, 4, 8, 16, 96, 192, 672]

ROLLING_WINDOWS = [4, 16, 96, 672]

TARGET_COLUMN = "demand_mbps"


def load_traffic_history(
    path="data/synthetic/traffic/zone_traffic_history.csv"
):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(
        path,
        parse_dates=["timestamp"]
    )

    required_columns = {
        "timestamp",
        "zone",
        "demand_mbps",
        "num_users",
        "day_index"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df.duplicated(
        ["timestamp", "zone"]
    ).any():

        raise ValueError(
            "Duplicate timestamp-zone observations."
        )

    if not np.isfinite(df["demand_mbps"]).all():
        raise ValueError("Non-finite traffic demand.")

    if (df["demand_mbps"] < 0).any():
        raise ValueError("Negative traffic demand.")

    return df.sort_values(
        ["zone", "timestamp"]
    ).reset_index(drop=True)


def build_forecasting_features(df):

    df = df.copy().sort_values(
        ["zone", "timestamp"]
    ).reset_index(drop=True)

    # Validate regular sampling within each zone.

    intervals = (
        df.groupby("zone")["timestamp"]
        .diff()
        .dropna()
    )

    if not (
        intervals == pd.Timedelta(minutes=15)
    ).all():

        raise ValueError(
            "Expected regular 15-minute sampling."
        )

    # =====================================
    # 1. Calendar features
    # =====================================

    timestamps = df["timestamp"].dt

    df["hour"] = timestamps.hour

    df["minute"] = timestamps.minute

    df["day_of_week"] = timestamps.dayofweek

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    slot = (
        df["hour"] * 4
        + df["minute"] // 15
    )

    df["time_sin"] = np.sin(
        2 * np.pi * slot / 96
    )

    df["time_cos"] = np.cos(
        2 * np.pi * slot / 96
    )

    df["weekday_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["weekday_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    # =====================================
    # 2. Historical lag features
    # =====================================

    grouped = df.groupby("zone")[
        TARGET_COLUMN
    ]

    for lag in LAGS:

        df[f"lag_{lag}"] = grouped.shift(lag)

    # =====================================
    # 3. Historical rolling statistics
    # =====================================

    for window in ROLLING_WINDOWS:

        df[f"rolling_mean_{window}"] = (
            grouped.transform(
                lambda series:
                series.shift(1)
                .rolling(window)
                .mean()
            )
        )

        df[f"rolling_std_{window}"] = (
            grouped.transform(
                lambda series:
                series.shift(1)
                .rolling(window)
                .std()
            )
        )

    # =====================================
    # 4. Geographical encoding
    # =====================================

    zones = sorted(
        df["zone"].unique()
    )

    zone_features = []

    for zone in zones:

        column = f"zone_{zone}"

        df[column] = (
            df["zone"] == zone
        ).astype(int)

        zone_features.append(column)

    # =====================================
    # 5. Explicit feature selection
    # =====================================

    feature_columns = [

        "num_users",

        "day_index",

        "hour",

        "minute",

        "day_of_week",

        "is_weekend",

        "time_sin",

        "time_cos",

        "weekday_sin",

        "weekday_cos"

    ]

    feature_columns += [
        f"lag_{lag}"
        for lag in LAGS
    ]

    for window in ROLLING_WINDOWS:

        feature_columns.extend([

            f"rolling_mean_{window}",

            f"rolling_std_{window}"

        ])

    feature_columns += zone_features

    # Remove initial rows without enough history.

    df = df.dropna(
        subset=feature_columns
    )

    df = df.sort_values(
        ["timestamp", "zone"]
    ).reset_index(drop=True)

    if TARGET_COLUMN in feature_columns:

        raise ValueError(
            "Target leakage detected."
        )

    return df, feature_columns


def chronological_split(
    df,
    train_fraction=0.70,
    validation_fraction=0.15
):

    if not (
        0 < train_fraction < 1
        and 0 < validation_fraction < 1
        and train_fraction + validation_fraction < 1
    ):

        raise ValueError(
            "Invalid split fractions."
        )

    timestamps = np.sort(
        df["timestamp"].unique()
    )

    n = len(timestamps)

    train_end = int(
        n * train_fraction
    )

    validation_end = int(
        n * (
            train_fraction
            + validation_fraction
        )
    )

    if not 0 < train_end < validation_end < n:

        raise ValueError(
            "Insufficient timestamps for splitting."
        )

    train = df[
        df["timestamp"] < timestamps[train_end]
    ].copy()

    validation = df[
        (df["timestamp"] >= timestamps[train_end])
        &
        (df["timestamp"] < timestamps[validation_end])
    ].copy()

    test = df[
        df["timestamp"] >= timestamps[validation_end]
    ].copy()

    return train, validation, test
