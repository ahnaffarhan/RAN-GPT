"""
Reconstruct individual user traffic demand from
predicted geographical zone demand.

Only historical observations available before
the prediction timestamp are used.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.environment.traffic import TrafficDemandResult


@dataclass(frozen=True)
class UserTrafficHistory:

    timestamps: np.ndarray
    user_ids: tuple
    user_zones: np.ndarray
    demand_mbps: np.ndarray

    @property
    def num_users(self):

        return len(self.user_ids)

    @property
    def num_timestamps(self):

        return len(self.timestamps)

    @property
    def zones(self):

        return tuple(
            sorted(np.unique(self.user_zones))
        )


def load_user_traffic_history(
    path="data/synthetic/traffic/user_traffic_history.npz"
):

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(path)

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        history = UserTrafficHistory(

            timestamps=data["timestamps"].astype(
                "datetime64[ns]"
            ),

            user_ids=tuple(
                data["user_ids"].tolist()
            ),

            user_zones=data["user_zones"],

            demand_mbps=data["demand_mbps"]

        )

    expected_shape = (
        history.num_timestamps,
        history.num_users
    )

    if history.demand_mbps.shape != expected_shape:

        raise ValueError(
            "Invalid user demand dimensions."
        )

    if history.user_zones.shape != (
        history.num_users,
    ):

        raise ValueError(
            "Invalid user zone dimensions."
        )

    if len(set(history.user_ids)) != history.num_users:

        raise ValueError(
            "Duplicate user IDs."
        )

    if history.num_timestamps == 0:

        raise ValueError(
            "Empty traffic history."
        )

    if np.isnat(history.timestamps).any():

        raise ValueError(
            "Invalid historical timestamps."
        )

    if not np.all(
        np.diff(history.timestamps)
        > np.timedelta64(0, "ns")
    ):

        raise ValueError(
            "Timestamps must be strictly increasing."
        )

    if not np.isfinite(
        history.demand_mbps
    ).all():

        raise ValueError(
            "Non-finite historical demand."
        )

    if np.any(history.demand_mbps < 0):

        raise ValueError(
            "Negative historical demand."
        )

    return history


@dataclass(frozen=True)
class ReconstructionResult:

    timestamp: datetime

    user_ids: tuple

    user_zones: np.ndarray

    predicted_zone_demand_mbps: dict

    historical_mean_demand_mbps: np.ndarray

    user_weights: np.ndarray

    reconstructed_demand_mbps: np.ndarray

    historical_sample_count: int

    historical_selection_method: str

    latest_historical_timestamp: np.datetime64

    @property
    def total_demand_mbps(self):

        return float(
            self.reconstructed_demand_mbps.sum()
        )

    @property
    def num_users(self):

        return len(self.user_ids)

    @property
    def demand_per_zone(self):

        return {

            zone: float(
                self.reconstructed_demand_mbps[
                    self.user_zones == zone
                ].sum()
            )

            for zone in self.predicted_zone_demand_mbps

        }

    def to_traffic_demand(self):

        """
        Convert reconstructed demand into the
        digital twin's existing traffic format.
        """

        return TrafficDemandResult(

            timestamp=self.timestamp,

            user_ids=self.user_ids,

            user_zones=self.user_zones.copy(),

            application_names=np.full(
                self.num_users,
                "forecasted",
                dtype="U16"
            ),

            is_active=(
                self.reconstructed_demand_mbps > 0
            ),

            demand_mbps=(
                self.reconstructed_demand_mbps.copy()
            )

        )


def select_historical_samples(
    history,
    timestamp,
    lookback_days=56,
    minimum_samples=3
):

    """
    Select comparable observations strictly
    before the target timestamp.
    """

    if lookback_days <= 0:

        raise ValueError(
            "Lookback days must be positive."
        )

    if minimum_samples <= 0:

        raise ValueError(
            "Minimum samples must be positive."
        )

    target = pd.Timestamp(timestamp)

    if target.tzinfo is not None:

        raise ValueError(
            "Use timezone-naive timestamps."
        )

    target_np = target.to_datetime64()

    earliest = (
        target_np
        - np.timedelta64(lookback_days, "D")
    )

    historical_mask = (

        (history.timestamps < target_np)

        &

        (history.timestamps >= earliest)

    )

    if not historical_mask.any():

        raise ValueError(
            "No historical observations available "
            "inside the requested lookback window."
        )

    dates = pd.DatetimeIndex(
        history.timestamps
    )

    same_time = (

        (dates.hour == target.hour)

        &

        (dates.minute == target.minute)

    )

    same_weekday = (
        dates.dayofweek == target.dayofweek
    )

    target_is_weekend = (
        target.dayofweek >= 5
    )

    same_day_category = (
        (dates.dayofweek >= 5)
        == target_is_weekend
    )

    candidates = [

        (
            "same_weekday_and_time",

            historical_mask
            & same_weekday
            & same_time
        ),

        (
            "same_day_category_and_time",

            historical_mask
            & same_day_category
            & same_time
        ),

        (
            "same_time",

            historical_mask
            & same_time
        )

    ]

    for method, mask in candidates:

        if np.count_nonzero(mask) >= minimum_samples:

            return np.flatnonzero(mask), method

    return (

        np.flatnonzero(historical_mask),

        "all_available_history"

    )


def reconstruct_user_demand(
    history,
    timestamp,
    predicted_zone_demand_mbps,
    lookback_days=56,
    minimum_samples=3
):

    """
    Distribute predicted geographical traffic
    among individual users.

    Preserves total predicted demand per zone.
    """

    expected_zones = set(history.zones)

    provided_zones = set(
        predicted_zone_demand_mbps
    )

    if expected_zones != provided_zones:

        raise ValueError(

            f"Missing zones: "
            f"{expected_zones - provided_zones}; "

            f"Unknown zones: "
            f"{provided_zones - expected_zones}"

        )

    zone_predictions = {

        zone: float(value)

        for zone, value
        in predicted_zone_demand_mbps.items()

    }

    for zone, value in zone_predictions.items():

        if not np.isfinite(value) or value < 0:

            raise ValueError(
                f"Invalid demand for zone {zone}."
            )

    indices, selection_method = (
        select_historical_samples(

            history=history,

            timestamp=timestamp,

            lookback_days=lookback_days,

            minimum_samples=minimum_samples

        )
    )

    historical_mean = np.mean(

        history.demand_mbps[indices],

        axis=0,

        dtype=np.float64

    )

    user_weights = np.zeros(

        history.num_users,

        dtype=np.float64

    )

    reconstructed_demand = np.zeros(

        history.num_users,

        dtype=np.float64

    )

    for zone, predicted_demand in (
        zone_predictions.items()
    ):

        mask = (
            history.user_zones == zone
        )

        zone_historical_demand = (
            historical_mean[mask]
        )

        total_historical_demand = float(
            zone_historical_demand.sum()
        )

        if total_historical_demand > 0:

            weights = (

                zone_historical_demand

                / total_historical_demand

            )

        else:

            # Fallback for users with no
            # historical traffic demand.

            num_zone_users = int(mask.sum())

            weights = np.full(

                num_zone_users,

                1.0 / num_zone_users

            )

        user_weights[mask] = weights

        reconstructed_demand[mask] = (

            predicted_demand * weights

        )

        # Validate demand conservation.

        np.testing.assert_allclose(

            reconstructed_demand[mask].sum(),

            predicted_demand,

            rtol=1e-9,

            atol=1e-9

        )

        np.testing.assert_allclose(

            user_weights[mask].sum(),

            1.0,

            rtol=1e-9,

            atol=1e-9

        )

    latest_historical_timestamp = (
        history.timestamps[indices].max()
    )

    if latest_historical_timestamp >= (
        pd.Timestamp(timestamp).to_datetime64()
    ):

        raise RuntimeError(
            "Future information leakage detected."
        )

    return ReconstructionResult(

        timestamp=pd.Timestamp(
            timestamp
        ).to_pydatetime(),

        user_ids=history.user_ids,

        user_zones=history.user_zones.copy(),

        predicted_zone_demand_mbps=zone_predictions,

        historical_mean_demand_mbps=historical_mean,

        user_weights=user_weights,

        reconstructed_demand_mbps=(
            reconstructed_demand
        ),

        historical_sample_count=len(indices),

        historical_selection_method=(
            selection_method
        ),

        latest_historical_timestamp=(
            latest_historical_timestamp
        )

    )