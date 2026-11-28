"""
Activity-aware user traffic reconstruction.

Estimates user activity probabilities and conditional
traffic demand from strictly historical observations.
"""

import numpy as np
import pandas as pd

from src.forecasting.demand_reconstruction import (
    ReconstructionResult,
    select_historical_samples
)


def reconstruct_activity_aware_demand(
    history,
    timestamp,
    predicted_zone_demand_mbps,
    lookback_days=56,
    minimum_samples=3,
    random_seed=42
):

    expected_zones = set(history.zones)
    provided_zones = set(
        predicted_zone_demand_mbps
    )

    if expected_zones != provided_zones:
        raise ValueError(
            "Predicted zones do not match history."
        )

    zone_predictions = {
        str(zone): float(value)
        for zone, value
        in predicted_zone_demand_mbps.items()
    }

    for zone, value in zone_predictions.items():

        if not np.isfinite(value) or value < 0:
            raise ValueError(
                f"Invalid demand for zone {zone}."
            )

    # =====================================
    # 1. Select historical observations
    # =====================================

    indices, selection_method = (
        select_historical_samples(
            history=history,
            timestamp=timestamp,
            lookback_days=lookback_days,
            minimum_samples=minimum_samples
        )
    )

    historical_demand = (
        history.demand_mbps[indices]
        .astype(np.float64)
    )

    historical_activity = (
        historical_demand > 0
    )

    # =====================================
    # 2. Estimate activity probabilities
    # =====================================

    activity_probability = (
        historical_activity.mean(axis=0)
    )

    activity_count = (
        historical_activity.sum(axis=0)
    )

    historical_mean = (
        historical_demand.mean(axis=0)
    )

    # =====================================
    # 3. Estimate demand when active
    # =====================================

    conditional_mean = np.zeros(
        history.num_users,
        dtype=np.float64
    )

    np.divide(
        historical_demand.sum(axis=0),
        activity_count,
        out=conditional_mean,
        where=activity_count > 0
    )

    # =====================================
    # 4. Reproducible random generator
    # =====================================

    target = pd.Timestamp(timestamp)

    seed = np.random.SeedSequence([
        random_seed,
        501,
        target.toordinal(),
        target.hour,
        target.minute
    ])

    rng = np.random.default_rng(seed)

    user_weights = np.zeros(
        history.num_users,
        dtype=np.float64
    )

    reconstructed_demand = np.zeros(
        history.num_users,
        dtype=np.float64
    )

    # =====================================
    # 5. Reconstruct each zone
    # =====================================

    for zone in sorted(zone_predictions):

        predicted_demand = (
            zone_predictions[zone]
        )

        zone_indices = np.flatnonzero(
            history.user_zones == zone
        )

        if len(zone_indices) == 0:
            raise ValueError(
                f"No users in zone {zone}."
            )

        zone_probabilities = (
            activity_probability[zone_indices]
        )

        if predicted_demand == 0:
            continue

        # Estimate simultaneous active users.

        expected_active_users = int(
            np.rint(
                zone_probabilities.sum()
            )
        )

        expected_active_users = int(
            np.clip(
                expected_active_users,
                1,
                len(zone_indices)
            )
        )

        # Only users with observed activity
        # are eligible when history permits.

        eligible_mask = (
            zone_probabilities > 0
        )

        eligible_indices = (
            zone_indices[eligible_mask]
        )

        if len(eligible_indices) == 0:

            # Fallback when no historical
            # activity exists in this zone.

            selected_users = rng.choice(
                zone_indices,
                size=expected_active_users,
                replace=False
            )

        else:

            probabilities = (
                activity_probability[
                    eligible_indices
                ]
            )

            probabilities = (
                probabilities
                / probabilities.sum()
            )

            expected_active_users = min(
                expected_active_users,
                len(eligible_indices)
            )

            selected_users = rng.choice(
                eligible_indices,
                size=expected_active_users,
                replace=False,
                p=probabilities
            )

        # =================================
        # 6. Allocate predicted demand
        # =================================

        selected_demand = (
            conditional_mean[selected_users]
        )

        if selected_demand.sum() > 0:

            weights = (
                selected_demand
                / selected_demand.sum()
            )

        else:

            weights = np.full(
                len(selected_users),
                1.0 / len(selected_users)
            )

        user_weights[selected_users] = (
            weights
        )

        reconstructed_demand[
            selected_users
        ] = predicted_demand * weights

        # =================================
        # 7. Validate zone conservation
        # =================================

        np.testing.assert_allclose(
            reconstructed_demand[
                zone_indices
            ].sum(),
            predicted_demand,
            rtol=1e-9,
            atol=1e-9
        )

        np.testing.assert_allclose(
            user_weights[
                zone_indices
            ].sum(),
            1.0,
            rtol=1e-9,
            atol=1e-9
        )

    # =====================================
    # 8. Validate historical cutoff
    # =====================================

    latest_historical_timestamp = (
        history.timestamps[indices].max()
    )

    if latest_historical_timestamp >= (
        target.to_datetime64()
    ):

        raise RuntimeError(
            "Future information leakage detected."
        )

    if not np.isfinite(
        reconstructed_demand
    ).all():

        raise ValueError(
            "Non-finite reconstructed demand."
        )

    if np.any(reconstructed_demand < 0):

        raise ValueError(
            "Negative reconstructed demand."
        )

    # =====================================
    # 9. Return compatible result
    # =====================================

    return ReconstructionResult(

        timestamp=target.to_pydatetime(),

        user_ids=history.user_ids,

        user_zones=history.user_zones.copy(),

        predicted_zone_demand_mbps=(
            zone_predictions
        ),

        historical_mean_demand_mbps=(
            historical_mean
        ),

        user_weights=user_weights,

        reconstructed_demand_mbps=(
            reconstructed_demand
        ),

        historical_sample_count=len(indices),

        historical_selection_method=(
            "activity_aware_" + selection_method
        ),

        latest_historical_timestamp=(
            latest_historical_timestamp
        )

    )