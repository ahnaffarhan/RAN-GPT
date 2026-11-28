
"""
Historical spatial traffic dataset generation
for RAN-GPT.
"""

from datetime import datetime
from pathlib import Path
import json

import numpy as np
import pandas as pd

from tqdm import tqdm

from src.config import NetworkConfig
from src.propagation.channel_cache import ChannelCache

from src.environment.traffic import (
    generate_traffic_demand
)


def generate_traffic_history(
    cache: ChannelCache,
    config: NetworkConfig,
    start_time: datetime,
    output_dir: str = "data/synthetic/traffic"
):

    output_path = Path(output_dir)

    output_path.mkdir(
        parents=True,
        exist_ok=True
    )

    interval = config.traffic.interval_minutes

    history_days = config.traffic.history_days

    if 1440 % interval != 0:

        raise ValueError(
            "Interval must divide 24 hours."
        )

    samples_per_day = 1440 // interval

    num_samples = (
        history_days * samples_per_day
    )

    timestamps = pd.date_range(
        start=start_time,
        periods=num_samples,
        freq=f"{interval}min"
    )

    zones = sorted(
        np.unique(cache.user_zones).tolist()
    )

    zone_masks = {
        zone: cache.user_zones == zone
        for zone in zones
    }

    # Store demand for every user and timestamp.

    user_demands = np.zeros(
        (num_samples, cache.num_users),
        dtype=np.float32
    )

    records = []

    # Generate persistent daily demand variation.

    rng = np.random.default_rng(
        np.random.SeedSequence([
            config.simulation.random_seed,
            401
        ])
    )

    daily_variation = np.zeros(
        history_days,
        dtype=np.float64
    )

    for day in range(history_days):

        previous = (
            daily_variation[day - 1]
            if day > 0
            else 0.0
        )

        daily_variation[day] = (
            0.75 * previous
            + rng.normal(0.0, 0.08)
        )

    daily_multipliers = np.exp(
        daily_variation
    )

    # Gradual traffic growth across the dataset.

    growth_multipliers = np.linspace(
        1.0,
        1.15,
        history_days
    )

    for i, timestamp in enumerate(
        tqdm(
            timestamps,
            desc="Generating traffic history"
        )
    ):

        day_index = i // samples_per_day

        demand_multiplier = (
            daily_multipliers[day_index]
            * growth_multipliers[day_index]
        )

        traffic = generate_traffic_demand(
            cache=cache,
            config=config,
            timestamp=timestamp.to_pydatetime(),
            demand_multiplier=demand_multiplier
        )

        user_demands[i] = traffic.demand_mbps

        # Aggregate demand geographically.

        for zone in zones:

            mask = zone_masks[zone]

            zone_demand = user_demands[i, mask]

            records.append({

                "timestamp": timestamp,

                "zone": zone,

                "num_users": int(mask.sum()),

                "active_users": int(
                    np.count_nonzero(zone_demand > 0)
                ),

                "demand_mbps": float(
                    zone_demand.sum(
                        dtype=np.float64
                    )
                ),

                "hour": timestamp.hour,

                "minute": timestamp.minute,

                "day_of_week": timestamp.dayofweek,

                "is_weekend": int(
                    timestamp.dayofweek >= 5
                ),

                "day_index": day_index

            })

    # Zone-level machine learning dataset.

    dataframe = pd.DataFrame(records)

    csv_path = (
        output_path / "zone_traffic_history.csv"
    )

    dataframe.to_csv(
        csv_path,
        index=False
    )

    # User-level digital twin dataset.

    npz_path = (
        output_path / "user_traffic_history.npz"
    )

    np.savez_compressed(

        npz_path,

        timestamps=timestamps.to_numpy(
            dtype="datetime64[ns]"
        ),

        user_ids=np.asarray(
            cache.user_ids,
            dtype=str
        ),

        user_zones=np.asarray(
            cache.user_zones,
            dtype=str
        ),

        demand_mbps=user_demands

    )

    # Dataset metadata.

    metadata = {

        "start_time": timestamps[0].isoformat(),

        "end_time": timestamps[-1].isoformat(),

        "history_days": history_days,

        "interval_minutes": interval,

        "samples_per_day": samples_per_day,

        "num_timestamps": num_samples,

        "num_users": cache.num_users,

        "zones": zones,

        "num_zone_observations": len(dataframe),

        "user_demand_shape": list(
            user_demands.shape
        ),

        "random_seed": config.simulation.random_seed,

        "synthetic_data": True,

        "growth_start_multiplier": 1.0,

        "growth_end_multiplier": 1.15,

        "daily_autoregressive_coefficient": 0.75,

        "daily_noise_std": 0.08

    }

    metadata_path = (
        output_path / "metadata.json"
    )

    with metadata_path.open("w") as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    return dataframe, metadata
