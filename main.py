
"""
RAN-GPT
Agentic AI for Proactive RAN Capacity Planning
"""

from scipy.constants import speed_of_light
from src.config import load_config


def main():

    config = load_config()

    print("=" * 65)
    print("RAN-GPT: Intelligent RAN Capacity Planning")
    print("=" * 65)

    print("\n[1] SIMULATION INFORMATION")
    print("-" * 65)

    print(f"Scenario: {config.simulation.name}")
    print(f"Random seed: {config.simulation.random_seed}")

    area_km2 = (
        config.area.width_m * config.area.height_m
    ) / 1e6

    print(f"Simulation area: {area_km2:.2f} km²")

    print("\n[2] NETWORK TOPOLOGY")
    print("-" * 65)

    print(f"Macro cells: {config.macro_cells.count}")
    print(f"Candidate small cells: {config.small_cells.candidate_count}")
    print(f"Mobile users: {config.users.count}")

    user_density = config.users.count / area_km2

    print(f"User density: {user_density:.2f} users/km²")

    print("\n[3] RADIO PARAMETERS")
    print("-" * 65)

    radio = config.radio

    wavelength_m = (
        speed_of_light / radio.carrier_frequency_hz
    )

    print(f"Carrier frequency: {radio.carrier_frequency_hz / 1e9:.2f} GHz")
    print(f"Carrier bandwidth: {radio.bandwidth_hz / 1e6:.2f} MHz")
    print(f"Subcarrier spacing: {radio.subcarrier_spacing_hz / 1e3:.2f} kHz")
    print(f"Available PRBs per cell: {radio.num_prbs}")
    print(f"PRB bandwidth: {radio.prb_bandwidth_hz / 1e3:.2f} kHz")
    print(f"Occupied bandwidth: {radio.occupied_bandwidth_hz / 1e6:.2f} MHz")
    print(f"Wavelength: {wavelength_m * 100:.4f} cm")

    print("\n[4] BASE STATION PARAMETERS")
    print("-" * 65)

    print(f"Macro transmit power: {config.macro_cells.transmit_power_dbm} dBm")
    print(f"Macro antenna height: {config.macro_cells.antenna_height_m} m")

    print(f"Small cell transmit power: {config.small_cells.transmit_power_dbm} dBm")
    print(f"Small cell antenna height: {config.small_cells.antenna_height_m} m")

    print("\n[5] TRAFFIC PARAMETERS")
    print("-" * 65)

    samples_per_day = 1440 // config.traffic.interval_minutes

    total_intervals = (
        samples_per_day * config.traffic.history_days
    )

    print(f"Traffic interval: {config.traffic.interval_minutes} minutes")
    print(f"Historical duration: {config.traffic.history_days} days")
    print(f"Intervals per day: {samples_per_day}")
    print(f"Total historical intervals: {total_intervals}")

    print("\n" + "=" * 65)
    print("[PASS] Network configuration loaded successfully.")
    print("[READY] Network topology generation.")
    print("=" * 65)


if __name__ == "__main__":
    main()
