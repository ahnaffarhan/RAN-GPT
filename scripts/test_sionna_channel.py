
"""
RAN-GPT: First Sionna PHY Channel Experiment.

Generate a multi-cell Urban Macro channel
using Sionna 2.2.0.
"""

import torch

from sionna.phy import config

from sionna.phy.channel.tr38901 import (
    UMa,
    AntennaArray
)

from sionna.phy.channel import (
    cir_to_ofdm_channel,
    subcarrier_frequencies
)


# ==========================================
# 1. Simulation parameters
# ==========================================

DEVICE = "cpu"

CARRIER_FREQUENCY = 3.5e9

SUBCARRIER_SPACING = 30e3

NUM_SUBCARRIERS = 1272

NUM_TIME_SAMPLES = 1

config.seed = 42

print("=" * 60)
print("RAN-GPT: FIRST SIONNA CHANNEL")
print("=" * 60)


# ==========================================
# 2. Antenna configurations
# ==========================================

ut_array = AntennaArray(
    num_rows=1,
    num_cols=1,
    polarization="single",
    polarization_type="V",
    antenna_pattern="omni",
    carrier_frequency=CARRIER_FREQUENCY,
    device=DEVICE
)

bs_array = AntennaArray(
    num_rows=1,
    num_cols=1,
    polarization="single",
    polarization_type="V",
    antenna_pattern="omni",
    carrier_frequency=CARRIER_FREQUENCY,
    device=DEVICE
)

print("\n[1] Antenna Configuration")

print("User antennas:", ut_array.num_ant)
print("BS antennas:", bs_array.num_ant)


# ==========================================
# 3. Create the Urban Macro channel
# ==========================================

channel = UMa(
    carrier_frequency=CARRIER_FREQUENCY,
    o2i_model="low",
    ut_array=ut_array,
    bs_array=bs_array,
    direction="downlink",
    enable_pathloss=True,
    enable_shadow_fading=True,
    always_generate_lsp=False,
    spec_version="19.2",
    device=DEVICE
)

print("\n[2] Channel Model")

print("Model:", type(channel).__name__)
print("Device:", DEVICE)


# ==========================================
# 4. Define the network topology
# ==========================================

ut_loc = torch.tensor(
    [
        [
            [150.0, 250.0, 1.5],
            [250.0, 350.0, 1.5],
            [350.0, 150.0, 1.5]
        ]
    ],
    dtype=torch.float32,
    device=DEVICE
)

bs_loc = torch.tensor(
    [
        [
            [100.0, 250.0, 25.0],
            [400.0, 250.0, 25.0]
        ]
    ],
    dtype=torch.float32,
    device=DEVICE
)

num_ut = ut_loc.shape[1]

num_bs = bs_loc.shape[1]

ut_orientations = torch.zeros_like(ut_loc)

bs_orientations = torch.zeros_like(bs_loc)

ut_velocities = torch.zeros_like(ut_loc)

in_state = torch.zeros(
    (1, num_ut),
    dtype=torch.bool,
    device=DEVICE
)

print("\n[3] Network Topology")

print("Number of users:", num_ut)
print("Number of base stations:", num_bs)
print("Number of links:", num_ut * num_bs)

print("User positions:")
print(ut_loc)

print("Base station positions:")
print(bs_loc)


# ==========================================
# 5. Configure the channel topology
# ==========================================

channel.set_topology(
    ut_loc=ut_loc,
    bs_loc=bs_loc,
    ut_orientations=ut_orientations,
    bs_orientations=bs_orientations,
    ut_velocities=ut_velocities,
    in_state=in_state,
    los="random"
)

print("\n[PASS] Topology configured")


# ==========================================
# 6. Generate channel impulse responses
# ==========================================

result = channel(
    num_time_samples=NUM_TIME_SAMPLES,
    sampling_frequency=SUBCARRIER_SPACING
)

a, tau = result[:2]

print("\n[4] Channel Impulse Response")

print("Coefficient shape:", a.shape)
print("Delay shape:", tau.shape)

print("Coefficient dtype:", a.dtype)
print("Delay dtype:", tau.dtype)

print("Number of path slots:", a.shape[-2])

assert torch.isfinite(a).all()

print("[PASS] Channel coefficients generated")


# ==========================================
# 7. Generate OFDM frequencies
# ==========================================

frequencies = subcarrier_frequencies(
    num_subcarriers=NUM_SUBCARRIERS,
    subcarrier_spacing=SUBCARRIER_SPACING,
    device=DEVICE
)

print("\n[5] OFDM Configuration")

print("Number of subcarriers:", frequencies.numel())

print(
    "Occupied bandwidth (MHz):",
    NUM_SUBCARRIERS * SUBCARRIER_SPACING / 1e6
)


# ==========================================
# 8. Convert CIR to OFDM channel
# ==========================================

h_f = cir_to_ofdm_channel(
    frequencies=frequencies,
    a=a,
    tau=tau,
    normalize=False
)

print("\n[6] Frequency-Domain Channel")

print("OFDM channel shape:", h_f.shape)

assert torch.isfinite(h_f).all()

print("[PASS] OFDM channel generated")


# ==========================================
# 9. Calculate average link power gain
# ==========================================

power_gain = torch.abs(h_f) ** 2

average_gain = power_gain.mean(
    dim=(2, 4, 5, 6)
)

gain_matrix = average_gain[0]

assert gain_matrix.shape == (num_ut, num_bs)

assert torch.all(gain_matrix > 0)

gain_db = 10.0 * torch.log10(gain_matrix)

effective_loss_db = -gain_db

print("\n[7] Average Channel Power Gain")

print("Gain matrix shape:", gain_matrix.shape)

print("\nLinear power gain:")
print(gain_matrix)

print("\nPower gain (dB):")
print(gain_db)

print("\nEffective channel loss (dB):")
print(effective_loss_db)


# ==========================================
# 10. Final verification
# ==========================================

print("\n" + "=" * 60)

print("[PASS] Sionna channel generation successful")

print("=" * 60)
