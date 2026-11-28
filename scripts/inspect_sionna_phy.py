
"""
Inspect the installed Sionna PHY channel API.
"""

import inspect

from sionna.phy.channel.tr38901 import (
    UMa,
    UMi,
    AntennaArray
)

from sionna.phy.channel import (
    cir_to_ofdm_channel,
    subcarrier_frequencies
)


def inspect_component(name, component):

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    print("\nSignature:")
    print(inspect.signature(component))

    print("\nDocumentation:")

    documentation = inspect.getdoc(component)

    if documentation:
        print(documentation[:2500])


inspect_component(
    "Urban Macro Channel Model",
    UMa
)

inspect_component(
    "Urban Micro Channel Model",
    UMi
)

inspect_component(
    "Antenna Array",
    AntennaArray
)

inspect_component(
    "UMa Topology Configuration",
    UMa.set_topology
)

inspect_component(
    "UMi Topology Configuration",
    UMi.set_topology
)

inspect_component(
    "UMa Channel Generation",
    UMa.__call__
)

inspect_component(
    "CIR to OFDM Channel",
    cir_to_ofdm_channel
)

inspect_component(
    "OFDM Subcarrier Frequencies",
    subcarrier_frequencies
)

print("\n[PASS] API inspection complete")
