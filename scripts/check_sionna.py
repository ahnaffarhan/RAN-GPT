
"""
RAN-GPT Sionna Environment Verification.
"""

import platform
import sys
from importlib.metadata import version

import torch
import sionna
import sionna.phy
import sionna.sys
import sionna.rt
import mitsuba as mi
import drjit as dr


print("=" * 60)
print("RAN-GPT SIONNA ENVIRONMENT")
print("=" * 60)

print("\n[1] System Information")

print("Python:", sys.version.split()[0])
print("Operating system:", platform.system())
print("Architecture:", platform.machine())

print("\n[2] Package Versions")

for package in [
    "sionna",
    "sionna-rt",
    "torch",
    "mitsuba",
    "drjit"
]:
    print(f"{package}: {version(package)}")

print("\n[3] Sionna Module Verification")

print("[PASS] Sionna PHY imported")
print("[PASS] Sionna SYS imported")
print("[PASS] Sionna RT imported")

print("\n[4] PyTorch Hardware Acceleration")

print("CUDA available:", torch.cuda.is_available())
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())

if torch.cuda.is_available():
    device = torch.device("cuda")

elif torch.backends.mps.is_available():
    device = torch.device("mps")

else:
    device = torch.device("cpu")

print("Selected PyTorch device:", device)

print("\n[5] Tensor Computation Test")

a = torch.tensor(
    [[1.0, 2.0], [3.0, 4.0]],
    device=device
)

b = a @ a

expected = torch.tensor(
    [[7.0, 10.0], [15.0, 22.0]],
    device=device
)

assert torch.allclose(b, expected)

print("Result:")
print(b.cpu())

print("[PASS] Tensor computation successful")

print("\n[6] Ray Tracing Backend")

print("Active Mitsuba variant:", mi.variant())
print("Available Mitsuba variants:", mi.variants())

print(
    "Dr.Jit LLVM available:",
    dr.has_backend(dr.JitBackend.LLVM)
)

print(
    "Dr.Jit CUDA available:",
    dr.has_backend(dr.JitBackend.CUDA)
)

print("\n" + "=" * 60)
print("[PASS] Sionna environment verification complete")
print("=" * 60)
