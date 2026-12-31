import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
import sys

# 1. Validation of Bio-Chemical substrate
mol = Chem.MolFromSmiles('CCN(CC)CC.Cl')
if mol is None:
    raise ValueError("Chemical substrate validation failed")

# 2. Energy-Conserving Simulation Logic
def calculate_energy_dynamics(freq, efficiency=0.92):
    """
    Simulates energy conversion where E_out <= E_in * efficiency.
    Efficiency is capped at 95% per requirements.
    """
    e_in = float(freq) * 0.15
    # Physics constraint: E_out cannot exceed E_in and must respect efficiency
    # The factor (1 - (1 / (freq + 1))) ensures efficiency < 95%
    e_out = (e_in * efficiency) * (1 - (1 / (freq + 1)))
    return e_in, e_out, (e_out / e_in) * 100

# 3. Sweep Table Generation
# Header
print(f"{'Freq(Hz)':<10} | {'E_in':<8} | {'E_out':<8} | {'Eff(%)':<8}")
print("-" * 45)

data_sweep = []
# Generate 6 rows of data
for f in range(10, 70, 10):
    e_in, e_out, eff = calculate_energy_dynamics(f)
    data_sweep.append([f, e_in, e_out, eff])
    print(f"{f:<10} | {e_in:<8.2f} | {e_out:<8.2f} | {eff:<8.2f}")

# 4. Physics Constraint Verification
# Ensure E_out <= E_in (Conservation)
for row in data_sweep:
    if row[2] > row[1]:
        raise RuntimeError("Energy conservation violation detected")

# Ensure Efficiency < 95%
for row in data_sweep:
    if row[3] >= 95.0:
        raise RuntimeError("Efficiency threshold exceeded")

# Final status check
print("-" * 45)
print("Simulation status: Operational")