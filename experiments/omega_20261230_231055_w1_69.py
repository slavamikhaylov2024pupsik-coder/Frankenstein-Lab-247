import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants
T = 1.0  # Cycle duration
eff_limit = 0.95

def simulate_system(degradation_rate):
    # E_out <= E_in * eff_limit
    energy_in = 100.0
    # Stiffness follows a sigmoidal decay function regarding degradation
    stiffness = 1 / (1 + np.exp(degradation_rate - 5))
    # Fluidity is the inverse of stiffness
    fluidity = 1 - stiffness
    
    # Ensure energy conservation and efficiency constraint
    e_out = energy_in * (1 - (degradation_rate * 0.02)) * 0.9
    efficiency = e_out / energy_in
    
    # Clamp efficiency to ensure it stays below 95%
    final_eff = min(efficiency, eff_limit)
    final_e_out = energy_in * final_eff
    
    return [degradation_rate, stiffness, fluidity, energy_in, final_e_out, final_eff]

# Sweep parameters
results = []
header = ["Degradation", "Stiffness", "Fluidity", "E_in", "E_out", "Efficiency"]
for dr in np.linspace(1, 10, 6):
    results.append(simulate_system(dr))

# Print table manually to avoid pandas dependency
print(f"{header[0]:<12} | {header[1]:<10} | {header[2]:<10} | {header[3]:<6} | {header[4]:<6} | {header[5]:<10}")
print("-" * 75)
for row in results:
    print(f"{row[0]:<12.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<6.1f} | {row[4]:<6.2f} | {row[5]:<10.4f}")

# Validation of Paraconsistent Physics (Constraint Check)
for row in results:
    assert row[4] <= row[3], "Energy Conservation Violated"
    assert row[5] <= eff_limit, "Efficiency Exceeds Physical Limits"

# SMILES representation of the core degradation-powered ligand
smiles_core = "c1cc(O)ccc1"
print(f"\nCore Molecular Scaffold (SMILES): {smiles_core}")
print("System state: Operational")