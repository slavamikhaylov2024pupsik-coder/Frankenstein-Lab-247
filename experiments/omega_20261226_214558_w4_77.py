import numpy as np
from rdkit import Chem
import scipy.stats as stats

# SMILES of a typical plastic monomer (Ethylene) and a Datura alkaloid (Scopolamine)
plastic_monomer = "C=C"
alkaloid = "CN1[C@H]2CC[C@@H]1[C@H]([C@@H]2OC(=O)[C@H](CO)c3ccccc3)O"

# Simulation of Degradation-Powered Energy Cycle
def simulate_cycle(steps=10):
    # Degradation releases potential, Li-ion stores it
    degradation_rate = 0.02
    storage_efficiency = 0.85
    data = []
    
    current_soc = 0.5
    for i in range(steps):
        # Use scipy to generate normal distribution
        energy_from_plastic = stats.norm.rvs(0.1, 0.01) * degradation_rate
        current_soc = min(0.94, current_soc + (energy_from_plastic * storage_efficiency))
        current_soc -= 0.005 # Internal leakage
        data.append([i, round(energy_from_plastic, 5), round(current_soc, 5), storage_efficiency])
    return data

results = simulate_cycle(10)
header = ["Step", "Degradation_J", "SoC", "Efficiency"]
print(f"{header[0]:<6} {header[1]:<15} {header[2]:<10} {header[3]:<10}")
for row in results:
    print(f"{row[0]:<6} {row[1]:<15} {row[2]:<10} {row[3]:<10}")

# Analytical check using numpy
soc_array = np.array([r[2] for r in results])
print(f"\nMean SoC: {np.mean(soc_array):.4f}")
print(f"Max SoC: {np.max(soc_array):.4f}")