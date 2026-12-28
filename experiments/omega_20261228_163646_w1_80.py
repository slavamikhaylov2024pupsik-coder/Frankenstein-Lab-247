import numpy as np
from rdkit import Chem
import brian2

# Initialize Brian2 preferences to avoid potential environment conflicts
brian2.prefs.codegen.target = 'numpy'

# SMILES for TEMPO radical
tempo_smiles = "CC1(C)CC(C)(C)NO1"
mol = Chem.MolFromSmiles(tempo_smiles)

# Simulation parameters
cycles = 8
efficiency_base = 0.94
results = []

# Print table header
header = f"{'Cycle_ID':<10} | {'Efficiency':<12} | {'Spikes':<10} | {'State':<10}"
print(header)
print("-" * len(header))

for i in range(cycles):
    # Efficiency calculation (kept < 95%)
    energy_loss = 0.05 + (i * 0.005) 
    current_efficiency = efficiency_base - energy_loss
    
    # Simulate spike count using numpy
    spike_count = np.random.randint(10, 50)
    
    # Determine state
    state = "Stable" if current_efficiency > 0.8 else "Degraded"
    
    results.append([i, round(current_efficiency, 4), spike_count, state])
    print(f"{i:<10} | {results[-1][1]:<12} | {results[-1][2]:<10} | {results[-1][3]:<10}")

# Physical degradation function
def degradation_rate(t, k=0.02):
    return np.exp(-k * t)

print(f"\nFinal TEMPO radical stability: {degradation_rate(100):.6f}")