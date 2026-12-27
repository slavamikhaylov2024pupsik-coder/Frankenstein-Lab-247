import numpy as np
from scipy.stats import entropy

# Parameters
cycles = 8
decay_rate = 0.12 
recovery_rate = 0.08 

def simulate_cycle(i):
    base_potential = 1.0
    loss = base_potential * (decay_rate + (i * 0.005))
    gain = base_potential * recovery_rate
    # Efficiency calculation constrained to < 95%
    efficiency = (base_potential - loss) / (base_potential + gain)
    return min(efficiency, 0.949)

# Header
header = f"{'Cycle_ID':<10} | {'Entropy_Prod':<15} | {'Integrity':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

# Simulation loop
for i in range(cycles):
    eff = simulate_cycle(i)
    # Calculate entropy using scipy
    dist = [0.1, 0.2, 0.7]
    ent = round(entropy(dist) * (1 + i * 0.1), 3)
    integrity = round(0.94 - (0.015 * i), 3)
    efficiency = round(eff, 4)
    
    print(f"{i + 1:<10} | {ent:<15} | {integrity:<12} | {efficiency:<10}")

# Molecule representation
janus_smiles = "C#P-N#C" 
print(f"\nTarget Molecule SMILES: {janus_smiles}")