import numpy as np
import scipy as sp

# Simulation of efficiency metrics (Targeting < 95% efficiency, avoiding brian2 namespace conflicts)
degradation_rate = 0.05 
data = []
header = f"{'Cycle':<8} | {'Efficiency (%)':<15} | {'Stability':<10} | {'Degradation':<10}"
print(header)
print("-" * len(header))

for t in range(6):
    efficiency = 94.2 - (t * 1.2) + np.random.normal(0, 0.1)
    stability = 88.0 + (t * 0.8)
    deg_idx = degradation_rate * (t + 1)
    data.append([t, efficiency, stability, deg_idx])
    print(f"{t:<8} | {efficiency:<15.2f} | {stability:<10.2f} | {deg_idx:<10.3f}")

# Chemical component representation
smiles_interface = "CC(CC1=CC=CC=C1)C(C(F)(F)C(F)(F)C(F)(F)F)"
print(f"\nInterface Catalyst SMILES: {smiles_interface}")