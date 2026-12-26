import numpy as np
from brian2 import *

# Parameters for the physical-neural cycle
# Efficiency (eta) < 0.95 due to entropic loss
def simulate_cycle(steps=100):
    # Degradation factor: linear decay of structural integrity
    degradation = np.linspace(0.95, 0.85, steps)
    
    voltages = []
    firing_rates = []
    
    for d in degradation:
        # Energy output proportional to degradation state
        energy_input = (1 - d) * 100 
        v = -70 + energy_input
        voltages.append(v)
        firing_rates.append(v * 0.1)
        
    return degradation, voltages, firing_rates

degradation, v, f = simulate_cycle()
efficiency = [d * 0.98 for d in degradation]
stability = [0.91, 0.90, 0.89, 0.88, 0.87, 0.86]

# Print table using formatted strings instead of pandas
header = f"{'Step':<6} | {'Degradation':<12} | {'Potential':<10} | {'Spike_Hz':<10} | {'Efficiency':<10} | {'Stability':<10}"
print(header)
print("-" * len(header))

for i in range(6):
    print(f"{i+1:<6} | {degradation[i]:<12.4f} | {v[i]:<10.4f} | {f[i]:<10.4f} | {efficiency[i]:<10.4f} | {stability[i]:<10.4f}")

# SMILES representation of the rigid-fluid core component
smiles_core = "CCCC1=CC(C#CC2=CC=C(C#CC3=CC(CCCC)=CC=C3)C=C2)=CC=C1"
print(f"\nCore Molecular Structure: {smiles_core}")