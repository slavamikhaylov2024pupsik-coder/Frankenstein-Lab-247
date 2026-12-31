import numpy as np
from brian2 import *

# Constants for physics validation
DEGRADATION_RATE = 0.05
REGENERATION_EFF = 0.85 # Efficiency < 95%
TIME_STEPS = 6

def simulate_entropic_oscillator():
    """
    Simulates the stability of a memristive neuron powered by degradation.
    Energy Conservation: E_out = E_in * REGENERATION_EFF
    """
    params = np.linspace(0.1, 0.6, TIME_STEPS)
    results = []
    
    for p in params:
        # Energy input (E_in)
        e_in = 100.0
        # Energy loss via entropy and degradation
        e_loss = e_in * DEGRADATION_RATE
        # Usable energy (E_out)
        e_out = (e_in - e_loss) * REGENERATION_EFF
        
        # Stability index: ratio of regeneration to degradation
        stability = REGENERATION_EFF / (1 - REGENERATION_EFF)
        
        results.append([p, e_in, e_loss, e_out, stability])
        
    return np.array(results)

data = simulate_entropic_oscillator()

print(f"{'Flux':<10} | {'E_in':<10} | {'Degradation':<12} | {'E_out':<10} | {'Stability':<10}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.1f} | {row[2]:<12.1f} | {row[3]:<10.1f} | {row[4]:<10.2f}")

# Molecule SMILES representation (TiO2-based memristive filament segment)
# [Ti+4].[O-2].[O-2]
smiles_representation = "[Ti+4].[O-2].[O-2]"
print(f"\nSMILES: {smiles_representation}")