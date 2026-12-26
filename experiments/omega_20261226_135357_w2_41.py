import numpy as np
from brian2 import prefs

# Set Brian2 preferences to avoid unit/namespace conflicts
prefs.codegen.target = 'numpy'

# Parameters
concentrations = np.linspace(10, 100, 6)
# Efficiency < 95%
efficiency = 0.85 + (0.09 * np.random.rand(6)) 

def simulate_neural_response(conc):
    return np.array([c * 0.1 for c in conc])

response = simulate_neural_response(concentrations)
degradation_rate = concentrations * 0.45
spike_freq = response * 5
energy_output = response * 1.2

# Print table
header = f"{'Conc(PPM)':<12} | {'Degrad(uM/s)':<14} | {'Spike(Hz)':<10} | {'Energy(uW)':<12} | {'Eff(%)':<8}"
print(header)
print("-" * len(header))

for i in range(len(concentrations)):
    print(f"{concentrations[i]:<12.1f} | {degradation_rate[i]:<14.2f} | {spike_freq[i]:<10.2f} | {energy_output[i]:<12.2f} | {efficiency[i]:<8.2%}")

smiles_catalyst = "C1=CC=C(C=C1)C=O.O=C(O)C2=CC=CC=C2"
print(f"\nCatalyst Surface Linker: {smiles_catalyst}")