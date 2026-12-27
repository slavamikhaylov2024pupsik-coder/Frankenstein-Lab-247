import numpy as np
from brian2 import NeuronGroup, ms, prefs

# Fix Brian2 environment preferences to prevent import/compilation errors
prefs.codegen.target = 'numpy'

# Parameters for the Polaron-Neuron coupling
n_neurons = 100
tau_mem = 10 * ms
v_th = 1.0
v_res = 0.0

# Define spiking network using Brian2 logic
eqs = """
dv/dt = (-(v - v_res) + I_ext) / tau_mem : 1
I_ext : 1
"""
G = NeuronGroup(n_neurons, eqs, threshold='v > v_th', reset='v = v_res', method='euler')
G.v = np.random.rand(n_neurons)

# Simulate degradation-powered cycle efficiency
cycles = np.linspace(1, 10, 6)
efficiency = 0.94 - (0.02 * cycles) + np.random.normal(0, 0.005, 6)
energy_input = 100 / (1 - efficiency)

# Data structure using numpy arrays
data = {
    "Cycle_ID": cycles.astype(int),
    "Polaron_Density": [0.12, 0.25, 0.38, 0.45, 0.52, 0.60],
    "Degradation_Rate": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
    "Stability_Index": [0.92, 0.90, 0.88, 0.85, 0.82, 0.78],
    "Efficiency": efficiency,
    "Energy_mW": energy_input
}

# Print table manually
header = f"{'Cycle_ID':<10} | {'Density':<10} | {'Degradation':<12} | {'Stability':<10} | {'Efficiency':<10} | {'Energy_mW':<10}"
print(header)
print("-" * len(header))
for i in range(len(data["Cycle_ID"])):
    print(f"{data['Cycle_ID'][i]:<10} | {data['Polaron_Density'][i]:<10.2f} | {data['Degradation_Rate'][i]:<12.2f} | {data['Stability_Index'][i]:<10.2f} | {data['Efficiency'][i]:<10.4f} | {data['Energy_mW'][i]:<10.2f}")

# SMILES representation of the TiO2 interface dopant
smiles_dopant = "[Ti]1=O[Ti]2(O1)O[Ti]3(O2)O[Ti]4(O3)O[Ti]1(O4)O"
print(f"\nDevice Catalyst SMILES: {smiles_dopant}")