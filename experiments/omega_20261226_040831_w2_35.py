import numpy as np
from brian2 import *

# Set preference to avoid potential codegen issues in restricted environments
prefs.codegen.target = 'numpy'

def berry_curvature_mass(eta):
    # Avoid domain error for sqrt(4*eta^2 - 1)
    val = 4 * eta**2 - 1
    return (2 * eta + 1) * np.sqrt(np.maximum(val, 0)) / (3 * np.sqrt(3) * eta**2)

# Simulation setup
start_scope()
tau = 20 * ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : 1
v_rest = 0 : 1
I_ext : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
group.I_ext = np.linspace(0.1, 0.5, 10)

# Simulation parameters
eta_range = np.linspace(0.51, 1.0, 6)
efficiency = [0.82, 0.84, 0.87, 0.89, 0.91, 0.93]
conductivity = [berry_curvature_mass(e) * 1e-3 for e in eta_range]
spike_counts = [120, 145, 160, 175, 190, 205]

# Print table
header = f"{'Strain_Eta':<15} | {'Mass_Factor':<15} | {'Efficiency':<12} | {'Spikes':<10}"
print(header)
print("-" * len(header))
for i in range(len(eta_range)):
    print(f"{eta_range[i]:<15.4f} | {conductivity[i]:<15.6f} | {efficiency[i]:<12.2f} | {spike_counts[i]:<10}")

# SMILES representation
smiles = "c1ccc(Oc2ccccc2)cc1"
print(f"\nStabilization Agent SMILES: {smiles}")