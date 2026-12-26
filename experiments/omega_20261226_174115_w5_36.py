import numpy as np
from brian2 import *

# Set device to avoid initialization conflicts in restricted environments
prefs.codegen.target = 'numpy'

def calculate_efficiency(temp_k, dissipation_factor):
    thermal_noise = 1.38e-23 * temp_k
    limit = 1.0 - (dissipation_factor * (thermal_noise / 1e-15))
    return max(0.1, min(0.94, limit))

# Simulation of spiking control logic
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Use a standard clock to ensure stability
defaultclock.dt = 0.1*ms
group = NeuronGroup(7, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.8, 0.85, 0.9, 0.92, 0.88, 0.82, 0.85]

results = []
for temp in [4.2, 77, 150, 225, 300]:
    df = 0.05
    eff = calculate_efficiency(temp, df)
    results.append([temp, df, eff, "STABLE" if eff > 0.5 else "CRITICAL"])

print(f"{'Temp(K)':<10} | {'Dissipation':<12} | {'Efficiency':<10} | {'Status'}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<10.4f} | {row[3]}")

# Molecular interface placeholder
smiles = "C[Si]([2H])C" 
print(f"\nCore Molecular Interface: {smiles}")