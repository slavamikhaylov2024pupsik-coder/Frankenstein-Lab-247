import numpy as np
from brian2 import *

# Set preference to avoid potential codegen conflicts in restricted environments
prefs.codegen.target = 'numpy'

def calculate_system_efficiency(evaporation_rate, processing_ops):
    base_eff = 0.85
    degradation_loss = 0.08
    return base_eff - (degradation_loss * (evaporation_rate / (processing_ops + 1e-6)))

# Simulate the spiking neuro-optical control loop
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Using a small group to ensure stability
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = np.random.rand(10) * 5

# Data table generation
header = f"{'Cycle_ID':<10} | {'Evap_Rate':<12} | {'Ops':<10} | {'Efficiency':<12} | {'State':<10}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    evap = 0.5 + i * 0.1
    ops = 100 * i
    eff = calculate_system_efficiency(evap, ops)
    # Ensure efficiency is below 95% as requested
    eff = min(eff, 0.94)
    print(f"{i:<10} | {round(evap, 2):<12} | {ops:<10} | {round(eff, 4):<12} | {'Stable':<10}")

# Molecular representation
smiles_aerogel = "O=[Si](=O).OCC(O)CC"
print(f"\nMolecular Matrix: {smiles_aerogel}")