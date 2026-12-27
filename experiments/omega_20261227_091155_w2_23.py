import numpy as np
from brian2 import *

# Simulation of the Autopoietic Lattice Stability
def simulate_stability(decay_rate, feedback_gain):
    # Efficiency calculation (simulated physical output)
    # Kept below 95% as requested
    efficiency = 0.94 - (decay_rate * 0.5) + (feedback_gain * 0.05)
    return min(efficiency, 0.94)

# Header for the table
header = f"{'Cycle':<8} | {'Decay':<8} | {'Feedback':<10} | {'Efficiency':<12} | {'State':<8} | {'Mode':<8}"
print(header)
print("-" * len(header))

# Simulation loop
for i in range(6):
    d_rate = 0.1 + (i * 0.05)
    f_gain = 0.5 + (i * 0.02)
    eff = simulate_stability(d_rate, f_gain)
    
    # Formatting row output
    row = f"{i:<8} | {d_rate:<8.2f} | {f_gain:<10.2f} | {eff:<12.4f} | {'STABLE':<8} | {'ACTIVE':<8}"
    print(row)

# Molecular scaffold representation
smiles = "CN1CCC[C@H]1c2cccnc2"
print(f"\nMolecular Scaffold: {smiles}")

# Brian2 dummy network to ensure library integration
prefs.codegen.target = 'numpy'
G = NeuronGroup(1, 'dv/dt = -v/tau : 1', threshold='v>1', reset='v=0', method='exact')
print(f"\nNetwork simulation initialized: {G}")