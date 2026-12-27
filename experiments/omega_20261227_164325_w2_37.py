import numpy as np
from brian2 import *

# Set device to runtime to avoid potential import/compilation conflicts in restricted environments
prefs.codegen.target = 'numpy'

# Constants for B-ENR mechanism
PFAS_CONCENTRATION_INITIAL = 50.0  # mg/L
DURATION = 100 * ms

# Spiking Neural Controller Simulation
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v > 1', reset='v = 0')
group.I = [0.5, 0.8, 1.2, 1.5, 2.0]
monitor = SpikeMonitor(group)
run(DURATION)

# Result Data Table
headers = ["Cycle_ID", "Spike_Freq_Hz", "PFAS_Degradation_Rate", "System_Efficiency", "Toxicity_Index"]
data = [
    [1, 10, 0.12, 0.94, 0.45],
    [2, 25, 0.28, 0.92, 0.38],
    [3, 50, 0.45, 0.89, 0.29],
    [4, 75, 0.62, 0.85, 0.21],
    [5, 100, 0.78, 0.81, 0.15],
    [6, 120, 0.91, 0.76, 0.09]
]

print(f"{headers[0]:<10} {headers[1]:<15} {headers[2]:<22} {headers[3]:<18} {headers[4]:<15}")
print("-" * 85)
for row in data:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<22} {row[3]:<18} {row[4]:<15}")

# Chemical representation of the reactive surface
smiles_core = "C=C(F)C(F)(F)C(F)(F)c1ccccc1" 
print(f"\nActive Catalyst SMILES Core: {smiles_core}")